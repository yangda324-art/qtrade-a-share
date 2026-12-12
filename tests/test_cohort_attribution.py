from __future__ import annotations

import copy
import importlib.util
from dataclasses import asdict
from datetime import datetime, timedelta
from decimal import Decimal as D
from pathlib import Path

import pandas as pd
import pytest

from qtrade.backtest.cohort_attribution import (
    attribute_trades,
    diagnose_signal,
    fee_components,
    forward_mark,
    index_bars,
)
from qtrade.backtest.metrics import compute_metrics
from qtrade.execution.historical_account import CorporateAction, HistoricalAccount
from qtrade.strategies.research_reversal import reversal_ranking

CODE = "sh.600000"
DAYS = pd.bdate_range("2020-01-02", periods=12).strftime("%Y-%m-%d").tolist()


def row(day, code=CODE, price=10, **changes):
    return {"session_date": day, "vendor_code": code, "adjustflag": "3", "open": price,
            "close": price, "vendor_trade_status": "1", "vendor_is_st": "0",
            "observed_activity_blocked": False} | changes


def event(**changes):
    return {"event_id": "test", "code": CODE, "record_date": DAYS[0], "ex_date": DAYS[2],
            "cash_pay_date": DAYS[4], "bonus_listing_date": None,
            "cash_per_share_before_tax": "1", "bonus_per_share": "0",
            "capitalization_per_share": "0", "share_multiplier": "1"} | changes


def saved_run(by_day, trades, events=None):
    events = events or []
    account = HistoricalAccount(D(10000), [CorporateAction.from_event(e) for e in events])
    snapshots = []
    for day in sorted(by_day):
        account.begin_day(day)
        for side, qty, price in trades.get(day, []):
            account.trade(CODE, side, qty, D(str(price)))
        account.close_day()
        snapshots.append(account.valuation(by_day[day], {}))
    first = datetime.fromisoformat(snapshots[0]["date"]) - timedelta(days=1)
    fills = [j for j in account.journal if j["kind"] == "fill"]
    metrics = asdict(compute_metrics([(first, D(10000))] + [
        (datetime.fromisoformat(s["date"]), D(str(s["net_assets"]))) for s in snapshots],
        trade_pnls=account.completed_pnls(), fill_count=len(fills),
        traded_notional=sum(float(j["notional"]) for j in fills)))
    return {"period": [snapshots[0]["date"], snapshots[-1]["date"]], "daily_accounts": snapshots,
            "journal": account.journal, "completed_trade_pnls": account.completed_pnls(),
            "counts": {"fills": len(fills)}, "performance": metrics,
            "fees": sum(float(j["fee"]) for j in fills), "decisions": [],
            "first_unknown_valuation_date": None}


def test_same_trade_cost_bridge_is_exact_and_not_resized():
    bars = {DAYS[0]: {CODE: row(DAYS[0])}, DAYS[1]: {CODE: row(DAYS[1], price=11)}}
    result = saved_run(bars, {DAYS[0]: [("buy", 100, "10.01")], DAYS[1]: [("sell", 100, "10.99")]})
    before = copy.deepcopy(result)
    a = attribute_trades(result, bars, [])
    assert result == before
    assert a["bridge"]["gross_pnl"] == 100
    assert a["bridge"]["slippage"] == 2
    assert a["bridge"]["net_pnl"] == pytest.approx(100 - 2 - result["fees"])
    assert a["diagnostic_curve_metrics"]["gross"]["final_equity"] == 10100
    assert a["fill_types"]["entry"]["fills"] == a["fill_types"]["exit"]["fills"] == 1
    assert a["closed_cycles"]["median_holding_sessions"] == 1


def test_signed_slippage_not_absolute_and_open_holdings_included():
    bars = {DAYS[0]: {CODE: row(DAYS[0])}, DAYS[1]: {CODE: row(DAYS[1], price=11)}}
    a = attribute_trades(saved_run(bars, {DAYS[0]: [("buy", 100, "9.99")]}), bars, [])
    assert a["bridge"]["slippage"] == -1
    assert a["bridge"]["gross_pnl"] == 100
    assert a["closed_cycles"]["count"] == 0
    assert a["closed_cycles"]["net_win_rate"] is None
    assert a["cycles"][0]["ending_value"] == 1100


def test_fee_rounding_and_minimum_commission_do_not_double_count():
    parts = fee_components("2020-01-03", D("1001"), "sell", D("6.02"))
    assert parts["minimum_commission_extra"] == D("4.6997")
    assert sum(parts[k] for k in ("commission", "stamp", "transfer", "rounding")) == D("6.02")
    assert fee_components("2023-08-28", D(100000), "sell", D(81))["stamp"] == 50
    with pytest.raises(ValueError, match="fee schedule"):
        fee_components("2023-08-28", D(100000), "sell", D(131))


def test_delayed_dividend_stays_with_record_cycle_not_reentry_or_payment_day():
    events = [event()]
    bars = {day: {CODE: row(day, price=10 if i < 2 else 9)} for i, day in enumerate(DAYS[:5])}
    result = saved_run(bars, {DAYS[0]: [("buy", 100, 10)], DAYS[1]: [("sell", 100, 10)],
                             DAYS[2]: [("buy", 100, 9)]}, events)
    a = attribute_trades(result, bars, events)
    assert a["cycles"][0]["dividends"] == 100
    assert a["cycles"][1]["dividends"] == 0
    assert a["bridge"]["gross_pnl"] == 100
    assert a["bridge"]["tax_reserve"] == 20
    assert a["daily_bridges"][2]["gross"] == a["daily_bridges"][4]["gross"]


def test_bonus_shares_and_accrued_unpaid_cash_reconcile():
    events = [event(capitalization_per_share=".1", share_multiplier="1.1", bonus_listing_date=DAYS[3])]
    bars = {day: {CODE: row(day, price=12 if i < 2 else 10)} for i, day in enumerate(DAYS[:4])}
    result = saved_run(bars, {DAYS[0]: [("buy", 100, 12)], DAYS[3]: [("sell", 110, 10)]}, events)
    a = attribute_trades(result, bars, events)
    assert a["bridge"]["gross_pnl"] == 0
    assert a["bridge"]["tax_reserve"] == 20
    assert a["closed_cycles"]["count"] == 1
    assert result["daily_accounts"][-1]["receivables"] == 100


@pytest.mark.parametrize("change", ["cash", "quantity", "fee", "unknown", "cycle"])
def test_corrupt_or_unvalued_accounts_fail_closed(change):
    bars = {DAYS[0]: {CODE: row(DAYS[0])}, DAYS[1]: {CODE: row(DAYS[1], price=11)}}
    result = saved_run(bars, {DAYS[0]: [("buy", 100, 10)], DAYS[1]: [("sell", 100, 11)]})
    if change == "cash":
        result["daily_accounts"][0]["cash"] += 1
    elif change == "quantity":
        result["daily_accounts"][0]["positions"][0]["quantity"] += 1
    elif change == "fee":
        result["journal"][0]["fee"] = "99"
    elif change == "unknown":
        result["daily_accounts"][0]["unknown_claims"] = [{"status": "delisted_recovery_unknown"}]
    else:
        result["completed_trade_pnls"][0] += 1
    with pytest.raises(ValueError):
        attribute_trades(result, bars, [])


@pytest.mark.parametrize("mutation", ["duplicate", "adjusted", "future", "budget"])
def test_bar_index_safety(mutation):
    rows = [row(DAYS[0])]
    if mutation == "duplicate":
        rows += rows
    elif mutation == "adjusted":
        rows[0]["adjustflag"] = "2"
    elif mutation == "future":
        rows[0]["session_date"] = "2025-01-02"
    else:
        rows *= 1501
    with pytest.raises(ValueError):
        index_bars({CODE: pd.DataFrame(rows)})


def test_forward_label_uses_record_entitlement_not_blanket_adjustment():
    bars = {day: {CODE: row(day, price=12 if i < 2 else 10)} for i, day in enumerate(DAYS[:5])}
    e = event(capitalization_per_share=".1", share_multiplier="1.1", bonus_listing_date=DAYS[3])
    value, reason = forward_mark(CODE, DAYS[:5], bars, [e], {})
    assert value == 0 and reason is None  # 12 -> 1.1 shares * 10 + cash 1
    # New investor on ex-date has no rights from the preceding record date.
    e = e | {"record_date": "2019-12-31", "ex_date": DAYS[0]}
    value, _ = forward_mark(CODE, DAYS[:5], bars, [e], {})
    assert value == pytest.approx(10 / 12 - 1)


def signal_fixture():
    codes = [f"sh.{600000 + i}" for i in range(8)]
    bars = {day: {code: row(day, code=code, price=10 * (1 + .001 * (j - 4) * i))
                  for j, code in enumerate(codes)} for i, day in enumerate(DAYS)}
    ranking = reversal_ranking([bars[day] for day in DAYS[:6]], {})
    decision = {"date": DAYS[5], "selected": [c for c, _ in ranking[:5]], "scores": ranking[:5]}
    return {"period": [DAYS[0], DAYS[-1]], "decisions": [decision]}, bars


def test_paired_labels_freeze_membership_and_use_all_eligible_peers():
    result, bars = signal_fixture()
    before = copy.deepcopy(result)
    s = diagnose_signal(result, bars, [], {})
    w = s["windows"][0]
    assert w["status"] == "complete" and w["eligible"] == 8
    assert w["rank_ic"] == pytest.approx(-1)
    assert w["selected_minus_eligible"] < 0
    bars[DAYS[6]][CODE]["close"] = 999
    later = diagnose_signal(result, bars, [], {})
    assert later["windows"][0]["selected"] == w["selected"]
    assert result == before


@pytest.mark.parametrize("reason", ["missing", "halt", "delisted", "invalid"])
def test_unknown_peer_excludes_whole_window_not_just_stock(reason):
    result, bars = signal_fixture()
    code = "sh.600007"  # Nonselected peer: must not silently drop it.
    delistings = {}
    if reason == "missing":
        del bars[DAYS[8]][code]
    elif reason == "halt":
        bars[DAYS[8]][code]["vendor_trade_status"] = "0"
    elif reason == "invalid":
        bars[DAYS[8]][code]["close"] = float("nan")
    else:
        delistings[code] = DAYS[8]
    s = diagnose_signal(result, bars, [], delistings)
    assert s["summary"]["paired_windows"] == 0 and s["summary"]["selected_mean"] is None
    assert s["windows"][0]["status"] == "incomplete_cross_section"
    assert s["windows"][0]["selected_unknown"] == []
    assert code in s["windows"][0]["unknown"]


def test_labels_cannot_cross_period_and_original_signals_must_match():
    result, bars = signal_fixture()
    result["period"][1] = DAYS[8]
    assert diagnose_signal(result, bars, [], {})["windows"][0]["status"] == "period_boundary"
    result["decisions"][0]["scores"][0] = (CODE, 99)
    with pytest.raises(ValueError, match="signal score"):
        diagnose_signal(result, bars, [], {})


def test_runner_rejects_modified_frozen_file(tmp_path):
    path = Path(__file__).parents[1] / "scripts/analyze_cohort_losses.py"
    spec = importlib.util.spec_from_file_location("loss_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = tmp_path / "input.json"
    source.write_text("{}")
    sha = module.digest(source)
    assert module.checked_json(source, sha) == {}
    source.write_text('{"changed": true}')
    with pytest.raises(ValueError, match="SHA256"):
        module.checked_json(source, sha)
