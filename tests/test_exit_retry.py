from __future__ import annotations

import copy
import importlib.util
import json
from decimal import Decimal as D
from pathlib import Path

import pandas as pd
import pytest

from qtrade.backtest.cohort_accounting import run_cohort
from qtrade.backtest.exit_retry import ExitRetryBook
from qtrade.execution.historical_account import CorporateAction, HistoricalAccount

CODE = "sh.600000"
CODES = [f"sh.{600000 + i}" for i in range(6)]
DAYS = pd.bdate_range("2020-03-02", periods=28).strftime("%Y-%m-%d").tolist()


def frames():
    return {code: pd.DataFrame([dict(session_date=day, vendor_code=code, adjustflag="3", open=10.,
                                    close=10., preclose=10., volume=1000000., vendor_trade_status="1",
                                    vendor_is_st="0", observed_activity_blocked=False) for day in DAYS])
            for code in CODES}


def rankings(monkeypatch, *, reselect=False):
    def rank(history, actions):
        i = DAYS.index(history[-1][CODE]["session_date"])
        selected = CODES[:5] if i < 10 or (reselect and i >= 15) else CODES[1:]
        return [(c, float(j)) for j, c in enumerate(selected)]
    monkeypatch.setattr("qtrade.backtest.cohort_accounting.reversal_ranking", rank)


def run(data, retry=True, end=None, events=None, delistings=None):
    return run_cohort(data, events or [], delistings or {}, start=DAYS[0], end=end or DAYS[-1],
                      retry_unselected_exits=retry)


def entries(result, code=CODE, side="sell"):
    return [j for j in result["journal"] if j["kind"] == "fill" and j["code"] == code and j["side"] == side]


def test_no_failed_exit_is_identical_and_default_does_not_enable_retry(monkeypatch):
    rankings(monkeypatch)
    data = frames()
    original = run(data, False)
    changed = run(data)
    assert {k: changed[k] for k in original} == original
    assert "exit_retry_policy" not in original
    assert not changed["pending_exits"]
    assert not any(e.get("is_retry") for e in changed["exit_retry_events"])


def test_rejected_exit_retries_next_session_with_no_extra_buys(monkeypatch):
    rankings(monkeypatch)
    data = frames()
    data[CODE].loc[11, "open"] = 9  # At lower limit, not executable.
    data[CODE].loc[12, ["open", "preclose"]] = [9, 9]
    before = copy.deepcopy(data)
    original, changed = run(data, False), run(data)
    assert entries(original)[0]["date"] == DAYS[16]
    assert entries(changed)[0]["date"] == DAYS[12]
    assert entries(changed)[0]["price"] == "9.00"
    assert not [j for j in changed["journal"] if j["kind"] == "fill" and j["side"] == "buy" and j["date"] == DAYS[12]]
    events = [e for e in changed["exit_retry_events"] if e["code"] == CODE and e["kind"] == "attempt"]
    assert [e["date"] for e in events] == DAYS[11:13]
    assert events[0]["reason"] == "opening_price_limit_queue_unknown"
    assert events[1]["is_retry"] and events[1]["remaining"] == 0
    for code in data:
        pd.testing.assert_frame_equal(data[code], before[code])


def test_reselection_cancels_pending_exit_before_next_open(monkeypatch):
    rankings(monkeypatch, reselect=True)
    data = frames()
    data[CODE].loc[11:15, "open"] = 9
    changed = run(data)
    assert not entries(changed)
    cancels = [e for e in changed["exit_retry_events"] if e["kind"] == "cancel_reselected"]
    assert len(cancels) == 1 and cancels[0]["date"] == DAYS[16]
    assert not any(e["kind"] == "attempt" and e["date"] == DAYS[16] and e["code"] == CODE
                   for e in changed["exit_retry_events"])


def test_partial_exit_respects_prior_volume_and_never_double_sells_on_rebalance(monkeypatch):
    rankings(monkeypatch)
    data = frames()
    data[CODE].loc[10:, "volume"] = 20000  # 200 shares per session, including rebalance days.
    changed = run(data)
    sells = entries(changed)
    assert len(sells) > 5
    assert all(j["quantity"] <= 200 for j in sells)
    assert len({j["date"] for j in sells}) == len(sells)
    assert sum(j["quantity"] for j in sells) == sum(j["quantity"] for j in entries(changed, side="buy"))
    assert any(j["date"] == DAYS[16] for j in sells)
    assert not changed["pending_exits"]


def test_halt_recovery_waits_for_prior_active_volume_and_locks_new_shares(monkeypatch):
    rankings(monkeypatch)
    data = frames()
    data[CODE].loc[11, ["vendor_trade_status", "volume"]] = ["0", 0]
    events = [dict(event_id="bonus", code=CODE, record_date=DAYS[10], ex_date=DAYS[12],
                   cash_pay_date=None, bonus_listing_date=DAYS[14], cash_per_share_before_tax=0,
                   bonus_per_share=0, capitalization_per_share=.1)]
    changed = run(data, events=events)
    sells = entries(changed)
    assert [j["date"] for j in sells] == [DAYS[13], DAYS[14]]
    assert sells[1]["quantity"] == 170  # Full remaining odd lot after listing unlock.
    assert not changed["pending_exits"]
    assert entries(changed, side="sell")[0]["date"] != DAYS[12]


def test_missing_bar_and_delisting_never_generate_synthetic_liquidation(monkeypatch):
    rankings(monkeypatch)
    data = frames()
    data[CODE].loc[11, "open"] = 9
    missing = {**data, CODE: data[CODE].drop(index=12)}
    result = run(missing)
    assert result["performance"] is None
    assert result["first_unknown_valuation_date"] == DAYS[12]
    assert not [j for j in entries(result) if j["date"] == DAYS[12]]
    delisted = run(data, delistings={CODE: DAYS[12]})
    assert delisted["performance"] is None and not entries(delisted)
    assert delisted["pending_exits"][0]["status"] == "delisted_unvalued"
    assert delisted["pending_exits"][0]["remaining"] > 0
    assert len([e for e in delisted["exit_retry_events"] if e["kind"] == "stop_delisted_unvalued"]) == 1


def test_retries_do_not_depend_on_future_bars_and_prefix_matches(monkeypatch):
    rankings(monkeypatch)
    data = frames()
    data[CODE].loc[11, "open"] = 9
    full = run(data)
    short = run(data, end=DAYS[13])
    assert short["journal"] == [j for j in full["journal"] if j["date"] <= DAYS[13]]
    assert short["exit_retry_events"] == [j for j in full["exit_retry_events"] if j["date"] <= DAYS[13]]
    data[CODE].loc[14:, ["open", "close"]] = 500
    later = run(data)
    assert [j for j in later["journal"] if j["date"] <= DAYS[13]] == short["journal"]


def test_buy_rejections_and_selected_trims_do_not_create_exit_intentions(monkeypatch):
    rankings(monkeypatch, reselect=True)
    data = frames()
    data[CODE].loc[6, "open"] = 11
    changed = run(data, end=DAYS[9])
    assert not entries(changed, side="buy") and not changed["pending_exits"]
    # The same selection retained beyond five sessions is NOT force-liquidated.
    monkeypatch.setattr("qtrade.backtest.cohort_accounting.reversal_ranking",
                        lambda history, actions: [(c, 0.) for c in CODES[:5]])
    retained = run(frames())
    assert not entries(retained) and not retained["exit_retry_events"]
    assert any(p["code"] == CODE for p in retained["final_account"]["positions"])


def test_still_selected_trim_rejection_is_not_retried(monkeypatch):
    monkeypatch.setattr("qtrade.backtest.cohort_accounting.reversal_ranking",
                        lambda history, actions: [(c, 0.) for c in CODES[:5]])
    data = frames()
    data[CODE].loc[11, ["open", "preclose"]] = [11.7, 13]
    changed = run(data, end=DAYS[14])
    assert any(r["date"] == DAYS[11] and r["code"] == CODE and r["side"] == "sell"
               and r["reason"] == "opening_price_limit_queue_unknown" for r in changed["rejections"])
    assert not entries(changed) and not changed["exit_retry_events"]


def test_end_of_period_keeps_pending_exit_and_does_not_force_liquidate(monkeypatch):
    rankings(monkeypatch)
    data = frames()
    data[CODE].loc[11:, "open"] = 9
    result = run(data, end=DAYS[14])
    assert not entries(result)
    assert result["pending_exits"][0]["remaining"] == 1700
    assert result["pending_exits"][0]["attempts"] == 4
    assert any(p["code"] == CODE and p["quantity"] == 1700 for p in result["final_account"]["positions"])


def test_book_keeps_unissued_share_rights_and_rejects_duplicate_or_same_day_signal():
    action = CorporateAction("bonus", CODE, DAYS[0], DAYS[3], None, DAYS[4], D(0), D(0), D(".1"))
    account = HistoricalAccount(D(10000), [action])
    account.begin_day(DAYS[0])
    account.trade(CODE, "buy", 100, D(10))
    account.close_day()
    account.begin_day(DAYS[1])
    book = ExitRetryBook()
    with pytest.raises(ValueError, match="prior close"):
        book.update_plan(DAYS[1], DAYS[1], set(), account)
    book.update_plan(DAYS[1], DAYS[0], set(), account)
    account.trade(CODE, "sell", 100, D(10))
    book.record_attempt(DAYS[1], CODE, 100, 100, None, account)
    assert CODE in book.pending  # Future share entitlement, not cash only.
    with pytest.raises(ValueError, match="duplicate"):
        book.record_attempt(DAYS[1], CODE, 100, 100, None, account)
    assert not book.due_codes(DAYS[1], account, {})
    account.close_day()
    account.begin_day(DAYS[2])
    assert not book.due_codes(DAYS[2], account, {}) and CODE in book.pending
    account.close_day()
    account.begin_day(DAYS[3])
    assert book.due_codes(DAYS[3], account, {}) == {CODE}
    assert account.available(CODE) == 0 and account.quantity(CODE) == 10


def test_retry_switch_is_not_an_implicit_truthy_live_flag():
    with pytest.raises(ValueError, match="boolean"):
        run_cohort(frames(), [], {}, start=DAYS[0], end=DAYS[-1], retry_unselected_exits="yes")


@pytest.mark.parametrize("change", ["search", "future", "workers"])
def test_runner_rejects_parameter_grid_future_period_or_more_workers(change):
    root = Path(__file__).parents[1]
    spec = importlib.util.spec_from_file_location("retry_comparison", root / "scripts/run_exit_retry_comparison.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    protocol = json.loads((root / "research/short_term_reversal_v2/exit_retry_protocol_v1.json").read_bytes())
    module.validate_protocol(protocol)
    if change == "search":
        protocol["variants"].append("third_variant")
    elif change == "future":
        protocol["periods"]["exploratory_validation"][1] = "2025-12-31"
    else:
        protocol["budget"]["workers"] = 2
    with pytest.raises(ValueError, match="protocol"):
        module.validate_protocol(protocol)
