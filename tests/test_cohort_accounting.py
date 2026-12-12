from __future__ import annotations

import copy
import json
from decimal import Decimal as D
from pathlib import Path

import pandas as pd
import pytest

from qtrade.backtest.cohort_accounting import run_cohort
from qtrade.data.research_dividends import FIELDS, YEARS
from qtrade.data.research_resolution import canonical_dividends, reference_terms
from qtrade.execution.historical_account import CorporateAction, HistoricalAccount, historical_fee
from qtrade.risk.research_rules import buy_quantity, checked_open, limit_fraction, sell_quantity
from qtrade.strategies.research_reversal import reversal_ranking

CODE = "sh.600000"


def action(**changes):
    values = dict(event_id="cash-and-shares", code=CODE, record_date="2020-01-03",
                  ex_date="2020-01-06", cash_pay_date="2020-01-08", bonus_listing_date="2020-01-07",
                  cash=D("0.1"), bonus=D(0), capitalization=D("0.1"))
    return CorporateAction(**(values | changes))


def row(day="2020-01-06", close=9., **changes):
    return dict(session_date=day, vendor_code=CODE, adjustflag="3", close=close, open=close,
                preclose=close, volume=1000000, amount=9000000, vendor_trade_status="1",
                vendor_is_st="0", observed_activity_blocked=False) | changes


def seeded(actions=None, qty=100):
    account = HistoricalAccount(D(10000), actions or [])
    account.begin_day("2020-01-03")
    account.trade(CODE, "buy", qty, D(10))
    account.close_day()
    return account


def test_entitlements_do_not_pay_on_ex_or_sell_before_listing_and_are_idempotent():
    account = seeded([action()])
    original_cash = account.cash
    account.begin_day("2020-01-06")
    assert account.quantity(CODE) == 110
    assert account.available(CODE) == 100
    assert account.receivables == D(10) and account.cash == original_cash
    assert account.tax_reserve == D(2)
    account.begin_day("2020-01-06")
    assert account.quantity(CODE) == 110 and account.receivables == D(10)
    with pytest.raises(ValueError, match="listing"):
        account.trade(CODE, "sell", 110, D(9))
    account.close_day()
    account.close_day()
    account.begin_day("2020-01-07")
    assert account.available(CODE) == 110
    account.trade(CODE, "sell", 110, D(9))
    account.close_day()
    cash_before = account.cash
    account.begin_day("2020-01-08")
    assert account.cash == cash_before
    account.close_day()
    assert account.cash == cash_before + 10 and account.receivables == 0
    assert len(account.completed_pnls()) == 1
    assert account.completed_pnls()[0] == pytest.approx(float(account.cash - account.tax_reserve - 10000))


def test_no_artificial_ex_date_nav_loss_and_actual_entitlement_not_reference():
    account = seeded([action(cash=D(1), capitalization=D(0), bonus_listing_date=None)])
    before = account.valuation({CODE: row(close=10)}, {})["net_assets"]
    account.begin_day("2020-01-06")
    after = account.valuation({CODE: row(close=9)}, {})
    assert after["receivables"] == 100
    assert after["net_assets"] == pytest.approx(before - 20)  # Only conservative tax reserve.


def test_buy_on_ex_date_does_not_receive_prior_holder_dividend():
    account = HistoricalAccount(D(10000), [action()])
    account.begin_day("2020-01-03")
    account.close_day()
    account.begin_day("2020-01-06")
    account.trade(CODE, "buy", 100, D(9))
    account.close_day()
    assert not account.claims and account.quantity(CODE) == 100
    with pytest.raises(ValueError, match="outside active"):
        account.trade(CODE, "buy", 100, D(9))


def test_record_day_purchase_is_entitled_but_sale_is_not():
    account = seeded([action(record_date="2020-01-06", ex_date="2020-01-07")])
    account.begin_day("2020-01-06")
    account.trade(CODE, "sell", 100, D(10))
    account.close_day()
    account.begin_day("2020-01-07")
    assert account.receivables == 0 and account.quantity(CODE) == 0


def test_T1_finite_prices_cash_and_day_order_are_hard_gates():
    account = HistoricalAccount(D(2000), [])
    account.begin_day("2020-01-03")
    account.trade(CODE, "buy", 100, D(10))
    with pytest.raises(ValueError, match=r"T\+1"):
        account.trade(CODE, "sell", 100, D(10))
    with pytest.raises(ValueError, match="cash"):
        account.trade(CODE, "buy", 100, D(10))
    with pytest.raises(ValueError, match="non-finite"):
        account.trade(CODE, "buy", 100, D("NaN"))
    with pytest.raises(ValueError, match="not closed"):
        account.begin_day("2020-01-06")


def test_tiny_odd_lot_sale_cannot_create_negative_cash_from_minimum_fee():
    account = HistoricalAccount(D("6.01"), [])
    account.begin_day("2020-01-03")
    account.trade(CODE, "buy", 1, D(1))
    account.close_day()
    account.begin_day("2020-01-06")
    cash = account.cash
    with pytest.raises(ValueError, match="minimum sale fee"):
        account.trade(CODE, "sell", 1, D(".01"))
    assert account.cash == cash and account.quantity(CODE) == 1


def test_bonus_tax_and_fractional_allocation_are_not_silently_fabricated():
    account = seeded([action(bonus=D("0.1"), capitalization=D(0))], qty=101)
    account.begin_day("2020-01-06")
    assert account.quantity(CODE) == 111
    assert account.fractions[0]["fraction"] == "0.1"
    assert account.tax_reserve == D("4.04")
    assert account.valuation({CODE: row()}, {})["net_assets"] is None


def test_delisted_missing_and_halted_holdings_not_sold_or_zeroed():
    account = seeded()
    cash = account.cash
    account.begin_day("2020-01-06")
    halted = row(vendor_trade_status="0", observed_activity_blocked=True)
    assert account.valuation({CODE: halted}, {})["indicative_halted_marks"] == [CODE]
    for rows, endings in (({}, {}), ({CODE: row()}, {CODE: "2020-01-06"})):
        value = account.valuation(rows, endings)
        assert value["net_assets"] is None and value["positions"][0]["value"] is None
        assert value["known_net_assets"] == float(cash) and account.quantity(CODE) == 100
    assert account.cash == cash


@pytest.mark.parametrize("changes", [dict(cash_pay_date=None), dict(bonus_listing_date=None),
                                    dict(ex_date="2020-01-03"), dict(cash=D("NaN")), dict(bonus=-1)])
def test_invalid_action_dates_and_values_block(changes):
    with pytest.raises(ValueError):
        action(**changes)


def test_fee_schedule_and_board_rule_transitions():
    assert historical_fee("2022-04-28", D(100000), "buy") == D(32)
    assert historical_fee("2022-04-29", D(100000), "buy") == D(31)
    assert historical_fee("2023-08-25", D(100000), "sell") == D(131)
    assert historical_fee("2023-08-28", D(100000), "sell") == D(81)
    assert limit_fraction("sz.300417", "2020-08-21", False) == D(".1")
    assert limit_fraction("sz.300417", "2020-08-24", True) == D(".2")
    assert limit_fraction("sh.688037", "2020-01-02", True) == D(".2")
    assert limit_fraction(CODE, "2020-01-02", True) == D(".05")
    assert buy_quantity("sh.688037", 199) == 0
    assert buy_quantity("sh.688037", 299) == 200
    assert sell_quantity(CODE, 125, 125, 125, 1000) == 125
    assert sell_quantity(CODE, 125, 125, 200, 1000) == 100


def test_open_guards_no_future_close_sizing_or_limit_queue_assumption():
    opened = row(open=10, preclose=10)
    p, reason = checked_open(CODE, "2020-01-06", "buy", opened)
    assert p == D("10.01") and reason is None
    assert checked_open(CODE, "2020-01-06", "buy", opened | {"close": 99, "volume": 1}) == (p, None)
    assert checked_open(CODE, "2020-01-06", "buy", opened | {"open": 11})[0] is None
    assert checked_open(CODE, "2020-01-06", "sell", opened | {"open": 9})[0] is None
    assert checked_open(CODE, "2020-01-06", "sell", opened | {"open": 12})[1] == "special_price_limit_regime_unverified"
    assert checked_open(CODE, "2020-01-06", "buy", opened | {"vendor_is_st": "1"})[0] is None


def response():
    r = dict.fromkeys(FIELDS, "")
    r.update(code=CODE, dividOperateDate="2020-01-06", dividCashPsBeforeTax="1")
    return {"code": CODE, "kind": "dividends_by_operation_year", "years": [
        {"year": y, "fields": FIELDS, "rows": [list(r.values())] if y == 2020 else []} for y in YEARS]}


def test_complementary_duplicate_has_one_event_and_retains_both_descriptions():
    payload = response()
    first = payload["years"][0]["rows"][0]
    second = first.copy()
    first[FIELDS.index("dividCashPsBeforeTax")] = ""
    first[FIELDS.index("dividCashStock")] = "cash"
    second[FIELDS.index("dividCashStock")] = "cash before tax"
    payload["years"][0]["rows"].append(second)
    raw = json.dumps(payload).encode()
    rows, merged = canonical_dividends(raw, CODE)
    assert len(rows) == len(merged) == 1 and rows[0]["dividCashPsBeforeTax"] == "1"
    assert merged[0]["changes"]["dividCashStock"]["original"] == ["cash", "cash before tax"]
    assert raw == json.dumps(payload).encode()
    first[FIELDS.index("dividCashPsBeforeTax")] = "2"
    with pytest.raises(ValueError, match="conflicting duplicate"):
        canonical_dividends(json.dumps(payload).encode(), CODE)


def test_share_count_reference_derivation_never_changes_actual_cash():
    notice = dict(eligible_shares=90, total_shares=100, actual_cash_per_share_before_tax=1,
                  actual_share_multiplier=1.2)
    result = reference_terms([notice])[0]
    assert result["reference_cash_per_share"] == .9 and result["reference_share_multiplier"] == 1.18
    assert result["actual_cash_per_share_before_tax"] == 1 and "reference_cash_per_share" not in notice


def fixtures():
    days = pd.bdate_range("2020-01-02", periods=25).strftime("%Y-%m-%d")
    return {CODE: pd.DataFrame([row(d, 10 - i * .01) for i, d in enumerate(days)])}


def test_corporate_adjusted_signal_ignores_future_events_and_ex_drop():
    days = pd.bdate_range("2020-01-02", periods=6).strftime("%Y-%m-%d")
    history = [{CODE: row(d, 9 if i == 5 else 10)} for i, d in enumerate(days)]
    actions = {(CODE, days[5]): {"share_multiplier": 1, "cash_per_share_before_tax": 1}}
    assert reversal_ranking(history, actions)[0][1] == pytest.approx(0)
    actions[CODE, "2024-01-01"] = {"share_multiplier": 1000, "cash_per_share_before_tax": 999}
    assert reversal_ranking(history, actions)[0][1] == pytest.approx(0)


def test_backtest_prefix_invariance_and_rejected_delisting_not_zero_return():
    frames = fixtures()
    original = copy.deepcopy(frames)
    full = run_cohort(frames, [], {}, start="2020-01-01", end="2020-02-10")
    prefix = run_cohort(frames, [], {}, start="2020-01-01", end="2020-01-20")
    assert prefix["journal"] == [j for j in full["journal"] if j["date"] <= "2020-01-20"]
    pd.testing.assert_frame_equal(frames[CODE], original[CODE])
    assert full["performance"] is not None and full["counts"]["fills"] > 0
    ended = run_cohort(frames, [], {CODE: "2020-01-15"}, start="2020-01-01", end="2020-02-10")
    assert ended["performance"] is None and ended["first_unknown_valuation_date"] == "2020-01-15"
    assert ended["final_account"]["positions"][0]["quantity"] > 0
    assert not [j for j in ended["journal"] if j["kind"] == "fill" and j["date"] >= "2020-01-15"]


def test_backtest_budgets_are_enforced():
    with pytest.raises(ValueError, match="budget"):
        run_cohort({str(i): pd.DataFrame() for i in range(101)}, [], {}, start="2020-01-01", end="2020-12-31")


def test_frozen_cohort_19_items_resolve_without_mutating_inputs():
    from qtrade.data.research_dataset import load_reviewed_cohort

    root = Path(__file__).resolve().parents[1] / "research/short_term_reversal_v2"
    frames, events, delistings, audit = load_reviewed_cohort(root)
    assert len(frames) == 100 and sum(len(f) for f in frames.values()) == 118103
    assert len(events) == 331 and len(delistings) == 7
    assert len(audit["duplicates"]) == 4 and len(audit["reference_resolutions"]) == 16
    assert not audit["blockers"] and len(audit["anomalies"]) == 1
    assert len({e["event_id"] for e in events}) == len(events)


@pytest.mark.parametrize("period", ["development", "exploratory_validation"])
def test_saved_small_run_journal_independently_rolls_forward_every_daily_account(period):
    from collections import defaultdict

    root = Path(__file__).resolve().parents[1] / "research/short_term_reversal_v2/accounting_run_v1"
    result = json.loads((root / f"{period}.json").read_bytes())
    events = {e["event_id"]: e for e in json.loads((root / "resolved_events.json").read_bytes())}
    by_day, inventory, entitlement, paid = defaultdict(list), defaultdict(int), {}, set()
    cash, reserve = D(100000), D(0)
    for entry in result["journal"]:
        by_day[entry["date"]].append(entry)
    for snapshot in result["daily_accounts"]:
        for entry in by_day[snapshot["date"]]:
            code = entry["code"]
            if entry["kind"] == "fill":
                value = D(entry["price"]) * entry["quantity"]
                assert value == D(entry["notional"])
                direction = 1 if entry["side"] == "buy" else -1
                inventory[code] += direction * entry["quantity"]
                cash -= direction * value + D(entry["fee"])
                assert inventory[code] >= 0
            elif entry["kind"] == "record_entitlement":
                assert entry["quantity"] == inventory[code]
                assert entry["event_id"] not in entitlement
                entitlement[entry["event_id"]] = entry["quantity"]
            elif entry["kind"] == "ex_entitlement":
                event = events[entry["event_id"]]
                qty = entitlement[entry["event_id"]]
                assert entry["recorded_quantity"] == qty
                assert D(entry["cash_receivable"]) == (qty * D(str(event["cash_per_share_before_tax"]))).quantize(D(".01"))
                inventory[code] += entry["whole_shares"]
                reserve += D(entry["tax_reserve"])
            elif entry["kind"] == "dividend_paid":
                assert entry["event_id"] not in paid
                assert entry["date"] >= events[entry["event_id"]]["cash_pay_date"]
                paid.add(entry["event_id"])
                cash += D(entry["cash"])
        assert cash == D(str(snapshot["cash"]))
        assert reserve == D(str(snapshot["tax_reserve"]))
        assert {c: q for c, q in inventory.items() if q} == {p["code"]: p["quantity"] for p in snapshot["positions"]}
        assert snapshot["net_assets"] == pytest.approx(
            float(cash - reserve) + snapshot["receivables"] + snapshot["market_value"])
