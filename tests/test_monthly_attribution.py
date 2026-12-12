from __future__ import annotations

import copy
import importlib.util
from decimal import Decimal as D
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("offline_monthly_attribution", ROOT / "src/qtrade/backtest/monthly_attribution.py")
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)

CODE = "sz.000001"
DAYS = ["2023-01-03", "2023-01-04", "2023-01-05", "2023-01-06"]


def snapshot(day, cash, qty, value, *, receivable=0, tax=0, halted=False):
    return {"date": day, "cash": cash, "receivables": receivable, "tax_reserve": tax,
            "market_value": value, "net_assets": cash + receivable + value - tax,
            "unknown_claims": [], "indicative_halted_marks": [CODE] if halted else [],
            "positions": [{"code": CODE, "quantity": qty, "sellable": 0 if day == DAYS[0] else qty,
                           "value": value, "status": "marked"}] if qty else []}


def fixture():
    return {"schema": "monthly_momentum_accounting_v1", "period": [DAYS[0], DAYS[-1]],
            "first_unknown_valuation_date": None,
            "performance": {"initial_equity": 100000, "final_equity": 99890},
            "daily_accounts": [snapshot(DAYS[0], 98995, 100, 1400),
                               snapshot(DAYS[1], 98995, 100, 1100),
                               snapshot(DAYS[2], 98995, 100, 990), snapshot(DAYS[3], 99890, 0, 0)],
            "journal": [dict(date=DAYS[0], kind="fill", code=CODE, side="buy", quantity=100,
                             price="10", notional="1000", fee="5"),
                        dict(date=DAYS[3], kind="fill", code=CODE, side="sell", quantity=100,
                             price="9", notional="900", fee="5")],
            "decisions": [{"date": day, "pending_exits": {CODE: {"date": DAYS[2]}} if day == DAYS[2] else {}}
                          for day in DAYS],
            "attempts": [{"date": DAYS[3], "code": CODE, "side": "sell", "signal_date": DAYS[2],
                          "filled": 100, "reason": None, "remaining": 0}],
            "month_reviews": [{"date": DAYS[2], "pending_exits": [CODE], "selected": []}],
            "completed_cycles": [{"code": CODE, "opened": DAYS[0], "closed": DAYS[3], "buys": "1005",
                                  "sells": "895", "dividends": "0", "tax_reserve": "0"}],
            "completed_trade_pnls": [-110], "open_cycles": 0}


def test_t1_peak_and_signed_exit_parts_reconcile_without_mutation():
    archive = fixture()
    before = copy.deepcopy(archive)
    result = analysis.attribute(archive)
    c = result["cycles"][0]
    assert archive == before
    assert c["peak"]["date"] == DAYS[1] and c["peak"]["pnl"] == 95
    assert c["all_marks_peak"]["pnl"] == 395
    assert c["profit_group"] == "positive_at_least_5pct"
    assert c["net_pnl"] == -110 and c["exit"]["first_attempt_session_lag"] == 1
    assert c["exit"]["decomposition"]["peak_to_first_review"] == 110
    assert c["exit"]["decomposition"]["exit_signal_to_first_attempt"] == 95
    assert sum(c["exit"]["decomposition"].values()) == 205
    assert result["summary"]["daily_reconciliations"] == 4


def test_retained_month_end_is_separated_from_first_review_wait():
    a = fixture()
    a["month_reviews"].insert(0, {"date": DAYS[1], "pending_exits": [], "selected": [[CODE, .5]]})
    e = analysis.attribute(a)["cycles"][0]["exit"]
    assert e["retained_reviews_after_peak"] == 1
    assert e["decomposition"]["peak_to_first_review"] == 0
    assert e["decomposition"]["first_review_to_exit_signal"] == 110


def test_negative_component_is_not_clipped_to_manufacture_loss():
    a = fixture()
    a["journal"][-1].update(price="9.5", notional="950")
    a["completed_cycles"][0]["sells"] = "945"
    a["completed_trade_pnls"] = [-60]
    a["daily_accounts"][2] = snapshot(DAYS[2], 98995, 100, 900)
    a["daily_accounts"][3] = snapshot(DAYS[3], 99940, 0, 0)
    a["performance"]["final_equity"] = 99940
    e = analysis.attribute(a)["cycles"][0]["exit"]
    assert e["decomposition"]["exit_signal_to_first_attempt"] == -45
    assert sum(e["decomposition"].values()) == 155


def test_dividend_receivable_payment_tax_and_bonus_not_double_counted():
    a = fixture()
    a["journal"][1:1] = [
        dict(date=DAYS[0], kind="record_entitlement", code=CODE, event_id="e", quantity=100),
        dict(date=DAYS[1], kind="ex_entitlement", code=CODE, event_id="e", recorded_quantity=100,
             cash_receivable="100", whole_shares=100, fractional_claim="0", tax_reserve="20"),
        dict(date=DAYS[2], kind="dividend_paid", code=CODE, event_id="e", cash="100")]
    a["journal"][-1].update(quantity=200, price="4.5")
    a["attempts"][0]["filled"] = 200
    a["completed_cycles"][0].update(dividends="100", tax_reserve="20")
    a["completed_trade_pnls"] = [-30]
    a["daily_accounts"] = [snapshot(DAYS[0], 98995, 100, 1000),
                            snapshot(DAYS[1], 98995, 200, 1100, receivable=100, tax=20),
                            snapshot(DAYS[2], 99095, 200, 990, tax=20), snapshot(DAYS[3], 99990, 0, 0, tax=20)]
    a["performance"]["final_equity"] = 99970
    r = analysis.attribute(a)
    assert r["cycles"][0]["peak"]["pnl"] == 175
    assert r["summary"]["account_pnl"] == -30


def test_halted_and_locked_peaks_are_not_executable_evidence():
    a = fixture()
    a["daily_accounts"][1]["indicative_halted_marks"] = [CODE]
    c = analysis.attribute(a)["cycles"][0]
    assert c["peak"]["pnl"] == -15 and c["profit_group"] == "no_positive"


def test_open_position_is_not_completed_and_boundary_exit_not_failure():
    a = fixture()
    a["journal"].pop()
    a["attempts"] = []
    a["completed_cycles"] = []
    a["completed_trade_pnls"] = []
    a["open_cycles"] = 1
    a["decisions"][2]["pending_exits"] = {}
    a["decisions"][3]["pending_exits"] = {CODE: {"date": DAYS[3]}}
    a["month_reviews"][0]["date"] = DAYS[3]
    a["daily_accounts"][3] = snapshot(DAYS[3], 98995, 100, 1200)
    a["performance"]["final_equity"] = 100195
    r = analysis.attribute(a)
    assert r["summary"]["closed_pnl"] == 0 and r["summary"]["open_pnl"] == 195
    assert r["cycles"][0]["exit"]["status"] == "pending_at_boundary"
    assert r["summary"]["failed_sell_attempts"] == 0


def test_failed_sell_then_recovery_is_retry_not_month_end_delay():
    a = fixture()
    a["decisions"][1]["pending_exits"] = {CODE: {"date": DAYS[1]}}
    a["decisions"][2]["pending_exits"] = {CODE: {"date": DAYS[1]}}
    a["month_reviews"][0]["date"] = DAYS[1]
    a["attempts"][0]["signal_date"] = DAYS[1]
    a["attempts"].insert(0, dict(date=DAYS[2], code=CODE, side="sell", signal_date=DAYS[1],
                               filled=0, remaining=100, reason="fixture_limit"))
    e = analysis.attribute(a)["cycles"][0]["exit"]
    assert e["failed_attempts"] == 1
    assert e["decomposition"]["first_attempt_to_close"] == 95


def test_peak_after_signal_is_not_forced_into_negative_time_sequence():
    a = fixture()
    a["decisions"][0]["pending_exits"] = {CODE: {"date": DAYS[0]}}
    for d in a["decisions"][1:3]:
        d["pending_exits"] = {CODE: {"date": DAYS[0]}}
    a["month_reviews"][0]["date"] = DAYS[0]
    a["attempts"][0]["signal_date"] = DAYS[0]
    e = analysis.attribute(a)["cycles"][0]["exit"]
    assert e["decomposition"] is None and e["decomposition_status"] == "peak_after_exit_signal"


def test_partial_sale_separates_mixed_first_attempt_mark_from_final_sale():
    a = fixture()
    a["decisions"][1]["pending_exits"] = {CODE: {"date": DAYS[1]}}
    a["decisions"][2]["pending_exits"] = {CODE: {"date": DAYS[1]}}
    a["month_reviews"][0]["date"] = DAYS[1]
    a["attempts"][0].update(signal_date=DAYS[1], filled=50)
    a["attempts"].insert(0, dict(date=DAYS[2], code=CODE, side="sell", signal_date=DAYS[1],
                               filled=50, remaining=50, reason=None))
    a["journal"][-1].update(quantity=50, notional="450")
    a["journal"].insert(1, dict(date=DAYS[2], kind="fill", code=CODE, side="sell", quantity=50,
                              price="10", notional="500", fee="5"))
    a["completed_cycles"][0]["sells"] = "940"
    a["completed_trade_pnls"] = [-65]
    a["daily_accounts"][2] = snapshot(DAYS[2], 99490, 50, 450)
    a["daily_accounts"][3] = snapshot(DAYS[3], 99935, 0, 0)
    a["performance"]["final_equity"] = 99935
    e = analysis.attribute(a)["cycles"][0]["exit"]
    assert e["partial_attempts"] == 1 and e["failed_attempts"] == 0
    assert e["decomposition"]["first_attempt_to_close"] == 5


def test_post_close_cash_entitlement_stays_with_original_cycle():
    a = fixture()
    day = "2023-01-09"
    a["period"][1] = day
    a["journal"].insert(1, dict(date=DAYS[2], kind="record_entitlement", code=CODE,
                              event_id="after", quantity=100))
    a["journal"] += [dict(date=day, kind="ex_entitlement", code=CODE, event_id="after",
                          recorded_quantity=100, cash_receivable="100", whole_shares=0,
                          fractional_claim="0", tax_reserve="20"),
                     dict(date=day, kind="dividend_paid", code=CODE, event_id="after", cash="100")]
    a["completed_cycles"][0].update(dividends="100", tax_reserve="20")
    a["completed_trade_pnls"] = [-30]
    a["daily_accounts"].append(snapshot(day, 99990, 0, 0, tax=20))
    a["decisions"].append({"date": day, "pending_exits": {}})
    a["performance"]["final_equity"] = 99970
    c = analysis.attribute(a)["cycles"][0]
    assert c["net_pnl"] == -30
    assert c["exit"]["decomposition"]["post_close_entitlements"] == -80


def test_same_stock_reentry_has_distinct_cycles_and_aggregates():
    a = fixture()
    day = "2023-01-09"
    a["period"][1] = day
    a["daily_accounts"].append(snapshot(day, 98885, 100, 1200))
    a["daily_accounts"][-1]["positions"][0]["sellable"] = 0
    a["journal"].append(dict(date=day, kind="fill", code=CODE, side="buy", quantity=100,
                             price="10", notional="1000", fee="5"))
    a["decisions"].append({"date": day, "pending_exits": {}})
    a["performance"]["final_equity"] = 100085
    a["open_cycles"] = 1
    r = analysis.attribute(a)
    assert len(r["cycles"]) == 2 and r["cycles"][1]["profit_group"] == "unobserved"
    assert r["symbols"][0]["closed_pnl"] == -110
    assert r["symbols"][0]["open_pnl"] == 195
    assert r["symbols"][0]["net_pnl"] == 85


@pytest.mark.parametrize("peak,expected", [(0, "no_positive"), (D("50.249"), "positive_below_5pct"),
                                         (D("50.25"), "positive_at_least_5pct")])
def test_descriptive_bucket_boundary_is_fixed(peak, expected):
    assert analysis._group({"pnl": peak}, D(1005)) == expected


@pytest.mark.parametrize("problem", ["nav", "quantity", "unknown", "future", "nan", "journal_kind", "missing_decision", "attempt"])
def test_bad_or_future_archive_fails_closed(problem):
    a = fixture()
    if problem == "nav":
        a["daily_accounts"][1]["net_assets"] += 1
    elif problem == "quantity":
        a["daily_accounts"][1]["positions"][0]["quantity"] += 1
    elif problem == "unknown":
        a["daily_accounts"][1]["unknown_claims"] = ["unknown"]
    elif problem == "future":
        a["period"][1] = "2025-01-02"
    elif problem == "nan":
        a["journal"][0]["fee"] = "NaN"
    elif problem == "journal_kind":
        a["journal"][0]["kind"] = "unrecognized_event"
    elif problem == "attempt":
        a["attempts"][0]["filled"] -= 1
    else:
        a["decisions"].pop()
    with pytest.raises(ValueError):
        analysis.attribute(a)


def test_budget_checked_per_day_and_decimal_json_is_exact():
    calls = []
    r = analysis.attribute(fixture(), lambda: calls.append(1))
    assert len(calls) == 4
    assert analysis.json_ready(r)["summary"]["closed_pnl"] == "-110"
