from __future__ import annotations

import ast
import copy
import importlib.util
import inspect
from decimal import Decimal as D
from pathlib import Path

import pandas as pd
import pytest

from qtrade.backtest import smc_accounting as original
from qtrade.backtest import smc_protected_accounting as candidate
from qtrade.strategies.smc_holding import Holding
from qtrade.strategies.smc_profit_protection import protect_at_close

CODE = "sh.600000"
DAYS = ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08", "2020-01-09"]


def rows():
    return [dict(session_date=d, vendor_code=CODE, adjustflag="3", open=10., high=10.1,
                 low=9.9, close=10., preclose=10., volume=1000000, amount=10000000,
                 vendor_trade_status="1", vendor_is_st="0", observed_activity_blocked=False) for d in DAYS]


def run(bars=None, events=None, engine=candidate, end=DAYS[-1]):
    bars = rows() if bars is None else bars
    signal = dict(code=CODE, confirmed_on=DAYS[0], earliest_entry_session=DAYS[1], confirmation_close=10.,
                  confirmation_atr14=1., stop_reference=9.5, kind="historical_research_intent_not_order")
    return engine.run_smc_accounting({CODE: pd.DataFrame(bars)}, events or [], {}, [signal], DAYS,
                                     start=DAYS[0], end=end)


def fills(result, side="sell"):
    return [j for j in result["journal"] if j["kind"] == "fill" and j["side"] == side]


def activated():
    bars = rows()
    bars[2].update(open=10., high=10.8, low=9.8, close=10.6)
    for i in range(3, len(bars)):
        bars[i].update(open=10.6, high=10.8, low=10.3, close=10.6, preclose=10.6)
    return bars


def action(**changes):
    return dict(event_id="event", code=CODE, record_date=DAYS[2], ex_date=DAYS[3], cash_pay_date=DAYS[4],
                bonus_listing_date=None, cash_per_share_before_tax=1., bonus_per_share=0.,
                capitalization_per_share=0.) | changes


def stripped(result):
    return {k: v for k, v in result.items() if k not in {"profit_protection_rule", "profit_protection_events"}}


def test_engine_diff_is_only_closing_guard_and_metadata():
    class RemoveGuard(ast.NodeTransformer):
        def visit_Assign(self, node):
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "protection_events":
                return None
            return self.generic_visit(node)

        def visit_If(self, node):
            if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "protect_at_close"
                   for n in ast.walk(node.test)):
                return None
            return self.generic_visit(node)

        def visit_Dict(self, node):
            pairs = [(k, v) for k, v in zip(node.keys, node.values, strict=True)
                     if not isinstance(k, ast.Constant) or k.value not in {"profit_protection_rule", "profit_protection_events"}]
            node.keys, node.values = [p[0] for p in pairs], [p[1] for p in pairs]
            return self.generic_visit(node)

    a = ast.parse(inspect.getsource(original.run_smc_accounting))
    b = RemoveGuard().visit(ast.parse(inspect.getsource(candidate.run_smc_accounting)))
    assert ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False)
    for name in ("HOLDING_RULES", "Holding", "HistoricalAccount", "entry_constraints", "checked_open",
                 "checked_intraday_sell", "prior_capacity", "buy_quantity", "sell_quantity", "historical_fee"):
        assert getattr(original, name) is getattr(candidate, name)


@pytest.mark.parametrize("mode", ["plain", "T1", "stop", "partial", "cash_action", "missing", "coordinate"])
def test_disabled_guard_exactly_preserves_accounting(monkeypatch, mode):
    bars, events = rows(), []
    if mode == "T1":
        bars[1]["low"] = 9.4
    elif mode in {"stop", "partial"}:
        bars[2]["low"] = 9.4
        if mode == "partial":
            bars[1]["volume"] = 20000
    elif mode == "cash_action":
        events = [action()]
        for r in bars[3:]:
            r.update(open=9., high=9.1, low=8.9, close=9., preclose=9.)
    elif mode == "missing":
        bars.pop(2)
    elif mode == "coordinate":
        bars[2]["preclose"] = 5.
    monkeypatch.setattr(candidate, "protect_at_close", lambda h, c: None)
    before = copy.deepcopy((bars, events, original.HOLDING_RULES))
    assert stripped(run(bars, events)) == run(bars, events, engine=original)
    assert (bars, events, original.HOLDING_RULES) == before


def holding():
    return Holding(DAYS[1], D(10), D("9.5"), D(11), D("11.5"), 400)


def test_exact_1r_close_arms_once_and_preserves_targets_and_initial_geometry():
    h = holding()
    assert protect_at_close(h, D("10.4999")) is None
    event = protect_at_close(h, D("10.5"))
    assert h.stop == h.entry_reference == 10
    assert (h.target2, h.target3, h.half_remaining, h.pending) == (11, D("11.5"), 400, None)
    assert event["initial_r_current_coordinates"] == "0.5"
    assert protect_at_close(h, D(12)) is None


@pytest.mark.parametrize("pending", ["stop", "target2", "target3", "ma60", "time20"])
def test_pending_exits_never_replaced(pending):
    h = holding()
    h.pending = pending
    before = copy.deepcopy(h)
    assert protect_at_close(h, D(11)) is None
    assert h == before


def test_coordinate_error_or_already_higher_stop_does_not_arm():
    h = holding()
    h.coordinate_error = "unknown"
    assert protect_at_close(h, D(11)) is None
    h.coordinate_error = None
    h.stop = D("10.2")
    assert protect_at_close(h, D(11)) is None and h.stop == D("10.2")


@pytest.mark.parametrize("price", ["NaN", "Infinity", "0", "-1"])
def test_invalid_closes_rejected(price):
    with pytest.raises((ValueError, ArithmeticError)):
        protect_at_close(holding(), D(price))


def test_intraday_high_alone_does_not_arm():
    bars = rows()
    bars[2]["high"] = 10.8
    result = run(bars)
    assert result["profit_protection_events"] == []
    assert stripped(result) == run(bars, engine=original)


def test_close_activation_cannot_retroactively_stop_same_bar():
    bars = activated()
    result = run(bars, end=DAYS[2])
    assert not fills(result)
    assert result["final_account"]["positions"][0]["quantity"] == 900
    event = result["profit_protection_events"][0]
    assert event["date"] == DAYS[2] and event["effective_from"] == DAYS[3]
    assert result["pending_holdings"][CODE]["stop"] == D("10.01")
    assert stripped(result)["journal"] == run(bars, engine=original, end=DAYS[2])["journal"]
    bars[3]["low"] = 10.
    changed = run(bars)
    assert fills(changed)[0]["date"] == DAYS[3]
    assert fills(changed)[0]["price"] == "10.00"
    assert changed["completed_trade_pnls"][0] < 0  # Price protection is not net breakeven.


def test_next_open_gap_is_not_filled_at_protected_entry_price():
    bars = activated()
    bars[3].update(open=9.7, high=10., low=9.6, close=9.8)
    bars[4]["preclose"] = 9.8
    result = run(bars)
    assert fills(result)[0]["price"] == "9.70"
    assert result["attempts"][-1]["reference"] == "9.7"


def test_T1_pending_stop_does_not_turn_into_price_protection():
    bars = activated()
    bars[1].update(low=9.4, high=10.8, close=10.6)
    bars[2]["preclose"] = 10.6
    result = run(bars)
    assert not result["profit_protection_events"]
    assert result["attempts"][1]["reason"] == "T1_or_bonus_listing_lock"
    assert fills(result)[0]["date"] == DAYS[2]


@pytest.mark.parametrize("problem", ["limit", "partial", "halt"])
def test_protected_stop_failures_and_partials_keep_original_retry_rules(problem):
    bars = activated()
    if problem == "partial":
        bars[2]["volume"] = 20000
        bars[3]["low"] = 10.
    elif problem == "limit":
        bars[3].update(open=9.54, high=10.6, low=9.54, close=10.)
        bars[4].update(open=10., high=10.2, low=9.8, close=10., preclose=10.)
        bars[5]["preclose"] = 10.
    else:
        bars[3].update(vendor_trade_status="0", observed_activity_blocked=True)
        bars[4].update(open=10., high=10.6, low=9.9, close=10.6)
    result = run(bars)
    sells = fills(result)
    if problem == "partial":
        assert [s["quantity"] for s in sells] == [200, 700]
        assert [s["date"] for s in sells] == [DAYS[3], DAYS[4]]
    else:
        assert [s["date"] for s in sells] == [DAYS[4] if problem == "limit" else DAYS[5]]
        expected = "opening_price_limit_queue_unknown" if problem == "limit" else "prior_volume_limit"
        assert expected in result["counts"]["rejections"]
    assert all(sum(a["date"] == d and a["side"] == "sell" for a in result["attempts"]) <= 1 for d in DAYS)


def test_protected_stop_still_has_priority_over_same_bar_profit_target():
    bars = activated()
    bars[3].update(high=11.7, low=10., close=11.)
    result = run(bars, end=DAYS[3])
    assert result["exit_decisions"] == [{"date": DAYS[3], "code": CODE, "exit": "stop"}]
    assert len(fills(result)) == 1 and fills(result)[0]["quantity"] == 900


def test_two_targets_are_not_recomputed_when_stop_is_raised():
    bars = activated()
    bars[3].update(open=10.8, high=11.7, low=10.7, close=11.5)
    result = run(bars, end=DAYS[3])
    assert [a["reference"] for a in result["attempts"] if a["side"] == "sell"] == ["11.03", "11.54"]
    assert [j["quantity"] for j in fills(result)] == [400, 500]


@pytest.mark.parametrize("bonus", [False, True])
def test_protected_coordinates_follow_actions_without_fake_stop(bonus):
    bars = activated()
    reference = 9.64 if bonus else 9.6
    for r in bars[3:]:
        r.update(open=reference, high=9.8, low=9.4, close=reference, preclose=reference)
    event = action(cash_per_share_before_tax=0., capitalization_per_share=.1, bonus_listing_date=DAYS[5]) if bonus else action()
    result = run(bars, [event])
    assert not fills(result)
    assert len(result["profit_protection_events"]) == 1
    h = result["pending_holdings"][CODE]
    assert h["stop"] == h["entry_reference"]
    assert h["target2"] > h["entry_reference"]
    assert len(result["coordinate_adjustments"]) == 1
    assert result["final_account"]["positions"][0]["quantity"] == (990 if bonus else 900)


def test_future_changes_do_not_change_armed_prefix():
    bars = activated()
    short = run(bars, end=DAYS[2])
    bars[-1].update(high=100., low=1.)
    long = run(bars, [action(record_date=DAYS[4], ex_date=DAYS[5], cash_pay_date=DAYS[5])])
    assert short["journal"] == [j for j in long["journal"] if j["date"] <= DAYS[2]]
    assert short["daily_accounts"] == long["daily_accounts"][:3]
    assert short["profit_protection_events"] == [e for e in long["profit_protection_events"] if e["date"] <= DAYS[2]]


def test_period_end_activation_is_not_a_forced_last_close_exit():
    bars = rows()
    bars[-1].update(high=10.8, low=9.8, close=10.6)
    result = run(bars)
    assert not fills(result)
    assert result["profit_protection_events"][0]["effective_from"] is None
    assert result["final_account"]["positions"]


def test_entry_day_can_arm_only_for_next_session_without_violating_T1():
    bars = activated()
    bars[1].update(high=10.8, low=9.8, close=10.6)
    bars[2].update(preclose=10.6, low=10., close=10.6)
    first = run(bars, end=DAYS[1])
    assert not fills(first)
    assert first["profit_protection_events"][0]["date"] == DAYS[1]
    result = run(bars)
    assert fills(result)[0]["date"] == DAYS[2]


def test_protected_stop_respects_bonus_listing_lock_and_full_odd_lot_retry():
    bars = activated()
    for r in bars[3:]:
        r.update(open=9.64, high=9.8, low=9.4, close=9.64, preclose=9.64)
    bars[4]["low"] = 9.
    event = action(cash_per_share_before_tax=0., capitalization_per_share=.1, bonus_listing_date=DAYS[5])
    result = run(bars, [event])
    assert [j["quantity"] for j in fills(result)] == [900, 90]
    assert [j["date"] for j in fills(result)] == [DAYS[4], DAYS[5]]
    assert len(result["profit_protection_events"]) == 1


def runner():
    path = Path(__file__).resolve().parents[1] / "scripts/run_smc_profit_protection.py"
    spec = importlib.util.spec_from_file_location("profit_runner", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_protocol_preparation_does_not_replay_data(monkeypatch):
    from qtrade.data import research_dataset

    def forbidden(*args, **kwargs):
        raise AssertionError("protocol preparation must not read prices or backtest")
    monkeypatch.setattr(research_dataset, "load_reviewed_cohort", forbidden)
    monkeypatch.setattr(original, "run_smc_accounting", forbidden)
    monkeypatch.setattr(candidate, "run_smc_accounting", forbidden)
    p = runner().prepare_protocol()
    assert len(p["selection"]) == 100 and p["budget"]["max_backtests"] == 4
    assert not p["parameter_search"] and p["only_added_rule"]["activation_r"] == 1


def test_unknown_valuation_is_not_reported_as_zero_performance():
    raw = dict(performance=None, daily_accounts=[], counts=dict(entry_intents=0, round_trips=0, rejections={}),
               fees=0, modeled_slippage=0, final_account={}, pending_holdings={}, profit_protection_events=[])
    comparison = runner().compare_period(raw, raw, {"original": None, "protected": None})
    assert comparison["metrics"]["total_return"] == dict(original=None, protected=None, difference=None)
    assert comparison["account_reconciled"] == dict(original=None, protected=None)
    assert not comparison["matched_entry_cycles"]
