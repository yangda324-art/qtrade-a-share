from __future__ import annotations

import copy
from decimal import Decimal as D

import pandas as pd
import pytest

from qtrade.backtest.momentum_accounting import acceptance, reconcile_momentum, run_momentum
from qtrade.execution.historical_account import historical_fee
from qtrade.execution.historical_costs import CostScenarioAccount, scenario_fee
from qtrade.risk.research_momentum import scenario_open
from qtrade.strategies.research_momentum import MomentumHistory

CODE = "sh.600000"


def row(day, close=10., previous=10., code=CODE, **changes):
    return dict(session_date=day, vendor_code=code, adjustflag="3", open=close, close=close,
                preclose=previous, volume=1000000, amount=10000000, vendor_trade_status="1",
                vendor_is_st="0", observed_activity_blocked=False) | changes


def fixture(count=100, codes=(CODE,)):
    days = pd.bdate_range("2020-01-02", periods=count).strftime("%Y-%m-%d").tolist()
    values = [10 * 1.002**i if i < 70 else 10 * 1.002**69 * .99**(i - 69) for i in range(count)]
    frames = {code: pd.DataFrame([row(day, v, values[i - 1] if i else v, code)
                                 for i, (day, v) in enumerate(zip(days, values, strict=True))]) for code in codes}
    return days, frames


def run(days, frames, events=None, delistings=None, **kw):
    return run_momentum(frames, events or [], delistings or {}, days,
                        start=kw.pop("start", days[0]), end=kw.pop("end", days[-1]), **kw)


def action(days, index=63, cash=.2, bonus=0):
    return dict(event_id="fixture-event", code=CODE, announcement_date=days[index - 2],
                record_date=days[index - 1], ex_date=days[index], cash_pay_date=days[index + 2],
                bonus_listing_date=days[index + 3] if bonus else None, cash_per_share_before_tax=cash,
                bonus_per_share=bonus, capitalization_per_share=0, share_multiplier=1 + bonus)


def apply_action(frames, days, event):
    frame = frames[CODE]
    i = days.index(event["ex_date"])
    mult, cash = event["share_multiplier"], event["cash_per_share_before_tax"]
    for n in range(i, len(frame)):
        for field in ("open", "close", "preclose"):
            frame.loc[n, field] = (frame.loc[n, field] - cash) / mult


def test_no_signal_before_61_observations_and_next_session_only():
    days, frames = fixture()
    result = run(days, frames)
    first = next(j for j in result["journal"] if j["kind"] == "fill")
    assert first["date"] == days[61] and first["side"] == "buy"
    assert not result["decisions"][59]["entries"]
    assert result["decisions"][60]["entries"][0]["code"] == CODE
    assert reconcile_momentum(result, [], frames, {})["journal_exact"]


def test_equal_momentum_ties_code_order_max_five_no_pyramiding_and_entry_caps():
    codes = tuple(f"sh.{600000 + i}" for i in range(6))
    days, frames = fixture(codes=tuple(reversed(codes)))
    result = run(days, frames, end=days[68])
    buys = [j for j in result["journal"] if j["kind"] == "fill" and j["side"] == "buy"]
    assert [j["code"] for j in buys] == list(codes[:5])
    assert all(D(j["notional"]) + D(j["fee"]) <= 15000 for j in buys)
    assert len(result["daily_accounts"][61]["positions"]) == 5
    assert result["counts"]["rejections"]["maximum_positions"] > 0


def test_entry_open_does_not_use_current_close_volume_or_future_rows():
    days, frames = fixture()
    original = run(days, frames, end=days[61])
    mutated = copy.deepcopy(frames)
    mutated[CODE].loc[61, ["close", "volume"]] = [100, 1]
    current = run(days, mutated, end=days[61])
    assert current["journal"] == original["journal"]
    mutated[CODE].loc[90:, ["close", "open", "preclose"]] = 999
    assert run(days, mutated, end=days[61])["journal"] == original["journal"]


def test_prefix_invariance_and_input_immutability():
    days, frames = fixture()
    copy_frame = frames[CODE].copy(deep=True)
    full, prefix = run(days, frames), run(days, frames, end=days[80])
    assert prefix["journal"] == [j for j in full["journal"] if j["date"] <= days[80]]
    assert prefix["daily_accounts"] == full["daily_accounts"][:81]
    pd.testing.assert_frame_equal(frames[CODE], copy_frame)


def test_last_session_intent_not_filled_and_warmup_does_not_trade():
    days, frames = fixture()
    result = run(days, frames, start=days[60], end=days[60])
    assert result["decisions"][0]["entries"] and not result["journal"]
    later = run(days, frames, start=days[62], end=days[65])
    assert min(j["date"] for j in later["journal"]) == days[63]


def test_action_adjusted_signal_is_flat_for_cash_and_shares_and_no_future_terms():
    days, _ = fixture()
    history = MomentumHistory(CODE)
    for i, day in enumerate(days[:65]):
        evt = action(days, 62, cash=1., bonus=1.) if i == 62 else None
        close = 10 if i < 62 else 4.5
        state = history.update(day, row(day, close, close), evt)
    assert state["score"] == pytest.approx(0) and not state["buy"]
    assert not state["exit"]
    with pytest.raises(ValueError, match="monotonic"):
        history.update(days[64], row(days[64]))


@pytest.mark.parametrize("changes", [{"vendor_trade_status": "0"}, {"observed_activity_blocked": True},
                                    {"close": float("nan")}, {"preclose": 9}, {"vendor_is_st": "?"}])
def test_bad_observation_resets_signal_window(changes):
    days, frames = fixture()
    h = MomentumHistory(CODE)
    for r in frames[CODE].iloc[:61].to_dict("records"):
        h.update(r["session_date"], r)
    state = h.update(days[61], frames[CODE].iloc[61].to_dict() | changes)
    assert not state["buy"] and not h.values and state["reason"]


def test_st_blocks_new_buys_but_keeps_exit_index_and_unknown_event_not_used():
    days, frames = fixture()
    h = MomentumHistory(CODE)
    for r in frames[CODE].iloc[:61].to_dict("records"):
        h.update(r["session_date"], r)
    r = frames[CODE].iloc[61].to_dict() | {"vendor_is_st": "1"}
    assert not h.update(days[61], r)["buy"] and len(h.values) == 61
    state = h.update(days[62], frames[CODE].iloc[62].to_dict(), action(days, 62) | {"announcement_date": days[63]})
    assert state["reason"] == "action_not_known_by_ex_date" and not h.values


def test_failed_sell_retries_on_rebound_and_is_never_cancelled():
    days, frames = fixture()
    baseline = run(days, frames)
    first_sell = next(a for a in baseline["attempts"] if a["side"] == "sell")
    n = days.index(first_sell["date"])
    frames[CODE].loc[n, "vendor_trade_status"] = "0"
    # Halted session has zero usable prior volume for the following session.
    stressed = run(days, frames)
    attempts = [a for a in stressed["attempts"] if a["side"] == "sell"]
    assert attempts[0]["reason"] == "halt_or_ambiguous_activity"
    assert attempts[1]["reason"] == "T1_listing_or_prior_volume_limit"
    assert attempts[2]["filled"] > 0
    assert len({a["signal_date"] for a in attempts}) == 1


def test_dividend_bonus_ledger_and_no_artificial_ex_return():
    days, frames = fixture()
    event = action(days, bonus=.1)
    apply_action(frames, days, event)
    result = run(days, frames, [event])
    assert result["performance"] is not None
    issued = next(j for j in result["journal"] if j["kind"] == "ex_entitlement")
    assert issued["whole_shares"] > 0 and float(issued["cash_receivable"]) > 0
    paid = next(j for j in result["journal"] if j["kind"] == "dividend_paid")
    assert paid["date"] == event["cash_pay_date"]
    assert reconcile_momentum(result, [event], frames, {})["closed_pnls_exact"]


@pytest.mark.parametrize("kind", ["missing", "delisted", "fraction", "reference"])
def test_unknown_holdings_fail_closed_not_zero_or_discarded(kind):
    days, frames = fixture()
    events, endings = [], {}
    if kind == "missing":
        frames[CODE] = frames[CODE].drop(index=63)
    elif kind == "delisted":
        endings[CODE] = days[63]
    elif kind == "reference":
        frames[CODE].loc[63, "preclose"] = 7
    else:
        events = [action(days, bonus=.003)]
        apply_action(frames, days, events[0])
    result = run(days, frames, events, endings)
    assert result["performance"] is None and result["first_unknown_valuation_date"] == days[63]
    assert not acceptance(result)["passed"]
    assert not [a for a in result["attempts"] if a["date"] > days[63] and a["side"] == "buy" and a["filled"]]
    assert reconcile_momentum(result, events, frames, endings)["journal_exact"]


def test_double_fees_are_booked_and_T1_remains_a_hard_gate():
    a = CostScenarioAccount(D(10000), [], 2)
    a.begin_day("2023-08-28")
    a.trade(CODE, "buy", 100, D(10))
    assert a.cash == D(9000) - 2 * historical_fee(a.day, D(1000), "buy")
    with pytest.raises(ValueError, match=r"T\+1"):
        a.trade(CODE, "sell", 100, D(10))
    a.close_day()
    a.begin_day("2023-08-29")
    a.trade(CODE, "sell", 100, D(10))
    assert a.completed_pnls()[0] == float(a.cash - 10000)
    assert all(D(j["fee"]) == 2 * historical_fee(j["date"], D(j["notional"]), j["side"])
               for j in a.journal)


def test_stress_cash_checked_before_mutation_and_double_slippage_not_double_rounded_value():
    a = CostScenarioAccount(D(1008), [], 2)
    a.begin_day("2020-01-02")
    with pytest.raises(ValueError, match="cash"):
        a.trade(CODE, "buy", 100, D(10))
    assert a.cash == 1008 and not a.journal and not a.cycles
    r = row("2020-01-02", close=10, open=10.50, previous=10.50)
    assert scenario_open(CODE, r["session_date"], "buy", r, 1)[0] == D("10.51")
    assert scenario_open(CODE, r["session_date"], "buy", r, 2)[0] == D("10.51")
    assert scenario_open(CODE, r["session_date"], "buy", r | {"open": 11.55}, 2)[0] is None
    with pytest.raises(ValueError):
        scenario_fee(a.day, D(1000), "buy", 3)


def test_stress_replays_exactly_with_actions_and_changes_only_cost_assumptions():
    days, frames = fixture()
    event = action(days, bonus=.1)
    apply_action(frames, days, event)
    result = run(days, frames, [event], cost_multiplier=2)
    assert reconcile_momentum(result, [event], frames, {})["journal_exact"]
    assert all(D(j["fee"]) == 2 * historical_fee(j["date"], D(j["notional"]), j["side"])
               for j in result["journal"] if j["kind"] == "fill")


def test_reconciliation_detects_mutated_cash_or_fee():
    days, frames = fixture()
    result = run(days, frames)
    result["daily_accounts"][65]["cash"] += 1
    with pytest.raises(ValueError, match="replay"):
        reconcile_momentum(result, [], frames, {})


def test_no_2025_or_oversized_frames_or_duplicate_dates():
    days, frames = fixture()
    with pytest.raises(ValueError, match="budget"):
        run(days, frames, end="2025-12-31")
    bad = {CODE: pd.concat([frames[CODE], frames[CODE]])}
    with pytest.raises(ValueError, match="identity"):
        run(days, bad)


def test_fixed_acceptance_gates_and_no_trade_count_requirement_added_to_stress():
    base = {"performance": {"total_return": .01, "max_drawdown": -.15},
            "first_unknown_valuation_date": None, "counts": {"round_trips": 20}}
    assert acceptance(base)["passed"]
    for field, value in (("total_return", 0), ("total_return", float("nan")), ("max_drawdown", -.151)):
        bad = copy.deepcopy(base)
        bad["performance"][field] = value
        assert not acceptance(bad)["passed"]
    base["counts"]["round_trips"] = 19
    assert not acceptance(base)["passed"] and acceptance(base, stress=True)["passed"]
