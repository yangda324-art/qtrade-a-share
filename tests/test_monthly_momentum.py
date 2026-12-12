from __future__ import annotations

import ast
import copy
from decimal import ROUND_HALF_UP
from decimal import Decimal as D
from pathlib import Path

import pandas as pd
import pytest

from qtrade.backtest.monthly_momentum import reconcile_monthly, run_monthly_momentum
from qtrade.execution.historical_account import historical_fee
from qtrade.strategies.research_monthly_momentum import (
    RULES,
    MonthlyMomentumHistory,
    month_end_sessions,
    select_monthly,
)
from tests.test_fixed_momentum import CODE, action, apply_action, row


def fixture(count=370, codes=(CODE,)):
    days = pd.bdate_range("2020-01-02", periods=count).strftime("%Y-%m-%d").tolist()
    values = [10 * 1.001**i for i in range(count)]
    frames = {c: pd.DataFrame([row(d, v, values[i - 1] if i else v, c)
                               for i, (d, v) in enumerate(zip(days, values, strict=True))]) for c in codes}
    return days, frames


def reviews(days):
    return sorted(d for d in month_end_sessions(days) if "2021-01-04" <= d <= days[-1])


def run(days, frames, events=None, endings=None, **kw):
    return run_monthly_momentum(frames, events or [], endings or {}, days,
                               start=kw.pop("start", "2021-01-04"), end=kw.pop("end", days[-1]), **kw)


def fills(result, side=None):
    return [j for j in result["journal"] if j["kind"] == "fill" and (side is None or j["side"] == side)]


def test_exact_252_21_index_and_current_recent_month_is_excluded():
    days, frames = fixture()
    h = MonthlyMomentumHistory(CODE)
    states = [h.update(r["session_date"], r) for r in frames[CODE].iloc[:253].to_dict("records")]
    assert not any(s["eligible"] for s in states[:252])
    assert states[252]["score"] == pytest.approx(1.001**231 - 1)
    other = frames[CODE].copy()
    for i in range(232, 253):
        other.loc[i, "close"] *= .98
        other.loc[i, "preclose"] = other.loc[i - 1, "close"]
    b = MonthlyMomentumHistory(CODE)
    for r in other.iloc[:253].to_dict("records"):
        s = b.update(r["session_date"], r)
    assert s["score"] == states[-1]["score"]
    assert s["eligible"]
    with pytest.raises(ValueError, match="monotonic"):
        b.update(days[252], other.iloc[252].to_dict())


def test_zero_negative_and_ST_are_not_candidates():
    days, _ = fixture()
    for growth, st in ((1., "0"), (.999, "0"), (1.001, "1")):
        h = MonthlyMomentumHistory(CODE)
        for i, d in enumerate(days[:253]):
            s = h.update(d, row(d, 10 * growth**i, 10 * growth**max(i - 1, 0), vendor_is_st=st))
        assert not s["eligible"] and s["score"] is not None
        assert len(h.values) == 253


@pytest.mark.parametrize("bad", [None, {"vendor_trade_status": "0"}, {"observed_activity_blocked": True},
                                {"close": float("nan")}, {"preclose": 7}, {"vendor_is_st": "?"}])
def test_missing_invalid_or_halt_resets_long_window(bad):
    days, frames = fixture()
    h = MonthlyMomentumHistory(CODE)
    for r in frames[CODE].iloc[:253].to_dict("records"):
        h.update(r["session_date"], r)
    r = frames[CODE].iloc[253].to_dict()
    s = h.update(days[253], None if bad is None else r | bad)
    assert not s["eligible"] and s["reason"] and not h.values
    s = h.update(days[254], frames[CODE].iloc[254].to_dict())
    assert not s["eligible"] and len(h.values) == 1


def test_effective_cash_and_bonus_keep_signal_coordinate_flat():
    days, _ = fixture()
    h = MonthlyMomentumHistory(CODE)
    for i, d in enumerate(days[:280]):
        evt = action(days, 255, cash=1., bonus=1.) if i == 255 else None
        v = 10 if i < 255 else 4.5
        s = h.update(d, row(d, v, v), evt)
    assert s["score"] == pytest.approx(0) and not s["eligible"]
    assert h.values[-1] == pytest.approx(1)


def test_exchange_calendar_month_end_not_data_end_or_every_21_rows():
    cal = ["2021-01-28", "2021-01-29", "2021-02-01", "2021-02-26", "2021-03-01", "2021-03-02"]
    assert month_end_sessions(cal) == {"2021-01-29", "2021-02-26"}
    assert month_end_sessions(["2024-12-30", "2024-12-31"]) == {"2024-12-31"}
    with pytest.raises(ValueError):
        month_end_sessions(list(reversed(cal)))


def test_top_five_ties_and_known_delistings_do_not_use_future_delisting_dates():
    state = {f"sh.{600000+i}": {"eligible": True, "score": .1} for i in reversed(range(7))}
    a = select_monthly(state, "2021-01-29", {CODE: "2021-02-01", "sh.600001": "2021-01-29"})
    assert [c for c, _ in a] == [CODE, "sh.600002", "sh.600003", "sh.600004", "sh.600005"]


def test_monthly_first_entry_warmup_and_renewal_without_pyramiding():
    days, frames = fixture()
    result = run(days, frames)
    buys = fills(result, "buy")
    first = reviews(days)[0]
    assert len(buys) == 1 and buys[0]["date"] == days[days.index(first) + 1]
    assert all(d["date"] in month_end_sessions(days) for d in result["decisions"] if d["entries"])
    assert len(result["month_reviews"]) == len(reviews(days))
    assert all(r["selected"][0][0] == CODE for r in result["month_reviews"])
    assert not fills(result, "sell")
    assert reconcile_monthly(result, [], frames, {})["journal_exact"]


def test_no_MA_exit_during_month_and_no_same_close_execution():
    days, frames = fixture()
    d = reviews(days)[0]
    n = days.index(d) + 1
    frames[CODE].loc[n:, ["close", "open", "preclose"]] *= .95
    frames[CODE].loc[n, "open"] = frames[CODE].loc[n - 1, "close"]
    frames[CODE].loc[n, "preclose"] = frames[CODE].loc[n - 1, "close"]
    result = run(days, frames, end=days[n + 3])
    assert len(fills(result)) == 1 and fills(result)[0]["side"] == "buy"
    assert not result["pending_exits"]


def test_first_five_only_no_sixth_substitution_no_daily_retry_after_failed_buy():
    codes = tuple(f"sh.{600000+i}" for i in range(6))
    days, frames = fixture(codes=codes)
    n = days.index(reviews(days)[0]) + 1
    frames[CODE].loc[n, "open"] = float((D(str(frames[CODE].loc[n, "preclose"])) * D("1.10")).quantize(
        D(".01"), rounding=ROUND_HALF_UP))
    result = run(days, frames, end=days[n + 4])
    buys = fills(result, "buy")
    assert [j["code"] for j in buys] == list(codes[1:5])
    assert all(D(j["notional"]) + D(j["fee"]) <= 15000 for j in buys)
    assert len(result["attempts"]) == 5 and all(a["date"] == days[n] for a in result["attempts"])
    assert result["month_reviews"][0]["eligible_count"] == 6


def test_zero_candidates_stays_cash_and_never_fabricates_returns():
    days, frames = fixture()
    frames[CODE].loc[:, ["open", "close", "preclose"]] = 10.
    r = run(days, frames)
    assert not fills(r) and r["performance"]["total_return"] == 0
    assert r["performance"]["win_rate"] is None and r["counts"]["round_trips"] == 0


def exiting_fixture():
    days, frames = fixture()
    month = reviews(days)[1]
    n = days.index(month)
    frames[CODE].loc[n, "vendor_is_st"] = "1"
    return days, frames, n


def test_not_selected_exits_next_open_only_then_waits_for_next_month():
    days, frames, n = exiting_fixture()
    r = run(days, frames, end=days[n + 5])
    assert [j["side"] for j in fills(r)] == ["buy", "sell"]
    assert fills(r, "sell")[0]["date"] == days[n + 1]
    assert r["completed_cycles"][0]["holding_sessions"] > 2
    assert r["month_reviews"][-1]["selected"] == []


def test_failed_exit_retries_daily_even_after_recovery():
    days, frames, n = exiting_fixture()
    frames[CODE].loc[n + 1, "vendor_trade_status"] = "0"
    r = run(days, frames, end=days[n + 4])
    attempts = [a for a in r["attempts"] if a["side"] == "sell"]
    assert [a["date"] for a in attempts] == days[n + 1:n + 4]
    assert attempts[0]["reason"] == "halt_or_ambiguous_activity"
    assert attempts[1]["reason"] == "T1_listing_or_prior_volume_limit"
    assert attempts[2]["filled"] > 0
    assert {a["signal_date"] for a in attempts} == {days[n]}
    assert reconcile_monthly(r, [], frames, {})["journal_exact"]


def test_partial_exit_does_not_cancel_or_turn_into_repurchase():
    days, frames, n = exiting_fixture()
    frames[CODE].loc[n, "volume"] = 10000
    r = run(days, frames, end=days[n + 4])
    a = [a for a in r["attempts"] if a["side"] == "sell"]
    assert a[0]["filled"] == 100 and a[0]["remaining"] > 0
    assert a[1]["filled"] > 0 and a[1]["remaining"] == 0
    assert len(fills(r, "buy")) == 1 and r["counts"]["round_trips"] == 1


def test_pending_exit_survives_next_month_reselection_without_cancel_or_same_day_rebuy():
    days, frames, n = exiting_fixture()
    next_review = days.index(reviews(days)[2])
    frames[CODE].loc[n:next_review, "volume"] = 0
    r = run(days, frames, end=days[next_review + 3])
    review = r["month_reviews"][2]
    assert review["selected"][0][0] == CODE and CODE in review["pending_exits"]
    assert fills(r, "sell")[0]["date"] == days[next_review + 2]
    assert len(fills(r, "buy")) == 1
    assert {a["signal_date"] for a in r["attempts"] if a["side"] == "sell"} == {days[n]}


def test_future_rows_and_current_close_volume_do_not_change_open_fill_or_prefix():
    days, frames = fixture()
    n = days.index(reviews(days)[0]) + 1
    a = run(days, frames, end=days[n])
    changed = copy.deepcopy(frames)
    changed[CODE].loc[n, ["close", "volume"]] = [100., 1]
    changed[CODE].loc[n + 3:, ["close", "open", "preclose"]] = 999.
    b = run(days, changed, end=days[n])
    assert a["journal"] == b["journal"]
    original = frames[CODE].copy(deep=True)
    full = run(days, frames)
    assert a["journal"] == [j for j in full["journal"] if j["date"] <= days[n]]
    assert a["daily_accounts"] == full["daily_accounts"][:len(a["daily_accounts"])]
    pd.testing.assert_frame_equal(original, frames[CODE])


def test_final_month_end_signal_has_no_fill_after_end():
    days, frames = fixture()
    r = run(days, frames, end=reviews(days)[0])
    assert r["decisions"][-1]["entries"] and not fills(r)
    assert not any(d["date"] < "2021-01-04" for d in r["decisions"])


@pytest.mark.parametrize("cost", [1, 2])
def test_dividend_bonus_and_stress_use_original_ledger_and_fees(cost):
    days, frames = fixture()
    n = days.index(reviews(days)[0]) + 4
    event = action(days, n, cash=.2, bonus=.1)
    apply_action(frames, days, event)
    r = run(days, frames, [event], cost_multiplier=cost)
    assert r["performance"] is not None
    assert any(j["kind"] == "dividend_paid" and j["date"] == event["cash_pay_date"] for j in r["journal"])
    assert any(j["kind"] == "ex_entitlement" and j["whole_shares"] > 0 for j in r["journal"])
    assert reconcile_monthly(r, [event], frames, {})["closed_pnls_exact"]
    assert all(D(j["fee"]) == cost * historical_fee(j["date"], D(j["notional"]), j["side"]) for j in fills(r))


@pytest.mark.parametrize("kind", ["missing", "delisted", "fraction", "reference"])
def test_unknown_equity_fails_closed_no_new_risk(kind):
    days, frames = fixture()
    n = days.index(reviews(days)[0]) + 4
    events, endings = [], {}
    if kind == "missing":
        frames[CODE] = frames[CODE].drop(index=n)
    elif kind == "delisted":
        endings[CODE] = days[n]
    elif kind == "reference":
        frames[CODE].loc[n, "preclose"] = 7
    else:
        events = [action(days, n, bonus=.003)]
        apply_action(frames, days, events[0])
    r = run(days, frames, events, endings)
    assert r["performance"] is None and r["first_unknown_valuation_date"] == days[n]
    assert not [a for a in r["attempts"] if a["side"] == "buy" and a["filled"] and a["date"] > days[n]]
    assert reconcile_monthly(r, events, frames, endings)["journal_exact"]


def test_reconciliation_detects_mutation_and_no_2025_evaluation():
    days, frames = fixture()
    with pytest.raises(ValueError, match="budget"):
        run(days, frames, end="2025-12-31")
    r = run(days, frames)
    r["daily_accounts"][-1]["cash"] += 1
    with pytest.raises(ValueError, match="replay"):
        reconcile_monthly(r, [], frames, {})


def test_execution_block_is_identical_to_guarded_baseline_and_shared_limits_match():
    root = Path(__file__).resolve().parents[1]
    trees = [ast.parse((root / "src/qtrade/backtest" / p).read_text())
             for p in ("momentum_accounting.py", "monthly_momentum.py")]
    blocks = []
    for tree in trees:
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("run_"))
        loop = next(n for n in fn.body if isinstance(n, ast.For) and ast.unparse(n.target) == "day")
        block = next(n for n in loop.body if isinstance(n, ast.If) and ast.unparse(n.test) == "day >= start")
        blocks.append(ast.dump(block, include_attributes=False))
    assert blocks[0] == blocks[1]
    from qtrade.strategies.research_momentum import RULES as prior
    for k in ("max_positions", "entry_weight", "new_risk_exposure_cap", "initial_cash", "prior_volume_fraction",
              "pyramiding", "entry_expiry", "exit_retry"):
        assert RULES[k] == prior[k]
