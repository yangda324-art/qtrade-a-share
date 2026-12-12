from __future__ import annotations

import ast
import copy
from decimal import Decimal as D
from pathlib import Path

import pytest

from qtrade.backtest.monthly_daily_exit import RULES, reconcile_daily_exit, run_monthly_daily_exit
from qtrade.backtest.monthly_momentum import run_monthly_momentum
from qtrade.strategies.research_monthly_momentum import RULES as BASE_RULES
from qtrade.strategies.research_monthly_momentum import month_end_sessions
from tests.test_monthly_momentum import CODE, action, apply_action, fills, fixture, reviews


def run(days, frames, events=None, endings=None, **kw):
    return run_monthly_daily_exit(frames, events or [], endings or {}, days,
                                 start=kw.pop("start", "2021-01-04"), end=kw.pop("end", days[-1]), **kw)


def crossing(offset=5):
    codes = tuple(f"sh.{600000+i}" for i in range(6))
    days, frames = fixture(codes=codes)
    n = days.index(reviews(days)[0]) + offset
    first = n - 21
    frames[CODE].loc[first:, ["close", "open", "preclose"]] *= .98
    frames[CODE].loc[first, "preclose"] = frames[CODE].loc[first - 1, "close"]
    return days, frames, n


def test_actual_non_month_end_rank_drop_exits_next_open_and_no_midmonth_replacement():
    days, frames, n = crossing()
    r = run(days, frames, end=days[n + 4])
    original = run_monthly_momentum(frames, [], {}, days, start="2021-01-04", end=days[n + 4])
    assert days[n] not in month_end_sessions(days)
    sells = fills(r, "sell")
    assert len(sells) == 1 and sells[0]["code"] == CODE and sells[0]["date"] == days[n + 1]
    assert not fills(original, "sell")
    assert fills(r, "buy") == fills(original, "buy")
    assert all(d["date"] in month_end_sessions(days) for d in r["decisions"] if d["entries"])
    assert not any(j["code"] == "sh.600005" for j in fills(r, "buy"))
    assert reconcile_daily_exit(r, [], frames, {})["journal_exact"]


def test_unchanged_ranks_preserve_entire_execution_and_month_end_scores():
    days, frames = fixture()
    a = run(days, frames)
    b = run_monthly_momentum(frames, [], {}, days, start="2021-01-04", end=days[-1])
    for field in ("journal", "daily_accounts", "month_reviews", "performance", "attempts"):
        assert a[field] == b[field]
    assert len(a["daily_reviews"]) == len(a["daily_accounts"])
    assert len(fills(a, "buy")) == 1


def test_buy_day_rank_change_waits_until_next_day_with_t1_unchanged():
    days, frames, n = crossing(offset=1)
    r = run(days, frames, end=days[n + 3])
    assert [(j["side"], j["date"]) for j in fills(r) if j["code"] == CODE] == [("buy", days[n]), ("sell", days[n + 1])]
    assert r["daily_accounts"][0]["date"] == "2021-01-04"
    snapshot = next(p for p in r["daily_accounts"] if p["date"] == days[n])
    assert snapshot["positions"][0]["sellable"] == 0
    assert r["completed_cycles"][0]["holding_sessions"] == 2


def test_failed_daily_exit_retries_and_recovery_does_not_cancel():
    days, frames = fixture()
    n = days.index(reviews(days)[0]) + 5
    frames[CODE].loc[n, "vendor_is_st"] = "1"
    frames[CODE].loc[n + 1, "vendor_trade_status"] = "0"
    r = run(days, frames, end=days[n + 4])
    attempts = [a for a in r["attempts"] if a["side"] == "sell"]
    assert [a["date"] for a in attempts] == days[n + 1:n + 4]
    assert attempts[0]["reason"] == "halt_or_ambiguous_activity"
    assert attempts[1]["reason"] == "T1_listing_or_prior_volume_limit"
    assert attempts[2]["filled"] > 0 and {a["signal_date"] for a in attempts} == {days[n]}
    assert len(fills(r, "buy")) == 1


def test_partial_daily_exit_survives_reselection_and_sells_remaining():
    days, frames = fixture()
    n = days.index(reviews(days)[0]) + 5
    frames[CODE].loc[n, "vendor_is_st"] = "1"
    frames[CODE].loc[n, "volume"] = 10000
    r = run(days, frames, end=days[n + 4])
    a = [a for a in r["attempts"] if a["side"] == "sell"]
    assert a[0]["filled"] == 100 and a[0]["remaining"] > 0
    assert a[1]["filled"] > 0 and a[1]["remaining"] == 0
    assert len(fills(r, "buy")) == 1 and r["counts"]["round_trips"] == 1
    assert reconcile_daily_exit(r, [], frames, {})["closed_pnls_exact"]


def test_pending_daily_exit_not_rebought_on_month_end_reselection():
    days, frames = fixture()
    n = days.index(reviews(days)[0]) + 5
    next_month = days.index(reviews(days)[1])
    frames[CODE].loc[n, "vendor_is_st"] = "1"
    frames[CODE].loc[n:next_month, "volume"] = 0
    r = run(days, frames, end=days[next_month + 3])
    review = next(x for x in r["month_reviews"] if x["date"] == days[next_month])
    assert review["selected"][0][0] == CODE and CODE in review["pending_exits"]
    assert fills(r, "sell")[0]["date"] == days[next_month + 2]
    assert len(fills(r, "buy")) == 1


def test_current_close_and_future_rows_do_not_affect_open_execution():
    days, frames, n = crossing()
    a = run(days, frames, end=days[n + 1])
    changed = copy.deepcopy(frames)
    changed[CODE].loc[n + 1, ["close", "volume"]] = [100, 1]
    changed[CODE].loc[n + 2:, ["close", "open", "preclose"]] = 999.
    b = run(days, changed, end=days[n + 1])
    assert a["journal"] == b["journal"]
    full = run(days, frames)
    assert a["daily_accounts"] == full["daily_accounts"][:len(a["daily_accounts"])]
    assert a["journal"] == [j for j in full["journal"] if j["date"] <= days[n + 1]]


@pytest.mark.parametrize("cost", [1, 2])
def test_corporate_accounting_and_stress_are_unchanged(cost):
    days, frames = fixture()
    n = days.index(reviews(days)[0]) + 4
    event = action(days, n, cash=.2, bonus=.1)
    apply_action(frames, days, event)
    r = run(days, frames, [event], cost_multiplier=cost)
    old = run_monthly_momentum(frames, [event], {}, days, start="2021-01-04", end=days[-1], cost_multiplier=cost)
    assert r["journal"] == old["journal"] and r["performance"] == old["performance"]
    assert any(j["kind"] == "ex_entitlement" and j["whole_shares"] > 0 for j in r["journal"])
    assert reconcile_daily_exit(r, [event], frames, {})["closed_pnls_exact"]


@pytest.mark.parametrize("kind", ["missing", "delisted", "fraction", "reference"])
def test_unknown_valuation_still_blocks_new_risk(kind):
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
    assert reconcile_daily_exit(r, events, frames, endings)["journal_exact"]


def test_failed_buy_is_not_retried_or_substituted_and_final_exit_stays_pending():
    days, frames, n = crossing()
    first = days.index(reviews(days)[0]) + 1
    frames["sh.600001"].loc[first, "open"] = float((D(str(frames["sh.600001"].loc[first, "preclose"])) * D("1.1")).quantize(D(".01")))
    r = run(days, frames, end=days[n])
    assert CODE in r["pending_exits"] and not fills(r, "sell")
    assert not any(a["side"] == "buy" and a["date"] > days[first] for a in r["attempts"])
    assert len(fills(r, "buy")) == 4
    with pytest.raises(ValueError):
        run(days, frames, end="2025-01-02")


def test_execution_and_entry_blocks_match_frozen_original_ast():
    root = Path(__file__).resolve().parents[1] / "src/qtrade/backtest"
    functions = []
    for name in ("monthly_momentum.py", "monthly_daily_exit.py"):
        tree = ast.parse((root / name).read_text())
        functions.append(next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("run_")))
    loops = [next(n for n in f.body if isinstance(n, ast.For) and ast.unparse(n.target) == "day") for f in functions]
    execution = [next(n for n in loop.body if isinstance(n, ast.If) and ast.unparse(n.test) == "day >= start") for loop in loops]
    assert ast.dump(execution[0]) == ast.dump(execution[1])
    entries = [next(n for n in ast.walk(f) if isinstance(n, ast.If) and ast.unparse(n.test) == "day in month_ends and nav > 0") for f in functions]
    assert ast.dump(entries[0]) == ast.dump(entries[1])
    assert RULES == BASE_RULES | {"exit": "not_in_daily_top_five", "exit_review_frequency": "each_session_close"}
