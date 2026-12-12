from __future__ import annotations

import ast
import copy
from collections import deque
from pathlib import Path

import pytest

from qtrade.backtest.monthly_daily_exit import RULES as PRIOR_RULES
from qtrade.backtest.monthly_daily_exit import run_monthly_daily_exit
from qtrade.backtest.monthly_recent_entry import (
    RULES,
    reconcile_recent_entry,
    run_monthly_recent_entry,
)
from qtrade.strategies.research_monthly_momentum import MonthlyMomentumHistory
from qtrade.strategies.research_monthly_recent import check_recent_entry
from tests.test_fixed_momentum import row
from tests.test_monthly_daily_exit import crossing
from tests.test_monthly_momentum import CODE, action, apply_action, fills, fixture, reviews


def run(days, frames, events=None, endings=None, **kw):
    return run_monthly_recent_entry(frames, events or [], endings or {}, days,
                                    start=kw.pop("start", "2021-01-04"), end=kw.pop("end", days[-1]), **kw)


@pytest.mark.parametrize("last,allowed", [(1.1, True), (1., False), (.9, False), (1.0000001, True)])
def test_strict_positive_and_exact_21_interval_endpoints(last, allowed):
    history = MonthlyMomentumHistory(CODE)
    history.values = deque([999., 1.] + [2.] * 20 + [last], maxlen=253)
    checked = check_recent_entry(history)
    assert checked["allowed"] is allowed and checked["return_21"] == pytest.approx(last - 1)


@pytest.mark.parametrize("values", [[1.] * 21, [1.] * 21 + [float("nan")], [0.] + [1.] * 21,
                                  [1.] * 21 + [float("inf")], [-1.] + [1.] * 21])
def test_unavailable_and_invalid_fail_closed(values):
    history = MonthlyMomentumHistory(CODE)
    history.values = deque(values, maxlen=253)
    checked = check_recent_entry(history)
    assert not checked["allowed"] and checked["return_21"] is None and checked["reason"]


def test_qualifying_entries_preserve_entire_original_ledger():
    days, frames = fixture()
    a = run(days, frames)
    b = run_monthly_daily_exit(frames, [], {}, days, start="2021-01-04", end=days[-1])
    for key in ("journal", "daily_accounts", "attempts", "performance", "daily_reviews", "decisions"):
        assert a[key] == b[key]
    assert a["counts"]["entry_filter_checks"] == 1 and a["counts"]["entry_filter_allowed"] == 1
    assert not a["counts"]["entry_filter_skips"]


def weak_top_five():
    codes = tuple(f"sh.{600000+i}" for i in range(6))
    days, frames = fixture(codes=codes)
    n = days.index(reviews(days)[0])
    first = n - 20
    frames[CODE].loc[first:, ["close", "open", "preclose"]] *= .95
    frames[CODE].loc[first, "preclose"] = frames[CODE].loc[first - 1, "close"]
    return days, frames, n


def test_filter_after_original_top_five_no_sixth_no_reallocation():
    days, frames, n = weak_top_five()
    a = run(days, frames, end=days[n + 2])
    b = run_monthly_daily_exit(frames, [], {}, days, start="2021-01-04", end=days[n + 2])
    assert a["month_reviews"][0]["selected"] == b["month_reviews"][0]["selected"]
    assert [j["code"] for j in fills(a, "buy")] == [f"sh.{600000+i}" for i in range(1, 5)]
    assert not any(c["code"] == "sh.600005" for c in a["entry_checks"])
    rejected = next(c for c in a["entry_checks"] if c["code"] == CODE)
    assert rejected["return_21"] < 0 and rejected["reason"] == "recent_return_not_positive"
    assert a["counts"]["entry_filter_checks"] == 5 and a["counts"]["entry_filter_allowed"] == 4
    assert all(float(j["notional"]) + float(j["fee"]) <= 15000 for j in fills(a, "buy"))
    assert not any(d["entries"] for d in a["decisions"] if d["date"] > days[n])
    assert reconcile_recent_entry(a, [], frames, {})["journal_exact"]


def test_negative_recent_return_does_not_add_exit_or_cancel_holding():
    days, frames = fixture()
    n = days.index(reviews(days)[0]) + 2
    frames[CODE].loc[n:, ["close", "open", "preclose"]] *= .95
    frames[CODE].loc[n, "preclose"] = frames[CODE].loc[n - 1, "close"]
    a = run(days, frames, end=days[n + 5])
    assert len(fills(a)) == 1 and not a["pending_exits"]
    assert len(a["entry_checks"]) == 1


def test_no_future_close_in_entry_check_or_fill_and_t1_kept():
    days, frames, n = crossing(offset=1)
    a = run(days, frames, end=days[n + 2])
    b = copy.deepcopy(frames)
    b[CODE].loc[n, "close"] = 1.
    b[CODE].loc[n + 1:, ["close", "open", "preclose"]] = 999.
    changed = run(days, b, end=days[n])
    assert changed["entry_checks"] == a["entry_checks"]
    assert fills(changed, "buy") == fills(a, "buy")
    assert [(j["side"], j["date"]) for j in fills(a) if j["code"] == CODE] == [("buy", days[n]), ("sell", days[n + 1])]
    snapshot = next(x for x in a["daily_accounts"] if x["date"] == days[n])
    assert next(p for p in snapshot["positions"] if p["code"] == CODE)["sellable"] == 0


def test_missing_data_cannot_bypass_long_warmup():
    days, frames = fixture()
    n = days.index(reviews(days)[0])
    frames[CODE] = frames[CODE].drop(index=n - 30)
    a = run(days, frames, end=days[n + 2])
    assert not fills(a) and not a["entry_checks"]
    assert a["month_reviews"][0]["selected"] == []


def test_effective_cash_and_bonus_do_not_fabricate_recent_losses():
    days, _ = fixture()
    h = MonthlyMomentumHistory(CODE)
    for i, day in enumerate(days[:280]):
        event = action(days, 255, cash=1., bonus=1.) if i == 255 else None
        value = 10 if i < 255 else 4.5
        h.update(day, row(day, value, value), event)
    assert check_recent_entry(h) == {"allowed": False, "return_21": 0., "reason": "recent_return_not_positive"}


@pytest.mark.parametrize("cost", [1, 2])
def test_dividend_bonus_and_cost_ledger_unchanged(cost):
    days, frames = fixture()
    n = days.index(reviews(days)[0]) + 4
    event = action(days, n, cash=.2, bonus=.1)
    apply_action(frames, days, event)
    a = run(days, frames, [event], cost_multiplier=cost)
    b = run_monthly_daily_exit(frames, [event], {}, days, start="2021-01-04", end=days[-1], cost_multiplier=cost)
    assert a["journal"] == b["journal"] and a["performance"] == b["performance"]
    assert reconcile_recent_entry(a, [event], frames, {})["closed_pnls_exact"]


@pytest.mark.parametrize("partial", [False, True])
def test_pending_exit_retries_and_reselection_does_not_cancel(partial):
    days, frames = fixture()
    n = days.index(reviews(days)[0]) + 5
    frames[CODE].loc[n, "vendor_is_st"] = "1"
    if partial:
        frames[CODE].loc[n, "volume"] = 10000
    else:
        frames[CODE].loc[n + 1, "vendor_trade_status"] = "0"
    a = run(days, frames, end=days[n + 4])
    b = run_monthly_daily_exit(frames, [], {}, days, start="2021-01-04", end=days[n + 4])
    assert a["attempts"] == b["attempts"] and a["journal"] == b["journal"]
    assert len([x for x in a["attempts"] if x["side"] == "sell"]) >= 2


def test_unknown_valuation_blocks_new_risk_and_2025_rejected():
    days, frames = fixture()
    n = days.index(reviews(days)[0]) + 4
    frames[CODE] = frames[CODE].drop(index=n)
    a = run(days, frames)
    assert a["first_unknown_valuation_date"] == days[n] and a["performance"] is None
    assert not [x for x in fills(a, "buy") if x["date"] > days[n]]
    with pytest.raises(ValueError):
        run(days, frames, end="2025-01-02")


def test_frozen_execution_exit_review_and_prefilter_ast_unchanged():
    root = Path(__file__).resolve().parents[1] / "src/qtrade/backtest"
    functions = []
    for name in ("monthly_daily_exit.py", "monthly_recent_entry.py"):
        tree = ast.parse((root / name).read_text())
        functions.append(next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("run_")))
    loops = [next(n for n in f.body if isinstance(n, ast.For) and ast.unparse(n.target) == "day") for f in functions]
    execution = [next(n for n in loop.body if isinstance(n, ast.If) and ast.unparse(n.test) == "day >= start") for loop in loops]
    assert ast.dump(execution[0]) == ast.dump(execution[1])
    closes = [[n for n in loop.body if isinstance(n, ast.If) and ast.unparse(n.test) == "day >= start"][1] for loop in loops]
    # From coordinate checks through account.close_day(): selection and exits are bytecode-structurally identical.
    parts = [c.body[:next(i for i, n in enumerate(c.body) if isinstance(n, ast.Expr)
                         and ast.unparse(n.value) == "account.close_day()") + 1] for c in closes]
    assert [ast.dump(n) for n in parts[0]] == [ast.dump(n) for n in parts[1]]
    entries = [next(n for n in ast.walk(f) if isinstance(n, ast.If) and ast.unparse(n.test) == "day in month_ends and nav > 0") for f in functions]
    assert ast.dump(entries[0].body[0]) == ast.dump(entries[1].body[0])
    assert RULES == PRIOR_RULES | {"new_entry_recent_sessions": 21, "new_entry_recent_return_strictly_above": 0.}
