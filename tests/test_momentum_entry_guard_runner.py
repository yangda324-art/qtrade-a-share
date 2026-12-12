from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

from tests.test_momentum_entry_guard import falling_after_entry, fixture, run

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("entry_guard_runner_tests", ROOT / "scripts/run_momentum_entry_guard.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def good():
    return {"performance": {"total_return": .02, "max_drawdown": -.1},
            "first_unknown_valuation_date": None, "counts": {"round_trips": 25}}


@pytest.mark.parametrize("failure,expected,status", [
    ("development", 1, "stopped_development_unknown"),
    ("exploration", 2, "not_adopted_exploration_failed"),
    ("exploration_stress", 3, "not_adopted_stress_failed"),
    (None, 3, "exploratory_candidate_only"),
])
def test_three_run_ceiling_and_stop_at_first_failure_no_holdout_or_reproduction(failure, expected, status):
    calls = []

    def case(name, stage, multiplier):
        assert stage in {"development", "exploration"}
        calls.append((name, stage, multiplier))
        result = good()
        if name == failure:
            if name == "development":
                result["performance"] = None
                result["first_unknown_valuation_date"] = "2020-01-03"
            else:
                result["performance"]["total_return"] = -.01
        return result

    out = runner.evaluate_stages(case)
    assert len(calls) == expected and out["status"] == status
    if len(calls) == 3:
        assert calls[-1] == ("exploration_stress", "exploration", 2)


@pytest.mark.parametrize("change", ["negative", "drawdown", "few_trades"])
def test_financial_gates_not_weakened_for_less_negative_result_or_too_few_trades(change):
    calls = []

    def case(name, stage, multiplier):
        calls.append(name)
        result = good()
        if name == "exploration":
            if change == "negative":
                result["performance"]["total_return"] = -.001
            elif change == "drawdown":
                result["performance"]["max_drawdown"] = -.151
            else:
                result["counts"]["round_trips"] = 19
        return result

    assert runner.evaluate_stages(case)["status"] == "not_adopted_exploration_failed"
    assert calls == ["development", "exploration"]


def test_budget_keeps_parent_memory_and_case_limits_but_reduces_runs_and_total_time(monkeypatch):
    monkeypatch.setattr(runner.base, "rss_mib", lambda: 100.)
    b = runner.Budget()
    for _ in range(3):
        b.begin()
    with pytest.raises(RuntimeError, match="Three"):
        b.begin()
    b = runner.Budget()
    b.started -= 601
    with pytest.raises(RuntimeError, match="600"):
        b.check()
    b = runner.Budget()
    b.deadline = -1
    with pytest.raises(RuntimeError, match="time"):
        b.check()
    b.deadline = None
    monkeypatch.setattr(runner.base, "rss_mib", lambda: 1025.)
    with pytest.raises(RuntimeError, match="RSS"):
        b.check()


def test_prepare_is_metadata_only_and_does_not_compute_signals_or_load_2025(monkeypatch):
    import pyarrow.parquet as pq

    from qtrade.backtest import momentum_accounting

    def forbidden(*a, **kw):
        raise AssertionError("No price decoding or strategy evaluation in preparation")

    monkeypatch.setattr(pq, "read_table", forbidden)
    monkeypatch.setattr(momentum_accounting, "run_momentum", forbidden)
    monkeypatch.setattr(runner.base, "holdout_metadata", forbidden)
    protocol = runner.prepare_protocol()
    assert protocol["budget"]["max_new_backtests"] == 3
    assert protocol["budget"]["max_cumulative_backtests"] == 5
    assert not protocol["read_2025_prices"] and not protocol["parameter_search"]


def test_audit_classifies_signal_day_conflict_not_buy_day_new_break():
    days, rows = fixture([10.] + [12.] * 50 + [11.5] * 15)
    baseline, new = run(days, rows, old=True, start=days[60]), run(days, rows, start=days[60])
    result = runner.compare(new, baseline)
    assert result["entry_guard"]["baseline_buys_already_below_MA_on_signal_day"] > 0
    assert result["entry_guard"]["baseline_next_session_exits_without_conflicting_signal"] == 0
    days, rows = falling_after_entry()
    baseline, new = run(days, rows, old=True, end=days[62]), run(days, rows, end=days[62])
    result = runner.compare(new, baseline)
    assert result["entry_guard"]["baseline_buys_already_below_MA_on_signal_day"] == 0
    assert result["entry_guard"]["baseline_next_session_exits_without_conflicting_signal"] == 1
    assert result["corrected"]["next_session_exits"] == 1


def test_audit_rejects_missing_or_changed_baseline_score_and_inconsistent_actual_buy():
    days, rows = falling_after_entry()
    baseline, new = run(days, rows, old=True, end=days[62]), run(days, rows, end=days[62])
    bad = copy.deepcopy(new)
    bad["entry_guard_audit"] = []
    with pytest.raises(ValueError, match="coordinates"):
        runner.compare(bad, baseline)
    bad = copy.deepcopy(new)
    bad["entry_guard_audit"][0]["score"] += .1
    with pytest.raises(ValueError, match="score"):
        runner.compare(bad, baseline)
    bad = copy.deepcopy(new)
    bad["entry_guard_audit"][0]["blocked"] = True
    with pytest.raises(ValueError, match="prior-close"):
        runner.compare(bad, baseline)
