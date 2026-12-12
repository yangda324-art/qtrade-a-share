from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("fixed_momentum_runner", Path(__file__).resolve().parents[1] / "scripts/run_fixed_momentum.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def good():
    return {"performance": {"total_return": .05, "max_drawdown": -.1},
            "first_unknown_valuation_date": None, "counts": {"round_trips": 25}}


@pytest.mark.parametrize("failure,expected", [("development", 1), ("exploration", 2),
                                             ("exploration_stress", 3), ("holdout", 4), ("holdout_stress", 5)])
def test_every_failed_gate_stops_without_extra_evaluation_or_holdout_leak(failure, expected):
    calls, checks = [], []

    def run(name, stage, multiplier):
        calls.append((name, stage, multiplier))
        r = good()
        if name == failure:
            if failure == "development":
                r["performance"] = None
                r["first_unknown_valuation_date"] = "2020-01-03"
            else:
                r["performance"]["total_return"] = -.01
        return r

    def holdout():
        checks.append(True)
        return {"ready": True}

    outcome = runner.evaluate_stages(run, holdout)
    assert len(calls) == expected
    assert outcome["status"] != "research_candidate_not_live_approved"
    if expected <= 3:
        assert not checks and not outcome["holdout_evaluated"]


def test_negative_development_is_not_silently_used_to_choose_new_parameters():
    calls = []

    def run(name, stage, multiplier):
        calls.append(name)
        r = good()
        if name == "development":
            r["performance"]["total_return"] = -.02
        return r

    out = runner.evaluate_stages(run, lambda: {"ready": False, "blockers": ["wrong_pool"]})
    assert calls == ["development", "exploration", "exploration_stress"]
    assert out["status"] == "exploratory_candidate_holdout_blocked"


def test_all_pass_only_six_runs_and_exact_reproduction_required():
    calls = []

    def run(name, stage, multiplier):
        calls.append(name)
        return good()

    out = runner.evaluate_stages(run, lambda: {"ready": True})
    assert len(calls) == 6 and calls[-1] == "reproduction"
    assert out["status"] == "research_candidate_not_live_approved"

    def drift(name, stage, multiplier):
        r = good()
        if name == "reproduction":
            r["performance"]["total_return"] = .06
        return r

    with pytest.raises(ValueError, match="reproducible"):
        runner.evaluate_stages(drift, lambda: {"ready": True})


def test_budget_count_time_and_memory_fail_closed(monkeypatch):
    monkeypatch.setattr(runner, "rss_mib", lambda: 100)
    b = runner.Budget()
    for _ in range(6):
        b.begin()
    with pytest.raises(RuntimeError, match="Six"):
        b.begin()
    b = runner.Budget()
    b.deadline = -1
    with pytest.raises(RuntimeError, match="time"):
        b.check()
    b.deadline = None
    monkeypatch.setattr(runner, "rss_mib", lambda: 1025)
    with pytest.raises(RuntimeError, match="RSS"):
        b.check()


def test_metadata_does_not_decode_any_price_or_claim_2025_same_cohort():
    result = runner.holdout_metadata()
    assert not result["ready"] and result["price_rows_read"] == 0
    assert result["old_pool_symbols"] == 21 and result["old_adjustment"] == "qfq"
    assert result["reserved_period"]["start"] == "2025-07-01"


def test_yearly_metrics_do_not_reset_continuous_account_or_hide_unknown():
    r = good() | {"period": ["2023-01-03", "2024-12-31"], "completed_trade_pnls": [100, -40, 50],
                  "completed_cycles": [{"holding_sessions": 10}], "daily_accounts": [
                      {"date": "2023-12-29", "net_assets": 90000}, {"date": "2024-01-02", "net_assets": 91000},
                      {"date": "2024-12-31", "net_assets": 99000}]}
    result = runner.diagnostics(r, [])
    assert result["yearly_continuous_account"]["2023"]["return"] == pytest.approx(-.1)
    assert result["yearly_continuous_account"]["2024"]["return"] == pytest.approx(.1)
    bad = copy.deepcopy(r)
    bad["daily_accounts"][1]["net_assets"] = None
    assert runner.diagnostics(bad, [])["yearly_continuous_account"]["2024"]["return"] is None
