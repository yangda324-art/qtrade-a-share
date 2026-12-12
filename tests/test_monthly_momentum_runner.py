from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("tested_monthly_runner", ROOT / "scripts/run_monthly_momentum.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def result(ret=.10, dd=-.10, trades=25, unknown=None):
    return {"performance": {"total_return": ret, "max_drawdown": dd}, "counts": {"round_trips": trades},
            "first_unknown_valuation_date": unknown}


@pytest.mark.parametrize("bad", [result(ret=-.01), result(ret=0), result(dd=-.151), result(trades=19),
                                 result(unknown="2021-02-01"), result(ret=float("nan"))])
def test_development_must_pass_full_gate_not_only_accounting(bad):
    calls = []

    def case(*args):
        calls.append(args)
        return bad

    outcome = runner.evaluate_stages(case)
    assert calls == [("development", "development", 1)]
    assert outcome["status"] == "not_adopted_development_failed"


@pytest.mark.parametrize("stop", [1, 2, 3])
def test_failure_consumes_stage_and_never_retries_or_starts_next(stop):
    calls = []

    def case(*args):
        calls.append(args)
        if len(calls) == stop:
            raise RuntimeError("fixture budget/network/data error")
        return result()

    outcome = runner.evaluate_stages(case)
    assert outcome["status"] == "stopped_execution_error" and len(calls) == stop
    assert len(outcome["results"]) == stop - 1


def test_exploration_failure_skips_stress_and_all_pass_uses_exact_three():
    calls = []

    def fail_exploration(*args):
        calls.append(args)
        return result(ret=-.01) if args[0] == "exploration" else result()

    r = runner.evaluate_stages(fail_exploration)
    assert r["status"] == "not_adopted_exploration_failed" and len(calls) == 2
    calls.clear()

    def all_pass(*args):
        calls.append(args)
        return result(trades=1 if args[2] == 2 else 25)

    r = runner.evaluate_stages(all_pass)
    assert r["status"] == "historical_exploratory_candidate_only"
    assert calls == [("development", "development", 1), ("exploration", "exploration", 1),
                     ("exploration_stress", "exploration", 2)]


def test_stress_loss_is_failure_no_new_candidate_or_holdout():
    calls = []

    def case(*args):
        calls.append(args)
        return result(ret=-.01) if args[2] == 2 else result()

    r = runner.evaluate_stages(case)
    assert r["status"] == "not_adopted_exploration_stress_failed" and len(calls) == 3


def test_budget_caps_counts_rss_and_batch_time(monkeypatch):
    b = runner.Budget()
    monkeypatch.setattr(runner.base, "rss_mib", lambda: 100.)
    for _ in range(3):
        b.begin()
    with pytest.raises(RuntimeError, match="Three"):
        b.begin()
    b.deadline = None
    b.started -= 601
    with pytest.raises(RuntimeError, match="600"):
        b.check()
    monkeypatch.setattr(runner.base, "rss_mib", lambda: 1025.)
    with pytest.raises(RuntimeError, match="RSS"):
        b.check()


def test_protocol_metadata_only_no_holdout_no_prices_no_strategy(monkeypatch):
    import pyarrow.parquet as pq

    import qtrade.backtest.monthly_momentum as account

    def forbidden(*args, **kw):
        raise AssertionError("Forbidden decode/evaluation")

    monkeypatch.setattr(pq, "read_table", forbidden)
    monkeypatch.setattr(account, "run_monthly_momentum", forbidden)
    monkeypatch.setattr(runner.base, "holdout_metadata", forbidden)
    p = runner.prepare_protocol()
    assert len(p["selected"]) == 100 and p["candidate_count"] == 1
    assert p["rules"]["lookback"] == 252 and p["rules"]["skip_recent"] == 21
    assert p["periods"] == {"development": ["2021-01-04", "2022-12-30"],
                            "exploration": ["2023-01-03", "2024-12-31"]}
    assert p["budget"]["max_backtests"] == 3 and p["budget"]["batch_seconds"] == 600
    assert p["budget"]["peak_rss_mib"] == 1024 and p["budget"]["workers"] == 1
    assert not p["read_2025_prices"] and not p["independent_out_of_sample"]
    assert p["gates"] == json.loads((ROOT / "research/fixed_momentum_v1/protocol.json").read_bytes())["gates"]


def test_failed_development_does_not_read_comparison_archives(monkeypatch):
    def forbidden(*args, **kw):
        raise AssertionError("Not needed when no same-period new result")

    monkeypatch.setattr(Path, "read_bytes", forbidden)
    r = runner.comparisons({"results": {"development": result(ret=-.1)}})
    assert r["same_period_comparison"] is None


def test_chart_offline_and_unknown_equity_not_plotted_as_zero(tmp_path):
    stage = {"daily_accounts": [{"date": "2021-01-04", "net_assets": 100000.},
                                {"date": "2021-01-05", "net_assets": 110000.},
                                {"date": "2021-01-06", "net_assets": None},
                                {"date": "2021-01-07", "net_assets": 90000.}]}
    output = tmp_path / "chart.html"
    info = runner.chart({"development": stage}, output)
    assert info["points_by_stage"] == {"development": 4}
    text = output.read_text()
    assert "<script src=" not in text
    assert "null,null" in text and "monthly-momentum-equity" in text
    assert info["bytes"] < 32 * 1024**2
    with pytest.raises(FileExistsError):
        runner.chart({"development": stage}, output)


def test_verification_failures_or_skips_block_freeze():
    checks = {"pytest_exit_code": 0, "ruff_exit_code": 0, "compile_exit_code": 0,
              "tests": {"passed": 1, "failed": 0, "skipped": 0}, "protection": {"changed": []}}
    assert runner.checks_passed(checks)
    assert not runner.checks_passed(checks | {"ruff_exit_code": 1})
    assert not runner.checks_passed(checks | {"tests": {"passed": 1, "failed": 0, "skipped": 1}})
    assert not runner.checks_passed(checks | {"protection": {"changed": ["data.sqlite"]}})
