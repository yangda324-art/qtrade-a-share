from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("tested_daily_exit_runner", ROOT / "scripts/run_monthly_daily_exit.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def result(ret=.1, dd=-.2, trades=25, unknown=None):
    return {"performance": {"total_return": ret, "max_drawdown": dd},
            "first_unknown_valuation_date": unknown, "counts": {"round_trips": trades}}


def test_new_25pct_gate_does_not_mutate_old_15pct_gate():
    from qtrade.backtest.momentum_accounting import GATES, acceptance
    assert GATES["max_drawdown_absolute"] == .15
    assert runner.acceptance(result(dd=-.2392))["passed"]
    assert not acceptance(result(dd=-.2392))["passed"]
    assert runner.acceptance(result(dd=-.25))["passed"]
    assert not runner.acceptance(result(dd=-.2501))["passed"]


@pytest.mark.parametrize("bad", [result(ret=-.01), result(ret=0), result(dd=-.26), result(trades=19),
                                 result(unknown="2021-02-01"), result(ret=float("nan"))])
def test_first_failed_gate_stops_without_next_period_or_stress(bad):
    calls = []
    outcome = runner.evaluate_stages(lambda *args: calls.append(args) or bad)
    assert len(calls) == 1 and outcome["status"] == "not_adopted_development_failed"


def test_second_failure_does_not_run_stress():
    calls = []
    def case(*args):
        calls.append(args)
        return result() if len(calls) == 1 else result(ret=-.1)
    outcome = runner.evaluate_stages(case)
    assert len(calls) == 2 and outcome["status"] == "not_adopted_exploration_failed"


def test_exact_three_stages_and_stress_has_only_approved_gates():
    calls = []
    def case(*args):
        calls.append(args)
        return result(dd=-.4, trades=3) if args[2] == 2 else result()
    outcome = runner.evaluate_stages(case)
    assert calls == [("development", "development", 1), ("exploration", "exploration", 1),
                     ("exploration_stress", "exploration", 2)]
    assert outcome["status"] == "historical_candidate_only_not_live_or_holdout_approved"
    assert set(outcome["gates"]["exploration_stress"]["checks"]) == {"known_valuation", "positive_net_return"}
    assert not runner.acceptance(result(ret=-.1), stress=True)["passed"]


@pytest.mark.parametrize("fail_at", [1, 2, 3])
def test_exception_consumes_attempt_and_never_retries(fail_at):
    calls = []
    def case(*args):
        calls.append(args)
        if len(calls) == fail_at:
            raise RuntimeError("fixture failure")
        return result()
    outcome = runner.evaluate_stages(case)
    assert len(calls) == fail_at and outcome["status"] == "stopped_execution_error"


def test_budget_is_three_new_not_reset_six_and_resource_bound(monkeypatch):
    monkeypatch.setattr(runner.monthly.base, "rss_mib", lambda: 100.)
    b = runner.Budget()
    for _ in range(3):
        b.begin()
    with pytest.raises(RuntimeError, match="Three"):
        b.begin()
    b.deadline = None
    b.started -= 601
    with pytest.raises(RuntimeError, match="600"):
        b.check()


def test_prepare_metadata_keeps_old_budget_and_no_price_decode(monkeypatch, tmp_path):
    import pyarrow.parquet as pq

    import qtrade.backtest.monthly_daily_exit as engine
    def forbidden(*args, **kw):
        raise AssertionError("Preparation cannot decode prices or run a strategy")
    monkeypatch.setattr(runner, "STUDY", tmp_path)
    monkeypatch.setattr(pq, "read_table", forbidden)
    monkeypatch.setattr(engine, "run_monthly_daily_exit", forbidden)
    p = runner.prepare_protocol()
    assert p["new_backtests_max"] == 3 and p["prior_monthly_backtests"] == 3
    assert p["gates"]["max_drawdown_absolute"] == .25
    assert not p["read_2025_prices"] and not p["production_changed"]
    assert p["periods"]["exploration"][-1] == "2024-12-31" and len(p["selected"]) == 100


def test_source_change_after_freeze_requires_new_verification(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "STUDY", tmp_path)
    (tmp_path / "verification").mkdir()
    (tmp_path / "verification/checks.json").write_text(json.dumps({"tested_code_sha256": {"old_source": "old"}}))
    with pytest.raises(ValueError, match="changed after verification"):
        runner.prepare_protocol()


@pytest.mark.parametrize("serialize_candidate", [False, True])
def test_archive_json_roundtrip_preserves_semantic_selection(serialize_candidate, tmp_path):
    from qtrade.backtest.monthly_momentum import run_monthly_momentum
    from tests.test_monthly_daily_exit import crossing, run
    days, frames, n = crossing()
    a = run(days, frames, end=days[n + 4])
    b = run_monthly_momentum(frames, [], {}, days, start="2021-01-04", end=days[n + 4])
    in_memory = runner.compare(a, b)
    writer = runner.monthly.module("daily_exit_roundtrip_writer", "scripts/run_smc_backtest.py")
    writer.write_new(tmp_path / "baseline.json", b)
    writer.write_new(tmp_path / "candidate.json", a)
    archived = json.loads((tmp_path / "baseline.json").read_text())
    candidate = json.loads((tmp_path / "candidate.json").read_text()) if serialize_candidate else a
    assert runner.compare(candidate, archived) == in_memory
    archived["month_reviews"][0]["selected"].reverse()
    with pytest.raises(ValueError, match="signal/selection changed"):
        runner.compare(candidate, archived)


def test_same_period_comparison_checks_signal_identity_and_contributions():
    from qtrade.backtest.monthly_momentum import run_monthly_momentum
    from tests.test_monthly_daily_exit import crossing, run
    days, frames, n = crossing()
    a = run(days, frames, end=days[n + 4])
    b = run_monthly_momentum(frames, [], {}, days, start="2021-01-04", end=days[n + 4])
    compared = runner.compare(a, b)
    assert compared["month_end_signals_identical"] and not compared["baseline_rerun"]
    assert sum(x["daily_exit"]["net"] for x in compared["contributions"].values()) == pytest.approx(
        a["performance"]["final_equity"] - 100000)
    a["month_reviews"][0]["scores"]["sh.600000"] = 999
    with pytest.raises(ValueError, match="signal"):
        runner.compare(a, b)


def test_protection_uses_metadata_not_sealed_file_contents(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setattr(runner, "ROOT", root)
    for name in ("AGENTS.md", "README.md", "pyproject.toml"):
        (root / name).write_text("fixture")
    (root / "data").mkdir()
    (root / "data/2025.parquet").write_text("must not decode or hash")
    def forbidden(*args, **kw):
        raise AssertionError("Cannot open sealed data")
    monkeypatch.setattr(Path, "read_bytes", forbidden)
    monkeypatch.setattr(Path, "read_text", forbidden)
    before = runner.protected_snapshot()
    assert "data/2025.parquet" in before and runner.protection_changes(before) == []


def test_isolation_happens_before_prepare_and_no_overwrite(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "STUDY", tmp_path)
    (tmp_path / "verification").mkdir()
    checks = {"pytest_exit_code": 0, "ruff_exit_code": 0, "compile_exit_code": 0,
              "tests": {"passed": 1, "failed": 0, "skipped": 0}, "protection": {"changed": []}}
    (tmp_path / "verification/checks.json").write_text(json.dumps(checks))
    def prepared():
        assert "qtrade-daily-exit-" in os.environ["QTRADE_PATHS__LOG_DIR"]
        assert "qtrade-daily-exit-" in os.environ["QTRADE_PATHS__DB_PATH"]
        return {"fixture": True}
    monkeypatch.setattr(runner, "prepare_protocol", prepared)
    guard = SimpleNamespace(no_network=lambda *args: None)
    writer = SimpleNamespace(write_new=lambda p, v: p.write_text(json.dumps(v)))
    monkeypatch.setattr(runner.monthly, "module", lambda name, path: guard if "guard" in name else writer)
    monkeypatch.setattr(runner.resource, "setrlimit", lambda *a: None)
    monkeypatch.setattr(runner.sys, "addaudithook", lambda *a: None)
    monkeypatch.setattr(runner.sys, "argv", ["run_monthly_daily_exit.py", "--prepare"])
    for key in ("QTRADE_CONFIG_DIR", "QTRADE_PATHS__DATA_DIR", "QTRADE_PATHS__CACHE_DIR", "QTRADE_PATHS__LOG_DIR",
                "QTRADE_PATHS__DB_PATH", "QT_QPA_PLATFORM"):
        monkeypatch.setenv(key, os.environ.get(key, ""))
    runner.main()
    assert json.loads((tmp_path / "protocol.json").read_text()) == {"fixture": True}
    with pytest.raises(SystemExit):
        runner.main()
