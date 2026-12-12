from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("tested_recent_runner", ROOT / "scripts/run_monthly_recent_entry.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def result(ret=.1):
    return {"performance": {"total_return": ret, "max_drawdown": -.2},
            "first_unknown_valuation_date": None, "counts": {"round_trips": 25}}


def test_prepare_preserves_inputs_and_gates_and_only_admits_one_change(monkeypatch, tmp_path):
    import pyarrow.parquet as pq

    import qtrade.backtest.monthly_recent_entry as engine
    def forbidden(*args, **kw):
        raise AssertionError("Preparation must not evaluate or decode stock prices")
    monkeypatch.setattr(runner, "STUDY", tmp_path)
    monkeypatch.setattr(pq, "read_table", forbidden)
    monkeypatch.setattr(engine, "run_monthly_recent_entry", forbidden)
    p = runner.prepare_protocol()
    old = json.loads((runner.PARENT / "protocol.json").read_text())
    for key in ("gates", "periods", "input_sha256", "selected", "versions"):
        assert p[key] == old[key]
    assert p["rules"] == old["rules"] | {"new_entry_recent_sessions": 21, "new_entry_recent_return_strictly_above": 0.}
    assert p["new_start_cap"] == 3 and p["prior_monthly_actual_starts"] == 6
    assert not p["old_unused_budget_carried_forward"] and not p["read_2025_prices"]
    assert set(p["baseline_paths"]) == {"development", "exploration"}


def test_verify_fingerprint_required(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "STUDY", tmp_path)
    (tmp_path / "verification").mkdir()
    (tmp_path / "verification/checks.json").write_text(json.dumps({"tested_code_sha256": {}}))
    with pytest.raises(ValueError, match="changed after verification"):
        runner.prepare_protocol()


@pytest.mark.parametrize("fail_at,error,count", [(None, False, 3), (1, False, 1), (2, False, 2), (3, False, 3),
                                               (1, True, 1), (2, True, 2), (3, True, 3)])
def test_full_stage_orchestration_stop_count_archive_and_no_retry(monkeypatch, tmp_path, fail_at, error, count):
    import qtrade.backtest.monthly_recent_entry as engine
    import qtrade.data.research_smc_search_inputs as loader

    calls, loads = [], []
    protocol = {"periods": runner.monthly.PERIODS, "baseline_paths": {}}
    for stage in ("development", "exploration"):
        path = tmp_path / (stage + ".json")
        path.write_text("{}")
        protocol["baseline_paths"][stage] = str(path)
    def prefix(root, protocol, stage):
        loads.append(stage)
        assert protocol["periods"][stage][1] <= "2024-12-31"
        return {}, [], {}, [], []
    def simulate(*args, **kw):
        calls.append(kw["cost_multiplier"])
        kw["check_budget"]()
        if error and len(calls) == fail_at:
            raise RuntimeError("fixture error")
        return result(-.1 if len(calls) == fail_at else .1)
    monkeypatch.setattr(loader, "load_prefix", prefix)
    monkeypatch.setattr(engine, "run_monthly_recent_entry", simulate)
    monkeypatch.setattr(engine, "reconcile_recent_entry", lambda *args: {"checked": True})
    monkeypatch.setattr(runner, "compare", lambda *args: {})
    monkeypatch.setattr(runner.monthly.base, "diagnostics", lambda *args: {})
    monkeypatch.setattr(runner.monthly.base, "rss_mib", lambda: 100.)
    writer = runner.monthly.module("recent_fixture_writer", "scripts/run_smc_backtest.py")
    output = tmp_path / "run"
    outcome, comparisons, timings, details, used = runner.run_cases(protocol, output, writer)
    assert used == count and calls == [1, 1, 2][:count]
    assert loads == ["development", "exploration", "exploration"][:count]
    rows = [json.loads(line) for line in (output / "attempts.jsonl").read_text().splitlines()]
    assert [r["new_slot"] for r in rows if r["event"] == "started"] == list(range(1, count + 1))
    assert [r["monthly_series_slot"] for r in rows if r["event"] == "started"] == list(range(7, 7 + count))
    assert len(comparisons) == len(timings) == len(details) == count - int(error)
    if error:
        assert outcome["status"] == "stopped_execution_error" and rows[-1]["event"] == "failed"
    elif fail_at:
        assert outcome["status"] == "not_adopted_" + runner.prior.CASES[fail_at - 1][0] + "_failed"
    else:
        assert all(g["passed"] for g in outcome["gates"].values())
    with pytest.raises(FileExistsError):
        runner.run_cases(protocol, output, writer)
    assert len(calls) == count


def test_thresholds_are_not_weakened_for_fewer_trades():
    accepted = result()
    assert runner.daily.acceptance(accepted)["passed"]
    for bad in (result(0), result() | {"counts": {"round_trips": 19}},
                result() | {"performance": {"total_return": .1, "max_drawdown": -.251}},
                result() | {"first_unknown_valuation_date": "2021-02-01"}):
        assert not runner.daily.acceptance(bad)["passed"]


def test_actual_synthetic_pipeline_archive_report_chart_and_stress_comparison(monkeypatch, tmp_path):
    import qtrade.data.research_smc_search_inputs as loader
    from qtrade.backtest.monthly_daily_exit import run_monthly_daily_exit
    from qtrade.backtest.monthly_recent_entry import run_monthly_recent_entry
    from tests.test_monthly_recent_entry import weak_top_five

    days, frames, n = weak_top_five()
    start, end = "2021-01-04", days[n + 3]
    baseline = run_monthly_daily_exit(frames, [], {}, days, start=start, end=end)
    writer = runner.monthly.module("recent_integration_writer", "scripts/run_smc_backtest.py")
    path = tmp_path / "baseline.json"
    writer.write_new(path, baseline)
    archived = json.loads(path.read_text())
    protocol = {"periods": {"development": [start, end]}, "baseline_paths": {"development": str(path)}}
    monkeypatch.setattr(loader, "load_prefix", lambda *args: (frames, [], {}, days, []))
    output = tmp_path / "integration"
    outcome, comparison, timings, details, used = runner.run_cases(protocol, output, writer)
    assert used == 1 and outcome["status"] == "not_adopted_development_failed"
    assert comparison["development"]["daily_unfiltered_rankings_identical"]
    assert set(comparison["development"]["summaries"]) == {"daily_exit", "recent_entry"}
    candidate = json.loads((output / "development.json").read_text())
    assert runner.compare(candidate, archived) == comparison["development"]
    assert timings["development"]["reconciliation"]["journal_exact"]
    chart = runner.monthly.chart(outcome["results"], output / "EQUITY.html")
    text = runner.report(outcome, {"chart": chart}, comparison, details)
    assert "recent_return_not_positive" in text and "not_adopted_development_failed" in text
    stressed = run_monthly_recent_entry(frames, [], {}, days, start=start, end=end, cost_multiplier=2)
    pair = runner.compare(stressed, archived)
    assert set(pair["summaries"]) == {"recent_entry"} and not pair["same_cost_baseline_available"]
    archived["daily_reviews"][0]["selected"].reverse()
    with pytest.raises(ValueError, match="rankings changed"):
        runner.compare(candidate, archived)


def test_isolate_before_prepare_and_refuse_overwrite(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "STUDY", tmp_path)
    (tmp_path / "verification").mkdir()
    checks = {"pytest_exit_code": 0, "ruff_exit_code": 0, "compile_exit_code": 0,
              "tests": {"passed": 1, "failed": 0, "skipped": 0}, "protection": {"changed": []}}
    (tmp_path / "verification/checks.json").write_text(json.dumps(checks))
    def prepared():
        assert "qtrade-recent-entry-" in os.environ["QTRADE_PATHS__LOG_DIR"]
        assert "qtrade-recent-entry-" in os.environ["QTRADE_PATHS__DB_PATH"]
        return {"fixture": True}
    monkeypatch.setattr(runner, "prepare_protocol", prepared)
    guard = SimpleNamespace(no_network=lambda *args: None)
    writer = SimpleNamespace(write_new=lambda p, v: p.write_text(json.dumps(v)))
    monkeypatch.setattr(runner.monthly, "module", lambda name, path: guard if "guard" in name else writer)
    monkeypatch.setattr(runner.resource, "setrlimit", lambda *args: None)
    monkeypatch.setattr(runner.sys, "addaudithook", lambda *args: None)
    monkeypatch.setattr(runner.sys, "argv", ["run_monthly_recent_entry.py", "--prepare"])
    for key in ("QTRADE_CONFIG_DIR", "QTRADE_PATHS__DATA_DIR", "QTRADE_PATHS__CACHE_DIR", "QTRADE_PATHS__LOG_DIR",
                "QTRADE_PATHS__DB_PATH", "QT_QPA_PLATFORM"):
        monkeypatch.setenv(key, os.environ.get(key, ""))
    runner.main()
    assert json.loads((tmp_path / "protocol.json").read_text()) == {"fixture": True}
    with pytest.raises(SystemExit):
        runner.main()
    monkeypatch.setattr(runner.sys, "argv", ["run_monthly_recent_entry.py"])
    (tmp_path / "run_01").mkdir()
    with pytest.raises(SystemExit):
        runner.main()
