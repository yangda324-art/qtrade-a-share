from __future__ import annotations

import copy
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("tested_daily_exit_continuation", ROOT / "scripts/continue_monthly_daily_exit.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def origin():
    return (
        {"status": "stopped_execution_error", "new_backtests_used": 1, "new_backtests_max": 3,
         "prior_monthly_backtests": 3, "monthly_series_total": 4, "gates": {}, "per_case": {}, "chart": None,
         "protection": {"changed": [], "frozen_sha256_changed": []}},
        [{"new_slot": 1, "monthly_series_slot": 4, "name": "development", "stage": "development",
          "cost_multiplier": 1, "event": "started"},
         {"new_slot": 1, "name": "development", "event": "failed",
          "error": "ValueError: Original monthly signal/selection changed"}],
    )


def result(ret=.1):
    return {"performance": {"total_return": ret, "max_drawdown": -.2},
            "first_unknown_valuation_date": None, "counts": {"round_trips": 25}}


def test_authorized_single_failure_only():
    summary, ledger = origin()
    runner.validate_origin(summary, ledger)
    for field, value in (("new_backtests_used", 0), ("new_backtests_max", 4),
                         ("status", "not_adopted_development_failed"), ("per_case", {"development": {}})):
        altered = copy.deepcopy(summary)
        altered[field] = value
        with pytest.raises(ValueError, match="authorized single"):
            runner.validate_origin(altered, ledger)
    for altered in (ledger * 2, ledger[:1], ledger[:1] + [ledger[1] | {"error": "Other failure"}]):
        with pytest.raises(ValueError, match="authorized single"):
            runner.validate_origin(summary, altered)


def test_prepare_preserves_rules_data_and_only_increases_start_cap(monkeypatch, tmp_path):
    import pyarrow.parquet as pq

    import qtrade.backtest.monthly_daily_exit as engine
    def forbidden(*args, **kwargs):
        raise AssertionError("Preparation must not decode prices or evaluate stocks")
    monkeypatch.setattr(runner, "STUDY", tmp_path)
    monkeypatch.setattr(pq, "read_table", forbidden)
    monkeypatch.setattr(engine, "run_monthly_daily_exit", forbidden)
    p = runner.prepare_protocol()
    original = json.loads((runner.PARENT / "protocol.json").read_text())
    for key in ("rules", "gates", "periods", "selected", "input_sha256", "baseline_paths", "versions"):
        assert p[key] == original[key]
    assert p["remaining_actual_slots"] == [2, 3, 4] and p["actual_start_cap"] == 4
    assert p["previous_failed_starts"] == 1 and p["monthly_series_cumulative_max"] == 7
    assert p["budget"] == original["budget"] | {"max_backtests": 4, "remaining_backtests": 3}
    assert not p["read_2025_prices"] and not p["strategy_changed"]
    assert "research/monthly_daily_exit_v1/run_01/attempts.jsonl" in p["parent_evidence_sha256"]


def test_source_change_requires_new_verification(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "STUDY", tmp_path)
    (tmp_path / "verification").mkdir()
    (tmp_path / "verification/checks.json").write_text(json.dumps({"tested_code_sha256": {}}))
    with pytest.raises(ValueError, match="changed after verification"):
        runner.prepare_protocol()


@pytest.mark.parametrize("fail_at,error,expected_calls", [(None, False, 3), (1, False, 1), (2, False, 2),
                                                       (3, False, 3), (1, True, 1), (2, True, 2), (3, True, 3)])
def test_real_continuation_orchestration_counts_stops_and_writes_once(monkeypatch, tmp_path, fail_at, error, expected_calls):
    import qtrade.backtest.monthly_daily_exit as engine
    import qtrade.data.research_smc_search_inputs as loader

    calls, periods = [], []
    protocol = {"periods": runner.monthly.PERIODS, "baseline_paths": {}}
    for name, _, _ in runner.CASES:
        path = tmp_path / ("baseline_" + name + ".json")
        path.write_text(json.dumps({"archived": name}))
        protocol["baseline_paths"][name] = str(path)
    def prefix(root, protocol, stage):
        periods.append(stage)
        assert protocol["periods"][stage][1] <= "2024-12-31"
        return {}, [], {}, [], []
    def simulate(*args, **kw):
        calls.append((kw["start"], kw["end"], kw["cost_multiplier"]))
        kw["check_budget"]()
        if error and len(calls) == fail_at:
            raise RuntimeError("fixture execution failure")
        return result(ret=-.1 if len(calls) == fail_at else .1)
    monkeypatch.setattr(loader, "load_prefix", prefix)
    monkeypatch.setattr(engine, "run_monthly_daily_exit", simulate)
    monkeypatch.setattr(engine, "reconcile_daily_exit", lambda *args: {"checked": True})
    monkeypatch.setattr(runner.monthly.base, "rss_mib", lambda: 100.)
    monkeypatch.setattr(runner.monthly.base, "diagnostics", lambda *args: {})
    monkeypatch.setattr(runner.daily, "compare", lambda r, b: {"baseline": b})
    writer = runner.monthly.module("retry_fixture_writer", "scripts/run_smc_backtest.py")
    output = tmp_path / "run"
    outcome, comparisons, timings, details, count = runner.run_cases(protocol, output, writer)
    assert count == expected_calls == len(calls)
    assert periods == ["development", "exploration", "exploration"][:expected_calls]
    assert [c[2] for c in calls] == [1, 1, 2][:expected_calls]
    ledger = [json.loads(line) for line in (output / "attempts.jsonl").read_text().splitlines()]
    assert [r["new_slot"] for r in ledger if r["event"] == "started"] == list(range(2, 2 + count))
    assert [r["monthly_series_slot"] for r in ledger if r["event"] == "started"] == list(range(5, 5 + count))
    assert len(comparisons) == len(timings) == len(details) == count - int(error)
    if error:
        assert outcome["status"] == "stopped_execution_error" and ledger[-1]["event"] == "failed"
    elif fail_at:
        assert outcome["status"] == "not_adopted_" + runner.CASES[fail_at - 1][0] + "_failed"
    else:
        assert all(g["passed"] for g in outcome["gates"].values())
        assert 1 + count == 4
    for name in outcome["results"]:
        assert json.loads((output / (name + ".json")).read_text()) == outcome["results"][name]
    saved = (output / "attempts.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        runner.run_cases(protocol, output, writer)
    assert (output / "attempts.jsonl").read_bytes() == saved and len(calls) == expected_calls


def test_isolation_before_prepare_and_no_overwrite(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "STUDY", tmp_path)
    (tmp_path / "verification").mkdir()
    checks = {"pytest_exit_code": 0, "ruff_exit_code": 0, "compile_exit_code": 0,
              "tests": {"passed": 1, "failed": 0, "skipped": 0}, "protection": {"changed": []}}
    (tmp_path / "verification/checks.json").write_text(json.dumps(checks))
    def prepared():
        assert "qtrade-daily-exit-retry-" in os.environ["QTRADE_PATHS__LOG_DIR"]
        assert "qtrade-daily-exit-retry-" in os.environ["QTRADE_PATHS__DB_PATH"]
        return {"fixture": True}
    monkeypatch.setattr(runner, "prepare_protocol", prepared)
    guard = SimpleNamespace(no_network=lambda *args: None)
    writer = SimpleNamespace(write_new=lambda p, v: p.write_text(json.dumps(v)))
    monkeypatch.setattr(runner.monthly, "module", lambda name, path: guard if "guard" in name else writer)
    monkeypatch.setattr(runner.resource, "setrlimit", lambda *args: None)
    monkeypatch.setattr(runner.sys, "addaudithook", lambda *args: None)
    monkeypatch.setattr(runner.sys, "argv", ["continue_monthly_daily_exit.py", "--prepare"])
    for key in ("QTRADE_CONFIG_DIR", "QTRADE_PATHS__DATA_DIR", "QTRADE_PATHS__CACHE_DIR", "QTRADE_PATHS__LOG_DIR",
                "QTRADE_PATHS__DB_PATH", "QT_QPA_PLATFORM"):
        monkeypatch.setenv(key, os.environ.get(key, ""))
    runner.main()
    assert json.loads((tmp_path / "protocol.json").read_text()) == {"fixture": True}
    with pytest.raises(SystemExit):
        runner.main()
    monkeypatch.setattr(runner.sys, "argv", ["continue_monthly_daily_exit.py"])
    (tmp_path / "run_01").mkdir()
    with pytest.raises(SystemExit):
        runner.main()


def test_synthetic_engine_through_archived_comparison_report_and_chart(monkeypatch, tmp_path):
    import qtrade.data.research_smc_search_inputs as loader
    from qtrade.backtest.monthly_momentum import run_monthly_momentum
    from tests.test_monthly_daily_exit import crossing

    days, frames, n = crossing()
    start, end = "2021-01-04", days[n + 4]
    writer = runner.monthly.module("retry_integration_writer", "scripts/run_smc_backtest.py")
    baseline = run_monthly_momentum(frames, [], {}, days, start=start, end=end)
    path = tmp_path / "baseline.json"
    writer.write_new(path, baseline)
    protocol = {"periods": {"development": [start, end]}, "baseline_paths": {"development": str(path)}}
    def prefix(root, protocol, stage):
        assert stage == "development"
        return frames, [], {}, days, []
    monkeypatch.setattr(loader, "load_prefix", prefix)
    output = tmp_path / "integration"
    outcome, compared, timings, details, count = runner.run_cases(protocol, output, writer)
    assert count == 1 and outcome["status"] == "not_adopted_development_failed"
    assert compared["development"]["month_end_signals_identical"]
    assert timings["development"]["reconciliation"]
    chart = runner.monthly.chart(outcome["results"], output / "EQUITY.html")
    text = runner.daily.report(outcome, {"chart": chart}, compared, details)
    assert "not_adopted_development_failed" in text and "monthly" in text
    assert (output / "EQUITY.html").stat().st_size > 1000
