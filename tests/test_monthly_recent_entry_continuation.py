from __future__ import annotations

import copy
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("tested_recent_continuation", ROOT / "scripts/continue_monthly_recent_entry.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def result(ret=.1, dd=-.2, trades=25):
    return {"performance": {"total_return": ret, "max_drawdown": dd},
            "first_unknown_valuation_date": None, "counts": {"round_trips": trades}}


def origin():
    development = result(trades=19) | {"period": runner.monthly.PERIODS["development"], "cost_multiplier": 1}
    summary = {"status": "not_adopted_development_failed", "new_backtests_used": 1, "new_backtests_max": 3,
               "monthly_series_total": 7, "gates": {"development": runner.daily.acceptance(development)},
               "protection": {"changed": [], "frozen_sha256_changed": []}}
    ledger = [{"new_slot": 1, "monthly_series_slot": 7, "name": "development", "stage": "development",
               "cost_multiplier": 1, "event": "started"},
              {"new_slot": 1, "name": "development", "event": "completed"}]
    return summary, ledger, development


def test_only_exact_19_trade_development_exception_allowed():
    summary, ledger, development = origin()
    runner.validate_origin(summary, ledger, development)
    for bad in (result(trades=18), result(trades=20), result(ret=0, trades=19), result(dd=-.26, trades=19),
                result(trades=19) | {"first_unknown_valuation_date": "2021-02-01"}):
        changed = development | bad
        s = summary | {"gates": {"development": runner.daily.acceptance(changed)}}
        with pytest.raises(ValueError, match="19-trade-only"):
            runner.validate_origin(s, ledger, changed)
    with pytest.raises(ValueError):
        runner.validate_origin(summary | {"new_backtests_used": 0}, ledger, development)
    with pytest.raises(ValueError):
        runner.validate_origin(summary, ledger * 2, development)


def test_budget_keeps_consumed_slot_and_resource_limits(monkeypatch):
    monkeypatch.setattr(runner.monthly.base, "rss_mib", lambda: 100.)
    b = runner.Budget()
    assert b.count == 1
    b.begin()
    b.begin()
    assert b.count == 3
    with pytest.raises(RuntimeError, match="Three"):
        b.begin()
    b.deadline = None
    b.started -= 601
    with pytest.raises(RuntimeError, match="600"):
        b.check()


def test_prepare_metadata_only_preserves_strategy_and_global_20_gate(monkeypatch, tmp_path):
    import pyarrow.parquet as pq

    import qtrade.backtest.monthly_recent_entry as engine
    def forbidden(*args, **kw):
        raise AssertionError("No decoding or backtests during freeze preparation")
    monkeypatch.setattr(runner, "STUDY", tmp_path)
    monkeypatch.setattr(pq, "read_table", forbidden)
    monkeypatch.setattr(engine, "run_monthly_recent_entry", forbidden)
    p = runner.prepare_protocol()
    old = json.loads((runner.PARENT / "protocol.json").read_text())
    for key in ("rules", "gates", "periods", "input_sha256", "selected", "versions", "baseline_paths"):
        assert p[key] == old[key]
    assert p["accepted_development_completed_trades"] == 19 and p["global_minimum_completed_trades"] == 20
    assert p["development_original_gate"]["failed"] == ["completed_trades_at_least_20"]
    assert p["remaining_actual_slots"] == [2, 3] and p["actual_start_cap"] == 3
    assert not p["strategy_changed"] and not p["read_2025_prices"] and p["post_result_exception"]


def test_source_change_after_verification_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "STUDY", tmp_path)
    (tmp_path / "verification").mkdir()
    (tmp_path / "verification/checks.json").write_text(json.dumps({"tested_code_sha256": {}}))
    with pytest.raises(ValueError, match="changed after verification"):
        runner.prepare_protocol()


@pytest.mark.parametrize("bad", [result(ret=0), result(ret=-.1), result(dd=-.251), result(trades=19),
                                 result() | {"first_unknown_valuation_date": "2023-02-01"}])
def test_exploration_failure_blocks_stress_including_19_trades(bad):
    calls = []
    outcome = runner.evaluate_stages(lambda *args: calls.append(args) or bad)
    assert calls == [("exploration", 1)] and outcome["status"] == "not_adopted_exploration_failed"


@pytest.mark.parametrize("fail_at,error,count", [(None, False, 2), (1, False, 1), (2, False, 2),
                                               (1, True, 1), (2, True, 2)])
def test_orchestration_starts_at_two_stops_and_never_reruns_development(monkeypatch, tmp_path, fail_at, error, count):
    import qtrade.backtest.monthly_recent_entry as engine
    import qtrade.data.research_smc_search_inputs as loader

    calls, stages = [], []
    baseline = tmp_path / "baseline.json"
    baseline.write_text("{}")
    protocol = {"periods": runner.monthly.PERIODS, "baseline_paths": {"exploration": str(baseline)}}
    def prefix(root, protocol, stage):
        stages.append(stage)
        assert stage == "exploration" and protocol["periods"][stage] == ["2023-01-03", "2024-12-31"]
        return {}, [], {}, [], []
    def simulate(*args, **kw):
        calls.append(kw["cost_multiplier"])
        assert [kw["start"], kw["end"]] == ["2023-01-03", "2024-12-31"]
        kw["check_budget"]()
        if error and len(calls) == fail_at:
            raise RuntimeError("fixture failure")
        return result(ret=-.1 if len(calls) == fail_at else .1,
                      dd=-.4 if kw["cost_multiplier"] == 2 else -.2, trades=3 if kw["cost_multiplier"] == 2 else 25)
    monkeypatch.setattr(loader, "load_prefix", prefix)
    monkeypatch.setattr(engine, "run_monthly_recent_entry", simulate)
    monkeypatch.setattr(engine, "reconcile_recent_entry", lambda *args: {"checked": True})
    monkeypatch.setattr(runner.recent, "compare", lambda *args: {})
    monkeypatch.setattr(runner.monthly.base, "diagnostics", lambda *args: {})
    monkeypatch.setattr(runner.monthly.base, "rss_mib", lambda: 100.)
    writer = runner.monthly.module("continued_recent_fixture_writer", "scripts/run_smc_backtest.py")
    output = tmp_path / "run"
    outcome, comparisons, timings, details, used = runner.run_cases(protocol, output, writer)
    assert used == count + 1 and calls == [1, 2][:count] and stages == ["exploration"] * count
    rows = [json.loads(line) for line in (output / "attempts.jsonl").read_text().splitlines()]
    assert [r["new_slot"] for r in rows if r["event"] == "started"] == list(range(2, 2 + count))
    assert [r["monthly_series_slot"] for r in rows if r["event"] == "started"] == list(range(8, 8 + count))
    assert len(comparisons) == len(timings) == len(details) == count - int(error)
    if error:
        assert outcome["status"] == "stopped_execution_error" and rows[-1]["event"] == "failed"
    elif fail_at:
        assert outcome["status"] == "not_adopted_" + runner.CASES[fail_at - 1][0] + "_failed"
    else:
        assert outcome["status"] == "authorized_continuation_passed_historical_only"
        assert set(outcome["gates"]["exploration_stress"]["checks"]) == {"known_valuation", "positive_net_return"}
    saved = (output / "attempts.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        runner.run_cases(protocol, output, writer)
    assert (output / "attempts.jsonl").read_bytes() == saved and len(calls) == count


def test_real_synthetic_archive_comparison_report_and_chart(monkeypatch, tmp_path):
    import qtrade.data.research_smc_search_inputs as loader
    from qtrade.backtest.monthly_daily_exit import run_monthly_daily_exit
    from tests.test_monthly_recent_entry import weak_top_five

    days, frames, n = weak_top_five()
    start, end = "2021-01-04", days[n + 3]
    writer = runner.monthly.module("continued_recent_integration_writer", "scripts/run_smc_backtest.py")
    base = run_monthly_daily_exit(frames, [], {}, days, start=start, end=end)
    path = tmp_path / "baseline.json"
    writer.write_new(path, base)
    protocol = {"periods": {"exploration": [start, end]}, "baseline_paths": {"exploration": str(path)}}
    monkeypatch.setattr(loader, "load_prefix", lambda *args: (frames, [], {}, days, []))
    output = tmp_path / "integration"
    outcome, comparisons, timings, details, used = runner.run_cases(protocol, output, writer)
    assert used == 2 and outcome["status"] == "not_adopted_exploration_failed"
    assert comparisons["exploration"]["daily_unfiltered_rankings_identical"]
    assert timings["exploration"]["reconciliation"]["journal_exact"]
    chart = runner.monthly.chart(outcome["results"], output / "EQUITY.html")
    archived = copy.deepcopy(outcome["results"]["exploration"])
    archived["counts"].update(buy_fills=20, round_trips=19)
    text = runner.report(outcome, {"chart": chart}, comparisons, details, archived)
    assert "19笔" in text and "后段最低完成周期仍为20笔" in text and "not_adopted_exploration_failed" in text
    assert (output / "EQUITY.html").stat().st_size > 1000


def test_isolate_before_prepare_and_no_overwrite(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "STUDY", tmp_path)
    (tmp_path / "verification").mkdir()
    checks = {"pytest_exit_code": 0, "ruff_exit_code": 0, "compile_exit_code": 0,
              "tests": {"passed": 1, "failed": 0, "skipped": 0}, "protection": {"changed": []}}
    (tmp_path / "verification/checks.json").write_text(json.dumps(checks))
    def prepared():
        assert "qtrade-recent-continue-" in os.environ["QTRADE_PATHS__LOG_DIR"]
        assert "qtrade-recent-continue-" in os.environ["QTRADE_PATHS__DB_PATH"]
        return {"fixture": True}
    monkeypatch.setattr(runner, "prepare_protocol", prepared)
    guard = SimpleNamespace(no_network=lambda *args: None)
    writer = SimpleNamespace(write_new=lambda p, v: p.write_text(json.dumps(v)))
    monkeypatch.setattr(runner.monthly, "module", lambda name, path: guard if "guard" in name else writer)
    monkeypatch.setattr(runner.resource, "setrlimit", lambda *args: None)
    monkeypatch.setattr(runner.sys, "addaudithook", lambda *args: None)
    monkeypatch.setattr(runner.sys, "argv", ["continue_monthly_recent_entry.py", "--prepare"])
    for key in ("QTRADE_CONFIG_DIR", "QTRADE_PATHS__DATA_DIR", "QTRADE_PATHS__CACHE_DIR", "QTRADE_PATHS__LOG_DIR",
                "QTRADE_PATHS__DB_PATH", "QT_QPA_PLATFORM"):
        monkeypatch.setenv(key, os.environ.get(key, ""))
    runner.main()
    assert json.loads((tmp_path / "protocol.json").read_text()) == {"fixture": True}
    with pytest.raises(SystemExit):
        runner.main()
    monkeypatch.setattr(runner.sys, "argv", ["continue_monthly_recent_entry.py"])
    (tmp_path / "run_01").mkdir()
    with pytest.raises(SystemExit):
        runner.main()
