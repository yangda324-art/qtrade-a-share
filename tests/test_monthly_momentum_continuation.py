from __future__ import annotations

import copy
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("tested_monthly_continuation", ROOT / "scripts/continue_monthly_momentum.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def result(ret=.1, dd=-.24, trades=23, unknown=None):
    return {"performance": {"total_return": ret, "max_drawdown": dd}, "counts": {"round_trips": trades},
            "first_unknown_valuation_date": unknown}


@pytest.mark.parametrize("base", [result(), result(ret=-.1), result(trades=3), result(dd=-.4)])
def test_observation_authorization_continues_but_does_not_erase_original_gate(base):
    calls = []

    def case(name, cost):
        calls.append((name, cost))
        return base if cost == 1 else result()

    outcome = runner.evaluate_stages(case)
    assert calls == [("exploration", 1), ("exploration_stress", 2)]
    assert outcome["status"] == "supplementary_observations_completed_not_live_approved"
    assert not outcome["gates"]["exploration"]["passed"]
    assert "drawdown_within_15pct" in outcome["gates"]["exploration"]["failed"]


@pytest.mark.parametrize("base", [result(unknown="2023-03-01"), result(ret=float("nan")),
                                  result(dd=float("inf"))])
def test_unknown_or_nonfinite_still_stops_before_pressure(base):
    calls = []

    def case(*args):
        calls.append(args)
        return base

    outcome = runner.evaluate_stages(case)
    assert outcome["status"] == "stopped_unknown_valuation"
    assert len(calls) == 1


@pytest.mark.parametrize("fail_at", [1, 2])
def test_errors_stop_and_do_not_retry(fail_at):
    calls = []

    def case(*args):
        calls.append(args)
        if len(calls) == fail_at:
            raise RuntimeError("fixture error")
        return result()

    outcome = runner.evaluate_stages(case)
    assert outcome["status"] == "stopped_execution_error" and len(calls) == fail_at
    assert len(outcome["results"]) == fail_at - 1


def test_two_remaining_slots_not_three_new_and_same_resource_limit(monkeypatch):
    monkeypatch.setattr(runner.monthly.base, "rss_mib", lambda: 100.)
    b = runner.Budget()
    assert b.count == 1
    b.begin()
    assert b.count == 2
    b.begin()
    assert b.count == 3
    with pytest.raises(RuntimeError, match="Three"):
        b.begin()
    b.deadline = None
    b.started -= 601
    with pytest.raises(RuntimeError, match="600"):
        b.check()


def test_origin_requires_one_completed_development_and_only_drawdown_failure():
    summary = {"backtests_used": 1, "status": "not_adopted_development_failed",
               "gates": {"development": {"failed": ["drawdown_within_15pct"]}}}
    ledger = [{"slot": 1, "name": "development", "stage": "development", "cost_multiplier": 1, "event": "started"},
              {"slot": 1, "name": "development", "event": "completed"}]
    runner.validate_origin(summary, ledger)
    for bad in (summary | {"backtests_used": 2}, summary | {"status": "stopped_execution_error"}):
        with pytest.raises(ValueError):
            runner.validate_origin(bad, ledger)
    bad = copy.deepcopy(summary)
    bad["gates"]["development"]["failed"].append("known_valuation")
    with pytest.raises(ValueError):
        runner.validate_origin(bad, ledger)
    with pytest.raises(ValueError):
        runner.validate_origin(summary, ledger[:-1])


def test_prepare_is_metadata_only_and_keeps_original_rule_hashes(monkeypatch):
    import pyarrow.parquet as pq

    import qtrade.backtest.monthly_momentum as engine

    def forbidden(*args, **kwargs):
        raise AssertionError("No prices or evaluations in preparation")

    monkeypatch.setattr(pq, "read_table", forbidden)
    monkeypatch.setattr(engine, "run_monthly_momentum", forbidden)
    p = runner.prepare_protocol()
    assert p["remaining_slots"] == [2, 3] and p["cumulative_max_backtests"] == 3
    assert p["period"] == ["2023-01-03", "2024-12-31"]
    assert p["original_gates_preserved"]["max_drawdown_absolute"] == .15
    assert p["new_universal_drawdown_limit"] is None and not p["strategy_changed"]
    assert p["stop_on_unknown_or_execution_error"] and not p["read_2025_prices"]


def test_prepare_mode_isolates_paths_before_protocol_imports(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "STUDY", tmp_path)
    (tmp_path / "verification_02").mkdir()
    checks = {"pytest_exit_code": 0, "ruff_exit_code": 0, "compile_exit_code": 0,
              "tests": {"passed": 1, "failed": 0, "skipped": 0}, "protection": {"changed": []}}
    (tmp_path / "verification_02/checks.json").write_text(json.dumps(checks))
    calls = []

    def prepared():
        for key in ("QTRADE_CONFIG_DIR", "QTRADE_PATHS__LOG_DIR", "QTRADE_PATHS__DB_PATH"):
            assert "qtrade-monthly-continue-" in os.environ[key]
            assert not os.environ[key].startswith(str(ROOT))
        calls.append("isolated")
        return {"fixture": True}

    guard = SimpleNamespace(no_network=lambda *a: None)
    writer = SimpleNamespace(write_new=lambda *a: calls.append("written"))
    monkeypatch.setattr(runner.monthly, "module", lambda name, path: guard if "guard" in name else writer)
    monkeypatch.setattr(runner, "prepare_protocol", prepared)
    monkeypatch.setattr(runner.resource, "setrlimit", lambda *a: None)
    monkeypatch.setattr(runner.sys, "addaudithook", lambda *a: None)
    monkeypatch.setattr(runner.sys, "argv", ["continue_monthly_momentum.py", "--prepare"])
    for key in ("QTRADE_CONFIG_DIR", "QTRADE_PATHS__DATA_DIR", "QTRADE_PATHS__CACHE_DIR",
                "QTRADE_PATHS__LOG_DIR", "QTRADE_PATHS__DB_PATH", "QT_QPA_PLATFORM"):
        monkeypatch.setenv(key, os.environ.get(key, ""))
    runner.main()
    assert calls == ["isolated", "written"]
