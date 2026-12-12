from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from qtrade.backtest.monthly_selection import evaluate
from tests.test_monthly_selection import synthetic_inputs

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("monthly_selection_runner_test", ROOT / "scripts/study_monthly_selection.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_exclusive_write_keeps_old_evidence(tmp_path):
    path = tmp_path / "result.json"
    runner.write_new(path, {"kept": True})
    with pytest.raises(FileExistsError):
        runner.write_new(path, {"kept": False})
    assert json.loads(path.read_text()) == {"kept": True}


@pytest.mark.parametrize("event", ["socket.connect", "socket.getaddrinfo", "socket.sendto"])
def test_no_network(event):
    with pytest.raises(RuntimeError, match="Network forbidden"):
        runner.no_network(event, ())


def test_execution_guard_blocks_engine_and_account():
    for filename, name in (("/src/qtrade/backtest/monthly_daily_exit.py", "run_monthly_daily_exit"),
                           ("/src/qtrade/execution/historical_account.py", "__init__")):
        with pytest.raises(RuntimeError, match="forbidden"):
            runner.forbid_execution(SimpleNamespace(f_code=SimpleNamespace(co_filename=filename, co_name=name)), "call", None)
    runner.forbid_execution(SimpleNamespace(f_code=SimpleNamespace(co_filename="/monthly_selection.py", co_name="evaluate")), "call", None)


def test_protection_only_stats_not_market_reads(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    for name in ("AGENTS.md", "README.md", "pyproject.toml"):
        (tmp_path / name).write_text("fixture")
    (tmp_path / "data").mkdir(exist_ok=True)
    sealed = tmp_path / "data/2025.parquet"
    sealed.write_text("not prices; test fixture")
    monkeypatch.setattr(Path, "read_bytes", lambda *a: pytest.fail("should only stat"))
    before = runner.protected_snapshot()
    assert runner.changed_files(before) == []
    sealed.write_text("changed fixture")
    assert runner.changed_files(before) == ["data/2025.parquet"]


def test_three_tables_report_synthetic_only():
    archives, frames, days = synthetic_inputs()
    result = evaluate(archives, frames, [], {}, days)
    outputs = runner.tables(result)
    assert set(outputs) == {"TABLE_1_RANK_IC.md", "TABLE_2_GROUP_RETURNS.md", "TABLE_3_CONCENTRATION.md"}
    assert "2021-2022" in outputs["TABLE_1_RANK_IC.md"] and "2023-2024" in outputs["TABLE_1_RANK_IC.md"]
    assert "period_boundary" in outputs["TABLE_1_RANK_IC.md"]
    text = runner.report(result, {"account_backtests": 0})
    assert "不是资金账户回测" in text and "组合累计收益" in outputs["TABLE_2_GROUP_RETURNS.md"]
    assert "尚未证明可交易净盈利" in text
    result["decision"] = "insufficient_evidence_stop_momentum_changes"
    assert "停止本轮动量改造" in runner.report(result, {})


def test_failed_run_preserves_started_and_no_retry(tmp_path, monkeypatch):
    import qtrade.data.research_smc_search_inputs as inputs

    monkeypatch.setattr(runner, "STUDY", tmp_path)
    monkeypatch.setattr(runner, "protected_snapshot", lambda: {})
    monkeypatch.setattr(runner, "changed_files", lambda before: [])
    monkeypatch.setattr(inputs, "load_prefix", lambda *a: (_ for _ in ()).throw(ValueError("fixture failure")))
    with pytest.raises(ValueError, match="fixture failure"):
        runner.run({})
    assert json.loads((tmp_path / "run_01/FAILED.json").read_text())["automatic_retry"] is False
    assert (tmp_path / "run_01/STARTED.json").exists()
    with pytest.raises(FileExistsError):
        runner.run({})


def test_main_isolates_before_prepare(tmp_path, monkeypatch):
    import os

    study = tmp_path / "study"
    (study / "verification").mkdir(parents=True)
    checks = {"pytest_exit_code": 0, "ruff_exit_code": 0, "compile_exit_code": 0,
              "tests": {"passed": 1, "skipped": 0}, "protected": {"changed": []}}
    (study / "verification/checks.json").write_text(json.dumps(checks))
    monkeypatch.setattr(runner, "STUDY", study)
    monkeypatch.setattr(runner.sys, "argv", ["study", "--prepare"])
    monkeypatch.setattr(runner.sys, "addaudithook", lambda hook: None)
    monkeypatch.setattr(runner.resource, "setrlimit", lambda *a: None)

    def prepare():
        assert "qtrade-selection-" in os.environ["QTRADE_PATHS__DB_PATH"]
        assert Path(os.environ["QTRADE_CONFIG_DIR"]).is_dir()
        return {"test_fixture": True}

    monkeypatch.setattr(runner, "prepare_protocol", prepare)
    with monkeypatch.context() as env_patch:
        for key in ("QTRADE_CONFIG_DIR", "QTRADE_PATHS__DATA_DIR", "QTRADE_PATHS__CACHE_DIR", "QTRADE_PATHS__LOG_DIR", "QTRADE_PATHS__DB_PATH", "QT_QPA_PLATFORM"):
            env_patch.setenv(key, os.environ.get(key, ""))
        runner.main()
    assert (study / "protocol.json").exists()


def test_protocol_freezes_without_decoding_prices_and_detects_source_drift(tmp_path, monkeypatch):
    import pyarrow.parquet as pq

    from qtrade.data.research_smc_inputs import SOURCES
    from qtrade.data.research_smc_inputs import STUDY as DATA
    from qtrade.data.research_smc_search_inputs import EVENT_AUDIT

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "STUDY", tmp_path / "research/monthly_selection_v1")
    monkeypatch.setattr(runner, "PARENT", tmp_path / "parent.json")
    monkeypatch.setattr(pq, "read_table", lambda *a, **k: pytest.fail("prepare must not decode bars"))
    for name in [*SOURCES.values(), EVENT_AUDIT, *runner.FILES]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    records = []
    for i in range(100):
        code = f"sz.{i:06}"
        name = f"bars/{code}.parquet"
        path = tmp_path / DATA / "normalization_v1" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic sentinel, not market data")
        records.append({"code": code, "file": name, "file_sha256": runner.digest(path), "rows": 1,
                        "first": "2021-01-04", "last": "2024-12-31"})
    (tmp_path / SOURCES["bars"]).write_text(json.dumps({"records": records}))
    parent = {"parent_sha256": {}, "input_sha256": {k: runner.digest(tmp_path / p) for k, p in SOURCES.items()},
              "event_audit_sha256": runner.digest(tmp_path / EVENT_AUDIT), "baseline_paths": {},
              "selected": [{"code": r["code"], "sha256": r["file_sha256"]} for r in records]}
    runner.PARENT.write_text(json.dumps(parent))
    protocol = runner.prepare_protocol()
    assert protocol["account_backtests"] == 0 and len(protocol["selected"]) == 100
    directory = runner.STUDY / "verification"
    directory.mkdir()
    (directory / "checks.json").write_text(json.dumps({"tested_code_sha256": protocol["code_sha256"]}))
    (tmp_path / runner.FILES[0]).write_text("source drift")
    with pytest.raises(ValueError, match="Source changed"):
        runner.prepare_protocol()


def test_synthetic_formal_pipeline_does_not_dispatch_account(tmp_path, monkeypatch):
    import qtrade.data.research_smc_search_inputs as inputs

    archives, frames, days = synthetic_inputs()
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "STUDY", tmp_path)
    monkeypatch.setattr(runner, "protected_snapshot", lambda: {})
    monkeypatch.setattr(runner, "changed_files", lambda before: [])
    monkeypatch.setattr(inputs, "load_prefix", lambda *args: (frames, [], {}, days, []))
    (tmp_path / "verification").mkdir()
    (tmp_path / "verification/checks.json").write_text(json.dumps({"test_fixture": True}))
    paths = {}
    for stage, archive in archives.items():
        paths[stage] = stage + ".json"
        (tmp_path / paths[stage]).write_text(json.dumps(archive))
    meta = runner.run({"baseline_paths": paths, "source_sha256": {}, "code_sha256": {}})
    assert meta["account_backtests"] == 0 and meta["evaluations_started"] == 1
    assert len(list((tmp_path / "run_01").glob("TABLE_*.md"))) == 3
    assert (tmp_path / "run_01/metadata.json").exists()
    assert not (tmp_path / "run_01/FAILED.json").exists()
