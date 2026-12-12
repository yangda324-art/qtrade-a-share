from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from qtrade.data.research_baostock import FIELDS
from qtrade.data.research_expansion import prepare_expansion

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def batch(tmp_path, monkeypatch):
    lock = prepare_expansion(ROOT)
    path = tmp_path / "lock.json"
    path.write_text(json.dumps(lock))
    collector = load_script("collect_smc_expansion")
    monkeypatch.setattr(collector.provider, "check_sdk", lambda _: None)
    monkeypatch.setattr(collector.time, "sleep", lambda _: None)

    def query(sdk, **kwargs):
        code = kwargs["code"]
        halted = code == lock["collection_order"][0]
        value = {"kind": "daily", "code": code, "start": "2020-01-01", "end": "2024-12-31",
                 "fields": FIELDS.split(","), "fetched_at": datetime.now(timezone.utc).isoformat(),
                 "rows": [["2020-01-02", code, "10", "10", "10", "10", "10",
                           "" if halted else "1000", "" if halted else "10000", "3",
                           "0" if halted else "1", "0"]]}
        return json.dumps(value).encode()

    monkeypatch.setattr(collector.provider, "query", query)
    raw = tmp_path / "raw"
    collector.fetch(path, raw, tmp_path / "sdk", 1)
    monkeypatch.setattr(collector.provider, "query", lambda *a, **kw: pytest.fail("normalization called network"))
    return path, raw, lock


def test_preserves_failed_stock_nulls_and_raw_evidence(batch, tmp_path):
    lock_path, raw, lock = batch
    before = {p.name: p.read_bytes() for p in raw.iterdir()}
    output = tmp_path / "normalized"
    result = load_script("normalize_smc_expansion").normalize_batch(lock_path, raw, output)
    assert [r["code"] for r in result["records"]] == lock["collection_order"][:20]
    assert result["strict_original_accepted_symbols"] == 19
    assert result["normalized_symbols"] == result["total_rows"] == 20
    assert result["unknown_activity_stock_sessions"] == 1
    assert result["actual_missing_stock_sessions"] > 0
    assert not result["ready_for_returns_or_trading"]
    frame = pd.read_parquet(output / result["records"][0]["file"])
    assert pd.isna(frame.iloc[0].volume) and pd.isna(frame.iloc[0].amount)
    assert frame.iloc[0].observed_activity_blocked
    assert frame.iloc[0].close == 10
    assert before == {p.name: p.read_bytes() for p in raw.iterdir()}


def test_never_overwrites_or_nests_inside_raw(batch, tmp_path):
    lock_path, raw, _ = batch
    runner = load_script("normalize_smc_expansion")
    with pytest.raises(FileExistsError):
        runner.normalize_batch(lock_path, raw, raw)
    with pytest.raises(ValueError, match="archived"):
        runner.normalize_batch(lock_path, raw, raw / "normalized")
    assert not (raw / "normalized").exists()


def test_tampered_raw_fails_before_creating_output(batch, tmp_path):
    lock_path, raw, _ = batch
    next(raw.glob("*.json.gz")).write_bytes(b"tampered")
    output = tmp_path / "normalized"
    with pytest.raises((ValueError, OSError)):
        load_script("normalize_smc_expansion").normalize_batch(lock_path, raw, output)
    assert not output.exists()


def test_failure_leaves_no_success_manifest(batch, tmp_path, monkeypatch):
    lock_path, raw, _ = batch
    runner = load_script("normalize_smc_expansion")

    def fail(*args, **kwargs):
        raise ValueError("invalid active price")

    monkeypatch.setattr(runner, "normalize_daily", fail)
    output = tmp_path / "normalized"
    with pytest.raises(ValueError, match="active price"):
        runner.normalize_batch(lock_path, raw, output)
    assert not (output / "manifest.json").exists()
    assert json.loads((output / "failure.json").read_text())["status"] == "incomplete_do_not_use"
