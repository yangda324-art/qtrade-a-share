from __future__ import annotations

import copy
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from qtrade.data.research_baostock import FIELDS
from qtrade.data.research_cohort import read_archive, select_cohort
from qtrade.data.research_expansion import (
    INPUT_PATHS,
    collection_order,
    disjoint_selection,
    prepare_expansion,
    validate_expansion,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def lock():
    return prepare_expansion(ROOT)


def source():
    prior = json.loads((ROOT / INPUT_PATHS["cohort"]).read_text())
    return read_archive(ROOT / INPUT_PATHS["universe"], prior["universe_sha256"])


def test_new_cohort_is_frozen_disjoint_and_bounded(lock):
    codes = [r["code"] for r in lock["selection"]["selected"]]
    assert len(codes) == len(set(codes)) == 100
    assert not set(codes) & set(lock["excluded_codes"])
    assert set(lock["collection_order"]) == set(codes)
    assert len(lock["collection_order"][:20]) == 20
    assert lock["selection"]["candidate_count"] == 3661
    validate_expansion(ROOT, lock)
    assert not lock["read_2025_prices"] and not lock["ready_for_returns_or_trading"]


def test_selects_without_order_name_or_status_bias(lock):
    universe = source()
    plan, excluded = lock["data_protocol"], set(lock["excluded_codes"])
    original = copy.deepcopy(universe)
    first = disjoint_selection(universe, plan, excluded)
    assert universe == original
    universe["rows"].reverse()
    for row in universe["rows"]:
        row[1:] = ["0", "renamed ST delisted"]
    second = disjoint_selection(universe, plan, excluded)
    assert [r["code"] for r in first["selected"]] == [r["code"] for r in second["selected"]]
    assert collection_order(universe, plan, second) == lock["collection_order"]


def test_pilot_uses_board_quotas_not_future_returns(lock):
    members = {r["code"]: r for r in lock["selection"]["selected"]}
    assert {members[c]["stratum"] for c in lock["collection_order"][:20]} == set(lock["strata"])
    universe = source()
    subset = {**universe, "rows": [r for r in universe["rows"] if r[0] in members]}
    expected = select_cohort(subset, {**lock["data_protocol"], "sample_size": 20})
    assert lock["collection_order"][:20] == [r["code"] for r in expected["selected"]]


@pytest.mark.parametrize("fault", ["seed", "selection", "order", "future", "overlap"])
def test_mutated_lock_is_not_silently_accepted(lock, fault):
    if fault == "seed":
        lock["data_protocol"]["seed"] = "find_more_winners"
    elif fault == "selection":
        lock["selection"]["selected"].pop()
    elif fault == "order":
        lock["collection_order"].reverse()
    elif fault == "future":
        lock["data_protocol"]["end"] = "2025-12-31"
    else:
        lock["collection_order"][0] = lock["excluded_codes"][0]
    with pytest.raises(ValueError, match="changed"):
        validate_expansion(ROOT, lock)


def test_duplicate_excluded_row_cannot_hide_in_input_validation(lock):
    universe = source()
    row = next(r for r in universe["rows"] if r[0] in lock["excluded_codes"])
    universe["rows"].append(row)
    with pytest.raises(ValueError, match="duplicate"):
        disjoint_selection(universe, lock["data_protocol"], set(lock["excluded_codes"]))
    with pytest.raises(ValueError, match="absent"):
        disjoint_selection(source(), lock["data_protocol"], {"sh.699999"})


def runner():
    spec = importlib.util.spec_from_file_location("smc_expansion_runner", ROOT / "scripts/collect_smc_expansion.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def setup(tmp_path, monkeypatch, lock):
    module = runner()
    path = tmp_path / "lock.json"
    path.write_text(json.dumps(lock))
    monkeypatch.setattr(module.provider, "check_sdk", lambda _: None)
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    return module, path


def response(code):
    return {"kind": "daily", "code": code, "start": "2020-01-01", "end": "2024-12-31",
            "fields": FIELDS.split(","), "fetched_at": datetime.now(timezone.utc).isoformat(),
            "rows": [["2020-01-02", code, "10", "11", "9", "10.5", "10", "1000", "10500", "3", "1", "0"]]}


def test_fetch_twenty_keeps_gaps_and_offline_reaudit(tmp_path, monkeypatch, lock):
    module, path = setup(tmp_path, monkeypatch, lock)
    calls = []
    output = tmp_path / "batch"

    def query(sdk, **kwargs):
        assert (output / "request.json").exists()
        assert kwargs["start"] == "2020-01-01" and kwargs["end"] == "2024-12-31"
        calls.append(kwargs["code"])
        return json.dumps(response(kwargs["code"])).encode()

    monkeypatch.setattr(module.provider, "query", query)
    result = module.fetch(path, output, tmp_path / "sdk", 1)
    assert calls == lock["collection_order"][:20]
    assert result["rows"] == result["structurally_checked"] == 20
    assert result["missing_stock_sessions"] > 0
    assert not result["ready_for_returns_or_trading"]
    monkeypatch.setattr(module.provider, "query", lambda *a, **kw: pytest.fail("offline audit used network"))
    assert module.audit_batch(path, output) == result
    with pytest.raises(FileExistsError):
        module.fetch(path, output, tmp_path / "sdk", 1)
    archive = next(output.glob("*.json.gz"))
    archive.write_bytes(b"corrupt archive")
    with pytest.raises((ValueError, OSError)):
        module.audit_batch(path, output)


def test_network_failure_stops_after_three_names_without_replacement(tmp_path, monkeypatch, lock):
    module, path = setup(tmp_path, monkeypatch, lock)
    calls = []

    def query(sdk, **kwargs):
        calls.append(kwargs["code"])
        raise TimeoutError("mock timeout")

    monkeypatch.setattr(module.provider, "query", query)
    result = module.fetch(path, tmp_path / "batch", tmp_path / "sdk", 1)
    assert calls == [c for c in lock["collection_order"][:3] for _ in range(2)]
    assert len(result["unavailable_or_invalid"]) == 20
    assert result["replacement_symbols"] == [] and result["rows"] == 0


def test_structural_failure_archived_and_not_retried_or_dropped(tmp_path, monkeypatch, lock):
    module, path = setup(tmp_path, monkeypatch, lock)

    def query(sdk, **kwargs):
        value = response(kwargs["code"])
        value["rows"][0][2] = "nan"
        return json.dumps(value).encode()

    monkeypatch.setattr(module.provider, "query", query)
    output = tmp_path / "batch"
    result = module.fetch(path, output, tmp_path / "sdk", 1)
    assert len(list(output.glob("*.json.gz"))) == 3
    assert len(result["unavailable_or_invalid"]) == 20
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["query_attempts"] == 3
    assert all(len(r["attempts"]) == 1 for r in manifest["records"][:3])


@pytest.mark.parametrize("batch", [0, 6, True])
def test_bad_batch_rejected_before_network(tmp_path, monkeypatch, lock, batch):
    module, path = setup(tmp_path, monkeypatch, lock)
    monkeypatch.setattr(module.provider, "query", lambda *a, **kw: pytest.fail("invalid batch requested network"))
    with pytest.raises(ValueError, match="batch"):
        module.fetch(path, tmp_path / "batch", tmp_path / "sdk", batch)
