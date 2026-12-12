from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from qtrade.data.research_cohort import sha256
from qtrade.data.research_partial_sample import coverage_impact, load_diagnostic_pilot


def frozen_cohort():
    counts = {"sh_main": 40, "sz_main_sme": 37, "chinext": 21, "star": 2}
    selected = [{"code": f"{group}_{i}", "stratum": group}
                for group, count in counts.items() for i in range(count)]
    return {"selection": {"selected": selected}, "strata": list(counts),
            "collection_order": [r["code"] for r in selected]}


def event(code="sh.600000", **changes):
    return {"code": code, "record_date": "2020-01-02", "ex_date": "2020-01-03",
            "cash_pay_date": "2020-01-07", "bonus_listing_date": "2020-01-06",
            "cash_per_share_before_tax": "0.45", "bonus_per_share": "0.1",
            "capitalization_per_share": "0.3", "timing_issues": [], **changes}


@pytest.fixture
def pilot(tmp_path):
    codes, records = [f"sh.{600000 + i}" for i in range(20)], []
    (tmp_path / "bars").mkdir()
    for code in codes:
        frame = pd.DataFrame({"vendor_code": [code, code], "adjustflag": ["3", "3"],
                              "session_date": ["2020-01-02", "2020-01-03"]})
        filename = f"bars/{code}.parquet"
        frame.to_parquet(tmp_path / filename)
        records.append({"code": code, "file": filename, "rows": len(frame),
                        "file_sha256": sha256((tmp_path / filename).read_bytes()),
                        "missing_sessions": [], "quality_issues": [],
                        "listing_end_review": {"delisting_date": None, "conflicts": [],
                                               "unexplained_missing_sessions": []}})
    manifest = {"schema": "historical_cohort_normalization_v1", "records": records}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return tmp_path, codes, manifest


def test_missingness_is_not_zero_return_or_permission_for_full_sample_inference():
    lock = frozen_cohort()
    counts = {"sh_main": 15, "sz_main_sme": 28, "chinext": 11, "star": 1}
    received = [r["code"] for r in lock["selection"]["selected"]
                if int(r["code"].rsplit("_", 1)[1]) < counts[r["stratum"]]]
    original = copy.deepcopy(lock)
    result = coverage_impact(lock, received)
    assert result["received_raw_responses"] == 55 and result["missing_count"] == 45
    assert result["missing_return_effect"] is None
    assert not result["missing_returns_assumed_zero"]
    assert not result["complete_cohort_inference_allowed"]
    assert result["raw_availability_is_not_backtest_approval"]
    assert result["strata"][0]["planned_weight"] == .4
    assert result["strata"][0]["received_weight"] == pytest.approx(15 / 55)
    assert lock == original


def test_no_received_prices_produces_unknown_weight_not_nan():
    result = coverage_impact(frozen_cohort(), [])
    assert result["missing_count"] == 100
    assert all(r["received_weight"] is None for r in result["strata"])
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("fault", ["duplicate", "foreign", "replaced", "order"])
def test_coverage_identity_changes_fail_closed(fault):
    lock = frozen_cohort()
    received = lock["collection_order"][:20]
    if fault == "duplicate":
        received.append(received[0])
    elif fault == "foreign":
        received.append("outside-cohort")
    elif fault == "replaced":
        lock["selection"]["selected"][-1] = lock["selection"]["selected"][0]
    else:
        lock["collection_order"][-1] = lock["collection_order"][0]
    with pytest.raises(ValueError, match="invalid frozen"):
        coverage_impact(lock, received)


def test_load_preserves_exact_pilot_and_labels_historical_events(pilot):
    path, codes, _ = pilot
    candidate = event()
    original = copy.deepcopy(candidate)
    frames, events = load_diagnostic_pilot(path, codes, [candidate])
    assert list(frames) == codes and len(frames) == 20
    assert events[0]["event_id"] == "sh.600000:2020-01-03"
    assert events[0]["data_kind"] == "historical_diagnostic_event_not_live_quote"
    assert candidate == original


@pytest.mark.parametrize("fault", ["incomplete", "reordered", "duplicate", "missing_day", "quality",
                                  "delisted", "hash", "path", "future", "adjust", "bar_duplicate"])
def test_pilot_cannot_silently_skip_or_repair_data(pilot, fault):
    path, codes, manifest = pilot
    record = manifest["records"][0]
    if fault == "incomplete":
        codes.pop()
    elif fault == "reordered":
        codes.reverse()
    elif fault == "duplicate":
        codes[-1] = codes[0]
    elif fault == "missing_day":
        record["missing_sessions"] = ["2020-01-03"]
    elif fault == "quality":
        record["quality_issues"] = ["invalid_price"]
    elif fault == "delisted":
        record["listing_end_review"]["delisting_date"] = "2020-01-03"
    elif fault == "hash":
        record["file_sha256"] = "changed"
    elif fault == "path":
        record["file"] = "../outside.parquet"
    else:
        file = path / record["file"]
        frame = pd.read_parquet(file)
        if fault == "future":
            frame.loc[1, "session_date"] = "2025-01-02"
        elif fault == "adjust":
            frame["adjustflag"] = "1"
        else:
            frame.loc[1, "session_date"] = frame.loc[0, "session_date"]
        frame.to_parquet(file)
        record["file_sha256"] = sha256(file.read_bytes())
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        load_diagnostic_pilot(path, codes, [])


@pytest.mark.parametrize("fault", ["duplicate", "foreign", "timing", "cash_date", "share_date", "future"])
def test_events_need_valid_identity_and_timing(pilot, fault):
    path, codes, _ = pilot
    events = [event()]
    if fault == "duplicate":
        events.append(event())
    elif fault == "foreign":
        events[0]["code"] = "sz.000001"
    elif fault == "timing":
        events[0]["timing_issues"] = ["unresolved"]
    elif fault == "cash_date":
        events[0]["cash_pay_date"] = None
    elif fault == "share_date":
        events[0]["bonus_listing_date"] = None
    else:
        events[0]["ex_date"] = "2025-01-02"
    with pytest.raises(ValueError):
        load_diagnostic_pilot(path, codes, events)


def runner():
    path = Path(__file__).resolve().parents[1] / "scripts/run_smc_pilot_diagnostic.py"
    spec = importlib.util.spec_from_file_location("pilot_diagnostic", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_synthetic_probes_cover_delayed_cash_listing_and_are_not_strategy_trades():
    probes = runner().probe_events([{**event(), "event_id": "synthetic"}])
    assert probes == [{"event_id": "synthetic", "kind": "synthetic_ledger_probe_not_strategy_trade",
                       "passed": True, "shares_added": 40, "cash": "45.00",
                       "bonus_listing_date": "2020-01-06"}]


def test_synthetic_cash_rounding_matches_ledger_half_up():
    probes = runner().probe_events([{**event(cash_per_share_before_tax="0.00105"), "event_id": "rounding"}])
    assert probes[0]["cash"] == "0.11"


def test_protocol_preparation_is_price_blind_and_never_overwrites(tmp_path, monkeypatch):
    module = runner()
    # Preparation may audit hashes, but may not generate strategy signals.
    import qtrade.strategies.research_smc as smc

    def forbidden(*args, **kwargs):
        raise AssertionError("must freeze before computing signals")

    monkeypatch.setattr(smc, "scan_symbol", forbidden)
    protocol = module.prepare_protocol()
    assert protocol["purpose"] == "engineering_diagnostic_only"
    assert len(protocol["selected"]) == 20
    assert not protocol["parameter_search"]
    assert not protocol["complete_cohort_inference_allowed"]
    output = tmp_path / "protocol.json"
    module.write_new(output, protocol)
    before = output.read_bytes()
    with pytest.raises(FileExistsError):
        module.write_new(output, {})
    assert output.read_bytes() == before
