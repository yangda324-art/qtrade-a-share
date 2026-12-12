"""Historical null semantics, immutable evidence, and no retrospective filtering."""
from __future__ import annotations

import copy
import gzip
import importlib.util
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from qtrade.data import research_baostock as provider
from qtrade.data.research_cohort import audit_daily, sha256
from qtrade.data.research_normalization import (
    normalize_daily,
    review_listing_end,
    validate_delisting_review,
)

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "research/short_term_reversal_v2"
SESSIONS = {"2020-01-02", "2020-01-03", "2020-01-06"}


@pytest.fixture
def plan():
    return json.loads((STUDY / "protocol.json").read_bytes())


def _daily(plan, code="sh.600000"):
    return {"kind": "daily", "code": code, "start": plan["start"], "end": plan["end"],
            "fetched_at": datetime.now(timezone.utc).isoformat(), "fields": provider.FIELDS.split(","),
            "rows": [
                ["2020-01-02", code, "10", "11", "9", "10.5", "10", "1000", "10500", "3", "1", "0"],
                ["2020-01-03", code, "10.5", "10.5", "10.5", "10.5", "10.5", "", "", "3", "0", "1"],
            ]}


def _review():
    return {
        "schema": "retrospective_delisting_review_v1",
        "usage": "audit_only_not_features_or_universe_filter",
        "checked_at": "2026-11-06T03:00:00+00:00",
        "events": [{"code": "sh.600000", "delisting_date": "2020-01-03",
                    "notice_last_trading_date": "2020-01-02",
                    "sources": [{"url": "https://example.org/mock-notice", "publisher": "mock issuer",
                                 "document_date": "2020-01-03", "locator": "page 1",
                                 "evidence_type": "test_fixture"}]}],
    }


def _normalize(payload, plan):
    return normalize_daily(payload, code="sh.600000", plan=plan, sessions=SESSIONS)


def test_suspended_nulls_remain_unknown_roundtrip_no_input_mutation(plan, tmp_path):
    payload = _daily(plan)
    before = copy.deepcopy(payload)
    frame, report = _normalize(payload, plan)
    assert payload == before
    assert len(frame) == 2 and report["missing_sessions"] == ["2020-01-06"]
    assert report["suspended_sessions"] == report["unknown_activity_sessions"] == ["2020-01-03"]
    assert report["st_sessions"] == ["2020-01-03"]
    assert report["quality_issues"] == []
    assert pd.isna(frame.loc[1, "volume"]) and pd.isna(frame.loc[1, "amount"])
    assert frame.loc[0, "volume"] == 1000 and frame.loc[1, "close"] == 10.5
    assert frame.observed_activity_blocked.tolist() == [False, True]
    assert frame.session_date.tolist() == ["2020-01-02", "2020-01-03"]
    assert frame.source_fetched_at.tolist() == [payload["fetched_at"]] * 2
    path = tmp_path / "bars.parquet"
    frame.to_parquet(path, index=False)
    pd.testing.assert_frame_equal(frame, pd.read_parquet(path, use_threads=False))
    # Old evidence and its stricter validation must not be retroactively revised.
    with pytest.raises(ValueError):
        audit_daily(payload, code="sh.600000", plan=plan, sessions=SESSIONS)


@pytest.mark.parametrize("row,index,value", [
    (0, 7, ""), (0, 8, ""), (1, 2, ""), (1, 6, ""), (1, 7, "nan"),
    (1, 8, "inf"), (1, 7, "-1"), (0, 3, "8"), (0, 6, "0"),
    (0, 9, "2"), (1, 10, "2"), (1, 11, ""), (0, 1, "sz.000001"),
    (1, 0, "2020-01-02"), (1, 0, "2020-01-04"), (1, 0, "2025-01-02"),
])
def test_invalid_values_are_not_silently_repaired(plan, row, index, value):
    payload = _daily(plan)
    payload["rows"][row][index] = value
    with pytest.raises(ValueError):
        _normalize(payload, plan)


@pytest.mark.parametrize("fault", ["empty", "oversize", "naive_fetch", "wrong_fields", "wrong_request"])
def test_request_and_budget_fail_closed(plan, fault):
    payload = _daily(plan)
    if fault == "empty":
        payload["rows"] = []
    elif fault == "oversize":
        payload["rows"] *= 751
    elif fault == "naive_fetch":
        payload["fetched_at"] = "2026-11-05T10:00:00"
    elif fault == "wrong_fields":
        payload["fields"].reverse()
    else:
        payload["end"] = "2025-12-31"
    with pytest.raises(ValueError):
        _normalize(payload, plan)


def test_zero_null_and_conflicting_activity_distinguished(plan):
    payload = _daily(plan)
    payload["rows"][1][7:9] = ["0", ""]
    frame, _ = _normalize(payload, plan)
    assert frame.loc[1, "volume"] == 0 and pd.isna(frame.loc[1, "amount"])
    payload["rows"][1][7:9] = ["1118342", "0"]
    frame, report = _normalize(payload, plan)
    assert frame.loc[1, "volume"] == 1118342 and frame.loc[1, "observed_activity_blocked"]
    assert report["quality_issues"] == [{"date": "2020-01-03", "reason": "suspended_with_positive_activity"}]
    payload["rows"][0][8] = "0"
    frame, report = _normalize(payload, plan)
    assert report["quality_issues"][0]["reason"] == "active_without_positive_activity"
    assert frame.loc[0, "observed_activity_blocked"]


def test_delisting_audit_is_not_a_filter_feature_or_terminal_cash(plan):
    frame, report = _normalize(_daily(plan), plan)
    original_frame, original_report = frame.copy(deep=True), copy.deepcopy(report)
    event = validate_delisting_review(_review(), {"sh.600000"})["sh.600000"]
    result = review_listing_end(frame, report, event)
    assert result["missing_on_or_after_delisting"] == ["2020-01-06"]
    assert result["nontrading_vendor_rows_on_or_after_delisting"] == ["2020-01-03"]
    assert result["unexplained_missing_sessions"] == result["conflicts"] == []
    assert result["terminal_proceeds"] is None
    assert "delisting_date" not in frame
    pd.testing.assert_frame_equal(frame, original_frame)
    assert report == original_report
    result = review_listing_end(frame, report, None)
    assert result["missing_on_or_after_delisting"] == []
    assert result["unexplained_missing_sessions"] == ["2020-01-06"]


def test_delisting_does_not_explain_earlier_gaps_and_conflicts_are_flagged(plan):
    frame, report = _normalize(_daily(plan), plan)
    event = _review()["events"][0]
    event["delisting_date"] = "2020-01-07"
    result = review_listing_end(frame, report, event)
    assert result["unexplained_missing_sessions"] == ["2020-01-06"]
    event["delisting_date"] = "2020-01-02"
    event["notice_last_trading_date"] = "2019-12-31"
    result = review_listing_end(frame, report, event)
    assert len(result["conflicts"]) == 2
    assert result["conflicts"][0]["reason"] == "vendor_active_on_or_after_delisting"


@pytest.mark.parametrize("fault", ["code", "duplicate", "dates", "source", "usage", "future"])
def test_invalid_delisting_index_rejected(fault):
    review = _review()
    if fault == "code":
        review["events"][0]["code"] = "sz.000001"
    elif fault == "duplicate":
        review["events"] *= 2
    elif fault == "dates":
        review["events"][0]["notice_last_trading_date"] = "2020-01-03"
    elif fault == "source":
        review["events"][0]["sources"] = []
    elif fault == "usage":
        review["usage"] = "features"
    else:
        review["events"][0]["delisting_date"] = "2027-01-01"
    with pytest.raises(ValueError):
        validate_delisting_review(review, {"sh.600000"})


@pytest.fixture
def frozen_bundle(tmp_path, monkeypatch, plan):
    spec = importlib.util.spec_from_file_location("normalizer_cli", ROOT / "scripts/normalize_research_cohort.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    collector = module.collector
    plan["sample_size"] = 2
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps(plan))
    monkeypatch.setattr(provider, "check_sdk", lambda path: None)
    monkeypatch.setattr(collector.time, "sleep", lambda _: None)

    def fake_query(sdk, *, kind, start, end, code=""):
        if kind == "universe":
            return json.dumps({"kind": kind, "start": start, "end": end,
                               "fields": ["code", "tradeStatus", "code_name"],
                               "rows": [["sh.600000", "1", "one"], ["sh.600001", "0", "ST two"]]}).encode()
        return json.dumps(_daily(plan, code)).encode()

    monkeypatch.setattr(provider, "query", fake_query)
    bundle = tmp_path / "bundle"
    collector.freeze(protocol, STUDY / "exchange_calendar.json", bundle, tmp_path / "sdk")
    collector.collect(bundle, tmp_path / "sdk")
    monkeypatch.setattr(provider, "query", lambda *a, **k: pytest.fail("normalization must be offline"))
    notice = tmp_path / "review.json"
    notice.write_text(json.dumps(_review()))
    return module, bundle, notice


def test_offline_bundle_retains_all_members_and_old_evidence(frozen_bundle, tmp_path):
    module, bundle, notice = frozen_bundle
    before = {p: sha256(p.read_bytes()) for p in bundle.rglob("*") if p.is_file()}
    output = tmp_path / "normalized"
    report = module.normalize_bundle(bundle, output, notice)
    assert report["normalized_symbols"] == report["selected_symbols"] == 2
    assert report["total_rows"] == 4 and report["unknown_activity_stock_sessions"] == 2
    assert report["strict_original_accepted_symbols"] == 0
    assert not report["ready_for_returns_or_trading"] and report["historical_data_only"]
    assert report["status"] == "normalized_with_review_items"
    for record in report["records"]:
        path = output / record["file"]
        assert sha256(path.read_bytes()) == record["file_sha256"]
        frame = pd.read_parquet(path, use_threads=False)
        assert pd.isna(frame.loc[1, "volume"])
        assert "delisting_date" not in frame
    assert all(sha256(p.read_bytes()) == digest for p, digest in before.items())
    assert module.collector.audit_bundle(bundle)["query_failures"] == 2
    with pytest.raises(FileExistsError):
        module.normalize_bundle(bundle, output, notice)
    with pytest.raises(ValueError, match="outside"):
        module.normalize_bundle(bundle, bundle / "nested", notice)


def test_conflicting_retries_fail_without_success_manifest(frozen_bundle, tmp_path):
    module, bundle, notice = frozen_bundle
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    attempt = manifest["records"][0]["attempts"][1]
    path = bundle / "prices" / attempt["file"]
    payload = json.loads(gzip.decompress(path.read_bytes()))
    payload["rows"][0][7] = "2000"
    raw = json.dumps(payload).encode()
    path.write_bytes(gzip.compress(raw))
    attempt["sha256"] = sha256(raw)
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    output = tmp_path / "conflict"
    with pytest.raises(ValueError, match="conflicting"):
        module.normalize_bundle(bundle, output, notice)
    assert not (output / "manifest.json").exists()
    assert json.loads((output / "failure.json").read_bytes())["status"] == "incomplete_do_not_use"


def test_tampered_archive_rejected_before_output_creation(frozen_bundle, tmp_path):
    module, bundle, notice = frozen_bundle
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    path = bundle / "prices" / manifest["records"][0]["attempts"][0]["file"]
    path.write_bytes(gzip.compress(b"{}"))
    output = tmp_path / "tampered"
    with pytest.raises(ValueError, match="fingerprint"):
        module.normalize_bundle(bundle, output, notice)
    assert not output.exists()


def test_import_has_no_runtime_or_llm_side_effects():
    subprocess.run([sys.executable, "-c", """
import sys
from qtrade.data import research_normalization
for name in ('qtrade.core.config', 'qtrade.core.logging', 'qtrade.data.loader', 'baostock', 'openai'):
    assert name not in sys.modules, name
"""], check=True, timeout=10)
