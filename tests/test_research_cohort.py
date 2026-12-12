"""Bounded collection is independent of live settings, LLMs and market networks."""
from __future__ import annotations

import copy
import gzip
import importlib.util
import json
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from qtrade.data import research_baostock as provider
from qtrade.data.research_cohort import (
    audit_daily,
    read_archive,
    select_cohort,
    sha256,
    validate_protocol,
)
from qtrade.data.research_snapshot import research_sessions

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "research/short_term_reversal_v2"


@pytest.fixture
def plan():
    return json.loads((STUDY / "protocol.json").read_bytes())


def _universe(plan, rows=None):
    if rows is None:
        rows = [[f"sh.60000{i}", "0" if i == 0 else "1", "name"] for i in range(7)]
        rows += [["sz.000001", "1", "ST name"], ["sz.000002", "1", "name"], ["sh.688001", "1", "name"]]
    return {"kind": "universe", "start": plan["universe_date"], "end": plan["universe_date"],
            "fields": ["code", "tradeStatus", "code_name"], "rows": rows}


def _daily(plan, code="sh.600000"):
    return {"kind": "daily", "code": code, "start": plan["start"], "end": plan["end"],
            "fetched_at": datetime.now(timezone.utc).isoformat(), "fields": provider.FIELDS.split(","),
            "rows": [["2020-01-02", code, "10", "11", "9", "10.5", "10", "1000", "10500", "3", "1", "0"]]}


def test_calendar_and_explicit_budget(plan):
    validate_protocol(plan)
    sessions = research_sessions(json.loads((STUDY / "exchange_calendar.json").read_bytes()),
                                 start=date(2020, 1, 1), end=date(2024, 12, 31))
    assert len(sessions) == 1212
    assert "2020-01-31" not in sessions and "2020-02-03" in sessions
    assert "2024-02-09" not in sessions
    assert len(sessions) * plan["sample_size"] < plan["budget"]["max_total_rows"]


@pytest.mark.parametrize("fault", ["future_universe", "oversize", "adjusted", "workers", "period_overlap"])
def test_invalid_protocol_rejected(plan, fault):
    if fault == "future_universe":
        plan["universe_date"] = "2023-01-03"
    elif fault == "oversize":
        plan["sample_size"] = 101
    elif fault == "adjusted":
        plan["adjustflag"] = "2"
    elif fault == "workers":
        plan["budget"]["workers"] = 2
    else:
        plan["periods"]["validation"][0] = "2022-12-31"
    with pytest.raises(ValueError):
        validate_protocol(plan)


def test_selection_uses_historical_codes_not_order_names_or_status(plan):
    plan["sample_size"] = 5
    universe = _universe(plan)
    first = select_cohort(universe, plan)
    assert first["quotas"] == {"sh_main": 4, "sz_main_sme": 1, "chinext": 0, "star": 0}
    universe["rows"].reverse()
    assert select_cohort(universe, plan) == first
    for row in universe["rows"]:
        row[1], row[2] = "0", "renamed ST delisted"
    second = select_cohort(universe, plan)
    assert [r["code"] for r in first["selected"]] == [r["code"] for r in second["selected"]]
    plan["sample_size"] = 10
    assert len(select_cohort(universe, plan)["selected"]) == 10


def test_universe_filters_only_instrument_prefix_and_rejects_bad_dates_duplicates(plan):
    plan["sample_size"] = 10
    universe = _universe(plan)
    universe["rows"] += [["sh.000001", "1", "index"], ["sh.900001", "1", "B-share"], ["sh.510050", "1", "ETF"]]
    assert select_cohort(universe, plan)["candidate_count"] == 10
    universe["rows"].append(universe["rows"][0])
    with pytest.raises(ValueError, match="duplicate"):
        select_cohort(universe, plan)
    universe = _universe(plan)
    universe["start"] = "2023-01-03"
    with pytest.raises(ValueError, match="date"):
        select_cohort(universe, plan)


@pytest.mark.parametrize("index,value", [(1, "sz.000001"), (0, "2025-07-01"), (9, "2"),
                                         (2, "nan"), (2, "inf"), (3, "9"), (6, "0"),
                                         (7, "-1"), (10, ""), (11, "2")])
def test_bad_daily_rows_fail_closed(plan, index, value):
    data = _daily(plan)
    data["rows"][0][index] = value
    with pytest.raises(ValueError):
        audit_daily(data, code="sh.600000", plan=plan, sessions={"2020-01-02"})


def test_missing_suspension_and_st_are_preserved_not_filled(plan):
    data = _daily(plan)
    data["rows"][0][7:9] = ["0", "0"]
    data["rows"][0][10:12] = ["0", "1"]
    audit = audit_daily(data, code="sh.600000", plan=plan, sessions={"2020-01-02", "2020-01-03"})
    assert audit["missing_sessions"] == ["2020-01-03"]
    assert audit["suspended_sessions"] == audit["st_sessions"] == ["2020-01-02"]
    assert audit["rows"] == 1 and not audit["full_window"]
    data["rows"] = []
    assert audit_daily(data, code="sh.600000", plan=plan, sessions={"2020-01-02"})["status"] == "empty_needs_review"


def test_duplicate_dates_and_row_budget(plan):
    data = _daily(plan)
    data["rows"] *= 2
    with pytest.raises(ValueError, match="order"):
        audit_daily(data, code="sh.600000", plan=plan, sessions={"2020-01-02"})
    data["rows"] *= 751
    with pytest.raises(ValueError, match="budget"):
        audit_daily(data, code="sh.600000", plan=plan, sessions={"2020-01-02"})


def test_archive_digest_and_decompression_budget(tmp_path):
    path = tmp_path / "response.gz"
    raw = b'{"rows": []}'
    path.write_bytes(gzip.compress(raw))
    assert read_archive(path, sha256(raw)) == {"rows": []}
    with pytest.raises(ValueError, match="fingerprint"):
        read_archive(path, "0" * 64)
    raw = b"x" * (provider.MAX_BYTES + 1)
    path.write_bytes(gzip.compress(raw))
    with pytest.raises(ValueError, match="budget"):
        read_archive(path, sha256(raw))


def test_untrusted_sdk_rejected_without_process(tmp_path, monkeypatch):
    wheel = tmp_path / "untrusted.whl"
    wheel.write_bytes(b"not the pinned SDK")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("must not execute untrusted code"))
    with pytest.raises(ValueError, match="fingerprint"):
        provider.query(wheel, kind="universe", start="2019-12-31", end="2019-12-31")


def test_query_timeout_and_separate_process_per_call(tmp_path, monkeypatch):
    monkeypatch.setattr(provider, "check_sdk", lambda path: None)
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        assert kwargs["timeout"] == 35
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(command, 35)
        kwargs["stdout"].write(b'{"rows": []}')
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(TimeoutError):
        provider.query(tmp_path / "sdk", kind="universe", start="2019-12-31", end="2019-12-31")
    assert json.loads(provider.query(tmp_path / "sdk", kind="universe", start="2019-12-31", end="2019-12-31")) == {"rows": []}
    assert len(calls) == 2


def _runner():
    spec = importlib.util.spec_from_file_location("cohort_runner", ROOT / "scripts/collect_research_cohort.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_freeze_fetch_retry_and_offline_reaudit(tmp_path, monkeypatch, plan):
    runner = _runner()
    plan["sample_size"] = 2
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps(plan))
    bundle = tmp_path / "bundle"
    monkeypatch.setattr(provider, "check_sdk", lambda path: None)
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    attempts = {}

    def fake_query(sdk, *, kind, start, end, code=""):
        if kind == "universe":
            return json.dumps(_universe(plan)).encode()
        assert (bundle / "cohort.json").exists()
        attempts[code] = attempts.get(code, 0) + 1
        if attempts[code] == 1:
            raise TimeoutError("mock stream failure")
        return json.dumps(_daily(plan, code)).encode()

    monkeypatch.setattr(provider, "query", fake_query)
    runner.freeze(protocol, STUDY / "exchange_calendar.json", bundle, tmp_path / "sdk")
    with pytest.raises(FileExistsError):
        runner.freeze(protocol, STUDY / "exchange_calendar.json", bundle, tmp_path / "sdk")
    manifest = runner.collect(bundle, tmp_path / "sdk")
    assert all(r["accepted_attempt"] == 2 for r in manifest["records"])
    monkeypatch.setattr(provider, "query", lambda *a, **k: pytest.fail("offline audit called network"))
    report = runner.audit_bundle(bundle)
    assert report["query_failures"] == 0 and report["total_rows"] == 2
    assert not report["ready_for_returns_or_trading"]
    with pytest.raises(FileExistsError):
        runner.collect(bundle, tmp_path / "sdk")
    changed = copy.deepcopy(plan)
    changed["seed"] = "different"
    (bundle / "protocol.json").write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="changed"):
        runner.load_frozen(bundle)


def test_import_does_not_load_live_configuration_or_llm():
    code = """
import sys
from qtrade.data import research_cohort, research_baostock
assert 'qtrade.core.config' not in sys.modules
assert 'qtrade.core.logging' not in sys.modules
assert 'qtrade.data.loader' not in sys.modules
assert 'baostock' not in sys.modules
assert 'openai' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=10)


def test_failed_universe_never_locks_or_fetches_prices(tmp_path, monkeypatch, plan):
    runner = _runner()
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps(plan))
    monkeypatch.setattr(provider, "check_sdk", lambda path: None)

    def fail(*args, **kwargs):
        assert kwargs["kind"] == "universe"
        raise TimeoutError("mock timeout")

    monkeypatch.setattr(provider, "query", fail)
    bundle = tmp_path / "bundle"
    with pytest.raises(TimeoutError):
        runner.freeze(protocol, STUDY / "exchange_calendar.json", bundle, tmp_path / "sdk")
    assert (bundle / "failure.json").is_file()
    assert not (bundle / "cohort.json").exists() and not (bundle / "prices").exists()


def test_three_failed_stocks_stop_queries_but_keep_full_membership(tmp_path, monkeypatch, plan):
    runner = _runner()
    plan["sample_size"] = 5
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps(plan))
    monkeypatch.setattr(provider, "check_sdk", lambda path: None)
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    queried = []

    def fake(*args, **kwargs):
        if kwargs["kind"] == "universe":
            return json.dumps(_universe(plan)).encode()
        queried.append(kwargs["code"])
        raise TimeoutError("mock timeout")

    monkeypatch.setattr(provider, "query", fake)
    bundle = tmp_path / "bundle"
    runner.freeze(protocol, STUDY / "exchange_calendar.json", bundle, tmp_path / "sdk")
    runner.collect(bundle, tmp_path / "sdk")
    assert len(queried) == 6 and len(set(queried)) == 3
    report = runner.audit_bundle(bundle)
    assert report["selected_symbols"] == report["query_failures"] == 5
    assert report["total_rows"] == 0 and report["missing_stock_sessions"] == 1212 * 5


def test_coverage_inventory_retains_suspended_blanks_without_approving_them(tmp_path, monkeypatch, plan):
    runner = _runner()
    spec = importlib.util.spec_from_file_location("coverage_review", ROOT / "scripts/review_cohort_coverage.py")
    reviewer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reviewer)
    plan["sample_size"] = 1
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps(plan))
    monkeypatch.setattr(provider, "check_sdk", lambda path: None)
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)

    def fake(*args, **kwargs):
        if kwargs["kind"] == "universe":
            return json.dumps(_universe(plan)).encode()
        payload = _daily(plan, kwargs["code"])
        payload["rows"][0][7:9] = ["", ""]
        payload["rows"][0][10] = "0"
        return json.dumps(payload).encode()

    monkeypatch.setattr(provider, "query", fake)
    bundle = tmp_path / "bundle"
    runner.freeze(protocol, STUDY / "exchange_calendar.json", bundle, tmp_path / "sdk")
    runner.collect(bundle, tmp_path / "sdk")
    monkeypatch.setattr(provider, "query", lambda *a, **k: pytest.fail("review must be offline"))
    report = reviewer.review(bundle)
    assert report["response_received_symbols"] == 1
    assert report["archived_rows_without_duplicate_attempts"] == 1
    assert report["strictly_accepted_rows"] == report["strictly_accepted_symbols"] == 0
    assert report["blank_field_stock_sessions"] == 1
    assert report["actual_missing_stock_sessions"] == 1211
    assert report["blank_fields_columns"] == ["amount", "volume"]
    assert not report["ready_for_returns_or_trading"]
