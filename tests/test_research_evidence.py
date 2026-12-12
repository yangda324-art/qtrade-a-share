"""Raw evidence must never silently become a verified execution feed."""
from __future__ import annotations

import gzip
import hashlib
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qtrade.data.research_evidence import (
    MAX_BYTES,
    TencentResearchSource,
    adjustment_segments,
    audit_research_evidence,
    parse_raw_evidence,
    read_response,
    reviewed_action_checks,
)

SYMBOL = "000001.SZ"
START, END = date(2024, 1, 2), date(2024, 1, 4)


def _payload(rows=None, key="day"):
    rows = rows if rows is not None else [
        ["2024-01-02", "10", "10.2", "10.3", "9.9", "100", {}],
        ["2024-01-03", "10.1", "10.2", "10.3", "10", "100", {}],
        ["2024-01-04", "10.1", "10.2", "10.3", "10", "100", {}],
    ]
    return json.dumps({"code": 0, "data": {"sz000001": {key: rows}}}).encode()


def test_raw_rows_only_and_no_unknown_event_defaults():
    rows = json.loads(_payload())["data"]["sz000001"]["day"]
    rows[1][6] = {"cqr": "2024-01-03", "fh_sh": "25.2", "FHcontent": "10转8股, 10派25.2元"}
    # Out-of-scope prices must not enter computations, even if invalid.
    rows.append(["2025-07-01", None, None, None, None, None, {}])
    frame, events = parse_raw_evidence(_payload(rows), symbol=SYMBOL, start=START, end=END)
    assert len(frame) == 3
    assert frame.volume.eq(10000).all()
    assert frame.adjust.eq("none").all()
    assert events[0]["provider_cash_per_share"] == 2.52
    assert events[0]["share_multiplier"] is None
    assert events[0]["reference_cash_per_share"] is None
    assert events[0]["announcement_date"] is None


@pytest.mark.parametrize("kind", ["adjusted", "duplicate", "infinite", "wrong_event_date", "missing_metadata"])
def test_bad_or_ambiguous_response_rejected(kind):
    rows = json.loads(_payload())["data"]["sz000001"]["day"]
    key = "day"
    if kind == "adjusted":
        key = "qfqday"
    elif kind == "duplicate":
        rows.append(rows[-1])
    elif kind == "infinite":
        rows[0][1] = "inf"
    elif kind == "wrong_event_date":
        rows[0][6] = {"cqr": "2024-01-03", "fh_sh": "1"}
    else:
        rows[0] = rows[0][:6]
    with pytest.raises(ValueError):
        parse_raw_evidence(_payload(rows, key), symbol=SYMBOL, start=START, end=END)


def _archive(tmp_path, raw):
    record = {"symbol": SYMBOL, "file": SYMBOL + ".json.gz", "response_sha256": hashlib.sha256(raw).hexdigest()}
    (tmp_path / record["file"]).write_bytes(gzip.compress(raw))
    return record


def test_archive_fingerprint_and_bounded_decompression(tmp_path):
    raw = _payload()
    record = _archive(tmp_path, raw)
    assert read_response(tmp_path, record) == raw
    record["response_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="fingerprint"):
        read_response(tmp_path, record)
    record = _archive(tmp_path, b"x" * (MAX_BYTES + 1))
    with pytest.raises(ValueError, match="oversized"):
        read_response(tmp_path, record)
    record["file"] = "../other.json.gz"
    with pytest.raises(ValueError, match="filename"):
        read_response(tmp_path, record)


def test_cash_and_split_checks_distinguish_distribution_from_reference_cash():
    dates = pd.bdate_range("2024-01-02", periods=12)
    raw = pd.DataFrame({"date": dates, "close": np.arange(100., 112.)})
    for c, offset in (("open", -.2), ("high", .4), ("low", -.4)):
        raw[c] = raw.close + offset
    qfq = raw.copy()
    columns = ["open", "close", "high", "low"]
    qfq.loc[:5, columns] = raw.loc[:5, columns] * .5 - 2.
    qfq.loc[6:, columns] = raw.loc[6:, columns] * .9 - .74
    day = str(dates[6].date())
    events = [{"ex_date": day, "provider_cash_per_share": 2.60}]
    segments = adjustment_segments(raw, qfq, events)
    review = {"symbol": SYMBOL, "ex_date": day, "announcement_date": "2024-01-02",
              "cash_per_share": 2.60, "reference_cash_per_share": 2.52, "share_multiplier": 1.8,
              "source": "https://example.test/issuer-announcement"}
    check = reviewed_action_checks(events, segments, [review], symbol=SYMBOL)[0]
    assert check["provider_cash_matches"]
    assert check["implied_share_multiplier"] == pytest.approx(1.8)
    assert check["implied_reference_cash"] == pytest.approx(2.52)
    assert check["mapping_check"] == "compatible_not_verified"
    qfq.loc[1, "high"] += 1
    assert adjustment_segments(raw, qfq, events)[0]["status"] == "review_required"


def test_complete_raw_coverage_does_not_imply_execution_readiness(tmp_path):
    raw = _payload()
    record = _archive(tmp_path, raw)
    frame, _ = parse_raw_evidence(raw, symbol=SYMBOL, start=START, end=END)
    plan = {"symbols": [SYMBOL], "data_start": str(START), "periods": {"validation": {"end": str(END)}}}
    manifest = {"schema": "raw_research_evidence_v1", "start": str(START), "end": str(END),
                "symbols": [SYMBOL], "records": [record]}
    kwargs = dict(plan=plan, manifest=manifest, bundle=tmp_path, adjusted={SYMBOL: frame},
                  sessions=pd.bdate_range(START, END), reviews=[])
    result = audit_research_evidence(**kwargs)
    assert result["symbols_with_errors"] == 0
    assert result["raw_rows"] == 3
    assert not result["reserved_test_evaluated"]
    assert result["status"] == "research_only_not_execution_ready"
    assert "exchange_reference_and_limit_prices_missing" in result["blocks"]
    assert result["records"][0]["historical_st_status"] == "unknown"
    record["response_sha256"] = "0" * 64
    assert audit_research_evidence(**kwargs)["symbols_with_errors"] == 1


def test_network_adapter_has_timeout_size_bound_and_no_retry():
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, **kwargs):
            yield b"x" * (MAX_BYTES + 1)

    class Session:
        calls = 0

        def get(self, url, **kwargs):
            self.calls += 1
            assert kwargs["timeout"] == (4, 12)
            assert kwargs["stream"] is True
            return Response()

    session = Session()
    with pytest.raises(ValueError, match="budget"):
        TencentResearchSource(session).fetch(SYMBOL, START, END)
    assert session.calls == 1


def test_collect_refuses_existing_directory_before_network(tmp_path):
    import runpy

    script = Path(__file__).resolve().parents[1] / "scripts/audit_reversal_evidence.py"
    collect = runpy.run_path(str(script))["collect"]
    with pytest.raises(FileExistsError):
        collect({"symbols": [SYMBOL]}, pd.bdate_range(START, END), tmp_path, {})


def test_offline_runner_uses_frozen_temp_evidence_without_writing(tmp_path):
    from qtrade.data.research_audit import audit_daily_cache
    from qtrade.data.research_snapshot import research_sessions

    root = Path(__file__).resolve().parents[1]
    study = root / "research/short_term_reversal"
    plan = json.loads((study / "plan.json").read_bytes())
    plan["symbols"] = plan["symbols"][:5]
    plan["data_start"], plan["data_end"] = "2024-01-01", "2024-03-31"
    plan["periods"] = {
        "train": {"start": "2024-01-01", "end": "2024-01-31"},
        "validation": {"start": "2024-02-01", "end": "2024-02-29"},
        "reserved_test": {"start": "2024-03-01", "end": "2024-03-31"},
    }
    calendar_bytes = (study / "exchange_calendar.json").read_bytes()
    sessions = research_sessions(json.loads(calendar_bytes), start=date(2024, 1, 1), end=date(2024, 3, 31))
    bundle = tmp_path / "evidence"
    bundle.mkdir()
    records = []
    for symbol in plan["symbols"]:
        rows = [[str(d.date()), "10", "10.2", "10.3", "9.9", "100", {}] for d in sessions]
        provider_symbol = symbol[-2:].lower() + symbol[:6]
        raw = json.dumps({"code": 0, "data": {provider_symbol: {"day": rows}}}).encode()
        frame, _ = parse_raw_evidence(raw, symbol=symbol, start=date(2024, 1, 1), end=date(2024, 3, 31))
        frame["adjust"] = "qfq"
        directory = tmp_path / "bars" / symbol / "daily"
        directory.mkdir(parents=True)
        frame.to_parquet(directory / "qfq.parquet", index=False)
        filename = f"{symbol}.json.gz"
        (bundle / filename).write_bytes(gzip.compress(raw))
        records.append({"symbol": symbol, "file": filename, "response_sha256": hashlib.sha256(raw).hexdigest()})
    snapshot = audit_daily_cache(cache_dir=tmp_path, symbols=plan["symbols"], start=date(2024, 1, 1), end=date(2024, 3, 31))
    contents = {"plan": json.dumps(plan).encode(), "calendar": calendar_bytes,
                "qfq_snapshot": json.dumps(snapshot).encode()}
    for name, key in (("plan.json", "plan"), ("exchange_calendar.json", "calendar"), (plan["data_snapshot"], "qfq_snapshot")):
        (tmp_path / name).write_bytes(contents[key])
    (tmp_path / "action_reviews.json").write_text(json.dumps({"schema": "reviewed_corporate_actions_v1", "events": []}))
    manifest = {"schema": "raw_research_evidence_v1", "symbols": plan["symbols"],
                "start": "2024-01-01", "end": "2024-02-29", "records": records,
                "input_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in contents.items()}}
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.rglob("*") if p.is_file()}
    result = subprocess.run([
        sys.executable, str(root / "scripts/audit_reversal_evidence.py"),
        "--plan", str(tmp_path / "plan.json"), "--cache-dir", str(tmp_path), "--bundle", str(bundle),
    ], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["symbols_with_errors"] == 0
    assert report["raw_rows"] == int((sessions <= "2024-02-29").sum()) * 5
    assert not report["reserved_test_evaluated"]
    after = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.rglob("*") if p.is_file()}
    assert before == after
