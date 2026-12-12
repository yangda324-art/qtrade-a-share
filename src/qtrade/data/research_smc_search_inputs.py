"""Read-only, end-bounded views of the existing audited 100-stock cohort."""
from __future__ import annotations

import json
from pathlib import Path

from qtrade.data.research_smc_inputs import SOURCES, STUDY, file_hash
from qtrade.data.research_smc_probe import sessions as calendar_sessions

EVENT_AUDIT = "research/smc_confirmation_v2/run_01/event_audit.json"


def load_prefix(root: Path, protocol: dict, stage: str) -> tuple:
    """Pass only past/current rows to scanning and accounting; never reselect stocks.

    Full archived event/calendar/benchmark JSON is parsed, then date-filtered.
    Parquet filters bound stock rows returned to the research engine. This is a
    causal evaluation boundary, not a claim that the old data was never viewed.
    """
    import pandas as pd
    import pyarrow.parquet as pq

    if stage not in protocol["periods"]:
        raise ValueError("Unregistered research window")
    start, end = protocol["periods"][stage]
    if not "2020-01-02" <= start <= end <= "2024-12-31":
        raise ValueError("Research window outside existing cohort")
    for key, path in SOURCES.items():
        if file_hash(root / path) != protocol["input_sha256"][key]:
            raise ValueError(f"Input changed: {key}")
    if file_hash(root / EVENT_AUDIT) != protocol["event_audit_sha256"]:
        raise ValueError("Reviewed event audit changed")
    audit = json.loads((root / EVENT_AUDIT).read_bytes())
    if audit["blockers"] or any(protocol["input_sha256"][k] != h for k, h in audit["input_sha256"].items()):
        raise ValueError("Unaudited/drifted historical events")
    days = calendar_sessions(json.loads((root / SOURCES["calendar"]).read_bytes()))
    if start not in days or end not in days:
        raise ValueError("Split boundary is not a covered exchange session")
    records = json.loads((root / SOURCES["bars"]).read_bytes())["records"]
    if ([{"code": r["code"], "sha256": r["file_sha256"]} for r in records] != protocol["selected"]
            or len(records) != 100):
        raise ValueError("Fixed cohort changed")
    frames, count = {}, 0
    for record in records:
        code = record["code"]
        if record["file"] != f"bars/{code}.parquet":
            raise ValueError("Unexpected bar path")
        path = root / STUDY / "normalization_v1" / record["file"]
        if file_hash(path) != record["file_sha256"]:
            raise ValueError("Bar fingerprint mismatch")
        if not 1 <= record["rows"] <= 1500 or pq.ParquetFile(path).metadata.num_rows != record["rows"]:
            raise ValueError("Bar row budget/count mismatch")
        table = pq.read_table(path, filters=[("session_date", ">=", "2020-01-02"),
                                             ("session_date", "<=", end)], use_threads=False)
        frame: pd.DataFrame = table.to_pandas(use_threads=False)
        count += len(frame)
        if (count > 150000 or not 1 <= len(frame) <= 1500 or set(frame.vendor_code) != {code}
                or set(frame.adjustflag) != {"3"} or frame.session_date.duplicated().any()
                or not frame.session_date.is_monotonic_increasing
                or not frame.session_date.between("2020-01-02", end).all()
                or not set(frame.session_date) <= set(days)):
            raise ValueError("Invalid/unbounded historical stock rows")
        frames[code] = frame
    # Retain already-recorded claims even when payment/listing falls after end.
    events = [e for e in json.loads((root / SOURCES["events"]).read_bytes()) if e["record_date"] <= end]
    if any(e["code"] not in frames for e in events):
        raise ValueError("Event outside cohort")
    benchmark = json.loads((root / SOURCES["benchmarks"]).read_bytes())
    if benchmark["review_sha256"] != protocol["input_sha256"]["benchmark_review"]:
        raise ValueError("Benchmark evidence changed")
    series = [r for r in benchmark["series"]["sh000300"] if r["date"] <= end]
    delistings = {c: d for c, d in audit["delistings"].items() if d <= end}
    return frames, events, delistings, days, series
