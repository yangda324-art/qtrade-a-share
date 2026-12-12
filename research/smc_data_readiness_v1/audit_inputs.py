"""Offline SMC input inventory; no application, provider or LLM imports."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import shutil
import sqlite3
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "research/short_term_reversal_v2"
MAX_FILE = 64 * 1024**2


def no_network(event: str, args: tuple) -> None:
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise RuntimeError("This inventory is offline; network access is forbidden")


def digest(path: Path) -> str:
    if path.is_symlink() or path.stat().st_size > MAX_FILE:
        raise ValueError(f"Unsupported input: {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def protected_files() -> dict[str, str]:
    paths = [ROOT / "AGENTS.md", ROOT / "README.md", ROOT / "pyproject.toml"]
    for name in ("data", "logs", "config", "research", "src", "tests", "scripts"):
        paths.extend(p for p in (ROOT / name).rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts)
    if len(paths) > 10000 or sum(p.stat().st_size for p in paths) > 512 * 1024**2:
        raise ValueError("Inventory exceeds the file/byte budget")
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def read_json(path: Path) -> dict | list:
    if path.stat().st_size > MAX_FILE:
        raise ValueError("Oversized JSON")
    return json.loads(path.read_text())


def cohort_inventory() -> dict:
    import pyarrow.parquet as pq

    manifest = read_json(STUDY / "normalization_v1/manifest.json")
    records = manifest["records"]
    lock = read_json(STUDY / "bundle_2026-11-05_retry1/cohort.json")
    if not 1 <= len(records) <= 100:
        raise ValueError("Cohort exceeds budget")
    if [r["code"] for r in records] != [r["code"] for r in lock["selection"]["selected"]]:
        raise ValueError("Cohort selection differs from frozen lock")
    totals: Counter = Counter()
    per_symbol = []
    all_dates: set[str] = set()
    fields = None
    for record in records:
        if record["file"] != f"bars/{record['code']}.parquet":
            raise ValueError("Unexpected bar path")
        path = STUDY / "normalization_v1" / record["file"]
        if digest(path) != record["file_sha256"]:
            raise ValueError("Normalized bar fingerprint changed")
        pf = pq.ParquetFile(path)
        if not 1 <= pf.metadata.num_rows <= 1500:
            raise ValueError("Per-stock row budget exceeded")
        rows = pf.read(use_threads=False).to_pylist()
        current_fields = pf.schema_arrow.names
        if fields is not None and fields != current_fields:
            raise ValueError("Inconsistent bar schema")
        fields = current_fields
        dates = [r["session_date"] for r in rows]
        if dates != sorted(set(dates)) or len(rows) != record["rows"]:
            raise ValueError("Date order/count mismatch")
        if min(dates) < "2020-01-01" or max(dates) > "2024-12-31":
            raise ValueError("Research range changed")
        for row in rows:
            if row["vendor_code"] != record["code"] or row["adjustflag"] != "3":
                raise ValueError("Bar identity/adjustment mismatch")
            prices = [row[k] for k in ("open", "high", "low", "close", "preclose")]
            if not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in prices):
                raise ValueError("Invalid OHLC/reference")
            if not row["low"] <= min(row["open"], row["close"]) <= max(row["open"], row["close"]) <= row["high"]:
                raise ValueError("Inconsistent OHLC bounds")
            if row["vendor_trade_status"] not in {"0", "1"} or row["vendor_is_st"] not in {"0", "1"}:
                raise ValueError("Invalid vendor status")
            unknown = row["volume"] is None or row["amount"] is None
            if (unknown or row["vendor_trade_status"] == "0") and not row["observed_activity_blocked"]:
                raise ValueError("Unsafe activity flag")
            totals["rows"] += 1
            totals["suspended_rows"] += row["vendor_trade_status"] == "0"
            totals["st_rows"] += row["vendor_is_st"] == "1"
            totals["unknown_activity_rows"] += unknown
            totals["activity_blocked_rows"] += row["observed_activity_blocked"]
        if totals["rows"] > 150000:
            raise ValueError("Total row budget exceeded")
        all_dates.update(dates)
        per_symbol.append({"code": record["code"], "rows": len(rows), "first": dates[0],
                           "last": dates[-1], "sha256": record["file_sha256"]})
    if totals["rows"] != manifest["total_rows"]:
        raise ValueError("Total differs from manifest")
    calendar = read_json(STUDY / "exchange_calendar.json")
    sessions = sum(y["session_count"] for y in calendar["years"].values())
    if len(all_dates) != sessions or sessions != lock["sessions"]:
        raise ValueError("Calendar/session count mismatch")
    return {"symbols": len(records), **totals, "unique_sessions": len(all_dates),
            "first": min(all_dates), "last": max(all_dates), "fields": fields,
            "missing_stock_sessions": len(records) * sessions - totals["rows"],
            "frozen_strata": lock["selection"]["quotas"], "records": per_symbol,
            "calendar_note": "Count checked, calendar notices not independently re-verified",
            "certified_point_in_time": False}


def event_inventory() -> dict:
    audit = read_json(STUDY / "accounting_run_v2/event_audit.json")
    inputs = {"bars": "normalization_v1/manifest.json",
              "actions": "actions_2026-11-06_retry1/manifest.json",
              "dividends": "dividends_2026-11-06_retry1/manifest.json",
              "review": "action_review_v1.json", "resolution": "action_resolution_v1.json"}
    for key, name in inputs.items():
        if digest(STUDY / name) != audit["input_sha256"][key]:
            raise ValueError("Prior event audit input fingerprint changed")
    events = read_json(STUDY / "accounting_run_v2/resolved_events.json")
    if len(events) != audit["event_count"] or audit["blockers"]:
        raise ValueError("Prior event audit is blocked or has different event count")
    return {"events": len(events), "fields": sorted({k for e in events for k in e}),
            "duplicate_groups_resolved": len(audit["duplicates"]),
            "reference_exceptions_reviewed": len(audit["reference_resolutions"]),
            "activity_anomalies_preserved": len(audit["anomalies"]),
            "delisted_symbols": len(audit["delistings"]),
            "missing_cash_pay_dates": sum(e["cash_per_share_before_tax"] > 0 and not e["cash_pay_date"] for e in events),
            "missing_share_listing_dates": sum(e["share_multiplier"] > 1 and not e["bonus_listing_date"] for e in events),
            "prior_audit_input_hashes_match": True,
            "event_source_reconciliation_rerun": False,
            "primary_verified_all_events": audit["primary_verified_all_events"],
            "terminal_recoveries_verified": audit["terminal_recoveries_verified"]}


def cache_inventory() -> list[dict]:
    import pyarrow.parquet as pq

    paths = sorted((ROOT / "data/cache/bars").rglob("*.parquet"))
    if len(paths) > 100:
        raise ValueError("Cache inventory exceeds file budget")
    result = []
    for path in paths:
        pf = pq.ParquetFile(path)
        if pf.metadata.num_rows > 20000:
            raise ValueError("Cache inventory exceeds per-file row budget")
        # Dates/schema only: do not inspect reserved-period prices or model outputs.
        dates = pf.read(columns=["date"], use_threads=False).column("date").to_pylist()
        rel = path.relative_to(ROOT / "data/cache/bars")
        result.append({"path": str(path.relative_to(ROOT)), "symbol": rel.parts[0],
                       "period": rel.parts[1] if len(rel.parts) == 3 else "daily_legacy",
                       "adjust": path.stem, "rows": len(dates),
                       "first": str(min(dates)) if dates else None,
                       "last": str(max(dates)) if dates else None,
                       "duplicate_dates": len(dates) - len(set(dates)),
                       "dates_in_2020_2024": sum("2020-01-01" <= str(d)[:10] <= "2024-12-31" for d in dates),
                       "columns": pf.schema_arrow.names, "sha256": digest(path)})
    return result


def database_schema() -> dict:
    source = ROOT / "data/qtrade.sqlite"
    if not source.exists():
        return {"status": "absent"}
    paths = [p for p in (source, Path(str(source) + "-wal"), Path(str(source) + "-shm")) if p.exists()]
    before = {p.name: digest(p) for p in paths}
    with tempfile.TemporaryDirectory(prefix="qtrade-smc-schema-") as temp:
        # The original SQLite connection is never opened, even read-only WAL can touch SHM.
        for path in paths:
            shutil.copyfile(path, Path(temp) / path.name)
        if {p.name: digest(p) for p in paths} != before:
            raise ValueError("Database changed during copy; retry while application is idle")
        for path in paths:
            if digest(Path(temp) / path.name) != before[path.name]:
                raise ValueError("Database copy differs from stable source")
        copy = Path(temp) / source.name
        with sqlite3.connect(copy.as_uri() + "?mode=ro", uri=True, timeout=1) as conn:
            conn.execute("PRAGMA query_only=ON")
            rows = conn.execute("SELECT name, sql FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
    return {"status": "schema_only_from_verified_temporary_copy",
            "tables": [{"name": name, "sql": sql} for name, sql in rows],
            "source_hashes": before, "account_order_and_llm_rows_read": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New JSON file; never overwritten")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or not output.parent.is_dir():
        raise ValueError("Output must be a new file in an existing directory")
    started = time.monotonic()
    sys.addaudithook(no_network)
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_FILE, MAX_FILE))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    import pyarrow as pa
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    before = protected_files()
    report = {"schema": "smc_input_inventory_v1", "created_at": datetime.now(timezone.utc).isoformat(),
              "scope": "Local inventory plus reused audit evidence; not strategy readiness certification",
              "cohort": cohort_inventory(), "events": event_inventory(),
              "cache": cache_inventory(), "database": database_schema(),
              "versions": {name: version(name) for name in ("akshare", "pyarrow")},
              "network_requests": 0, "llm_calls": 0, "strategy_runs": 0}
    after = protected_files()
    if before != after:
        raise ValueError("Protected files changed during audit; no successful report written")
    report["protection"] = {"files_checked": len(before), "all_unchanged": True,
                             "input_hashes": {k: v for k, v in before.items()
                                              if k.startswith("research/short_term_reversal_v2/") and k.endswith(".json") and "/bars/" not in k and ("manifest" in k or "calendar" in k or "cohort.json" in k or "event_audit.json" in k)}}
    report["measurement"] = {"workers": 1, "seconds": round(time.monotonic() - started, 3),
                              "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024), 3)}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=True)
        stream.write("\n")
    print(json.dumps({"output": str(output), "cohort_symbols": report["cohort"]["symbols"],
                      "rows": report["cohort"]["rows"], "cache_files": len(report["cache"]),
                      "protection": report["protection"]["all_unchanged"], **report["measurement"]}))


if __name__ == "__main__":
    main()
