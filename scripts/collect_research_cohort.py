#!/usr/bin/env python3
"""Freeze a historical sample, then collect raw daily evidence. No trading/LLM calls.

freeze/fetch require --allow-network and an explicitly supplied pinned SDK wheel.
audit is offline. All writes are exclusive: existing evidence is never overwritten.
"""
from __future__ import annotations

import argparse
import gzip
import json
import resource
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from qtrade.data import research_baostock, research_cohort, research_snapshot
from qtrade.data.research_cohort import (
    audit_daily,
    read_archive,
    select_cohort,
    sha256,
    validate_protocol,
)


def write_new(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def archive(path: Path, raw: bytes) -> str:
    if len(raw) > research_baostock.MAX_BYTES:
        raise ValueError("response too large")
    with path.open("xb") as stream:
        stream.write(gzip.compress(raw, mtime=0))
    return sha256(raw)


def code_hashes() -> dict[str, str]:
    return {key: sha256(Path(path).read_bytes()) for key, path in {
        "runner": __file__, "adapter": research_baostock.__file__,
        "selection_audit": research_cohort.__file__, "calendar": research_snapshot.__file__,
    }.items()}


def session_set(plan: dict, calendar: dict) -> set[str]:
    sessions = research_snapshot.research_sessions(
        calendar, start=date.fromisoformat(plan["start"]), end=date.fromisoformat(plan["end"]),
    )
    if len(sessions) * plan["sample_size"] > plan["budget"]["max_total_rows"]:
        raise ValueError("calendar/sample exceeds total row budget")
    return set(sessions.strftime("%Y-%m-%d"))


def freeze(protocol: Path, calendar: Path, bundle: Path, sdk: Path) -> dict:
    """Record protocol before requesting membership, and membership before prices."""
    plan_raw, calendar_raw = protocol.read_bytes(), calendar.read_bytes()
    plan = json.loads(plan_raw)
    validate_protocol(plan)
    sessions = session_set(plan, json.loads(calendar_raw))
    research_baostock.check_sdk(sdk)
    bundle.mkdir(parents=False, exist_ok=False)
    for name, raw in (("protocol.json", plan_raw), ("calendar.json", calendar_raw)):
        with (bundle / name).open("xb") as stream:
            stream.write(raw)
    before = datetime.now(timezone.utc).isoformat()
    write_new(bundle / "request.json", {"requested_at": before, "code_sha256": code_hashes(),
                                      "protocol_sha256": sha256(plan_raw), "calendar_sha256": sha256(calendar_raw)})
    try:
        raw = research_baostock.query(sdk, kind="universe", start=plan["universe_date"], end=plan["universe_date"])
    except (ValueError, OSError) as exc:
        write_new(bundle / "failure.json", {"stage": "universe", "error": str(exc),
                                          "failed_at": datetime.now(timezone.utc).isoformat()})
        raise
    digest = archive(bundle / "universe.json.gz", raw)
    selection = select_cohort(json.loads(raw), plan)
    lock = {"schema": "frozen_research_cohort_v1", "frozen_at": datetime.now(timezone.utc).isoformat(),
            "protocol_sha256": sha256(plan_raw), "calendar_sha256": sha256(calendar_raw),
            "universe_sha256": digest, "sdk_sha256": research_baostock.SDK_SHA256,
            "sdk_url": research_baostock.SDK_URL, "code_sha256": code_hashes(),
            "sessions": len(sessions), "selection": selection}
    write_new(bundle / "cohort.json", lock)
    return lock


def load_frozen(bundle: Path) -> tuple[dict, dict, set[str]]:
    lock = json.loads((bundle / "cohort.json").read_bytes())
    if lock["schema"] != "frozen_research_cohort_v1" or lock["sdk_sha256"] != research_baostock.SDK_SHA256:
        raise ValueError("unsupported frozen evidence/SDK")
    plan_raw, calendar_raw = (bundle / "protocol.json").read_bytes(), (bundle / "calendar.json").read_bytes()
    if sha256(plan_raw) != lock["protocol_sha256"] or sha256(calendar_raw) != lock["calendar_sha256"]:
        raise ValueError("frozen protocol/calendar changed")
    if lock["code_sha256"] != code_hashes():
        raise ValueError("collector code changed; use the recorded code revision, do not silently revise evidence")
    plan = json.loads(plan_raw)
    universe = read_archive(bundle / "universe.json.gz", lock["universe_sha256"])
    if select_cohort(universe, plan) != lock["selection"]:
        raise ValueError("frozen sample changed")
    sessions = session_set(plan, json.loads(calendar_raw))
    if len(sessions) != lock["sessions"]:
        raise ValueError("session count changed")
    return plan, lock, sessions


def collect(bundle: Path, sdk: Path) -> dict:
    plan, lock, sessions = load_frozen(bundle)
    research_baostock.check_sdk(sdk)
    output = bundle / "prices"
    output.mkdir(exist_ok=False)
    started, failures, records = time.monotonic(), 0, []
    for member in lock["selection"]["selected"]:
        code = member["code"]
        record: dict[str, Any] = {"code": code, "attempts": []}
        if failures >= 3 or time.monotonic() - started > 1200 - 35:
            record["error"] = "not_attempted_after_failure_or_time_budget"
        else:
            for attempt in range(1, 3):
                entry: dict[str, Any] = {"number": attempt}
                if time.monotonic() - started > 1200 - 35:
                    entry["error"] = "batch_time_budget_exhausted"
                    record["attempts"].append(entry)
                    break
                try:
                    raw = research_baostock.query(sdk, kind="daily", start=plan["start"], end=plan["end"], code=code)
                    filename = f"{code}.{attempt}.json.gz"
                    entry["sha256"] = archive(output / filename, raw)
                    entry["file"] = filename
                    entry["audit"] = audit_daily(json.loads(raw), code=code, plan=plan, sessions=sessions)
                except (ValueError, OSError, KeyError, TypeError) as exc:
                    entry["error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
                record["attempts"].append(entry)
                write_new(output / f"{code}.{attempt}.meta.json", entry)
                time.sleep(.3)
                if "error" not in entry:
                    record["accepted_attempt"] = attempt
                    break
            if "accepted_attempt" in record:
                failures = 0
            else:
                failures += 1
                record["error"] = "no_valid_response"
        write_new(output / f"{code}.record.json", record)
        records.append(record)
        status = record.get("error", record["attempts"][-1].get("audit", {}).get("status") if record["attempts"] else "skipped")
        print(f"{len(records)}/{plan['sample_size']} {code}: {status}", flush=True)
    divisor = 1024 ** 2 if sys.platform == "darwin" else 1024
    manifest = {"schema": "research_cohort_collection_v1", "cohort_sha256": sha256((bundle / "cohort.json").read_bytes()),
                "completed_at": datetime.now(timezone.utc).isoformat(), "records": records,
                "measurement": {"seconds": round(time.monotonic() - started, 3),
                                "parent_peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor, 3),
                                "child_peak_rss_mib": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / divisor, 3)},
                "evidence_type": "SDK fields and rows, not original TCP bytes; vendor-reported history only"}
    write_new(bundle / "manifest.json", manifest)
    return manifest


def audit_bundle(bundle: Path) -> dict:
    plan, lock, sessions = load_frozen(bundle)
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    if (manifest["schema"] != "research_cohort_collection_v1"
            or manifest["cohort_sha256"] != sha256((bundle / "cohort.json").read_bytes())
            or [r["code"] for r in manifest["records"]] != [r["code"] for r in lock["selection"]["selected"]]):
        raise ValueError("collection membership/fingerprint mismatch")
    records, total = [], 0
    for record in manifest["records"]:
        code = record["code"]
        accepted = None
        for number, attempt in enumerate(record["attempts"], 1):
            if number > 2 or attempt["number"] != number:
                raise ValueError("invalid attempt sequence")
            if "file" in attempt:
                if attempt["file"] != f"{code}.{number}.json.gz":
                    raise ValueError("unexpected response path")
                payload = read_archive(bundle / "prices" / attempt["file"], attempt["sha256"])
                if datetime.fromisoformat(payload["fetched_at"]) < datetime.fromisoformat(lock["frozen_at"]):
                    raise ValueError("price fetched before sample was frozen")
                if "error" not in attempt:
                    checks = audit_daily(payload, code=code, plan=plan, sessions=sessions)
                    if checks != attempt["audit"]:
                        raise ValueError("daily audit changed")
                    if number == record.get("accepted_attempt"):
                        accepted = checks
        if accepted is None:
            records.append({"code": code, "status": "query_failed", "rows": 0})
        else:
            total += accepted["rows"]
            records.append({"code": code, **accepted})
    if total > plan["budget"]["max_total_rows"]:
        raise ValueError("total row budget exceeded")
    return {"schema": "research_cohort_audit_v1", "cohort_sha256": manifest["cohort_sha256"],
            "manifest_sha256": sha256((bundle / "manifest.json").read_bytes()),
            "selected_symbols": len(records), "sessions": len(sessions), "total_rows": total,
            "query_failures": sum(r["status"] == "query_failed" for r in records),
            "empty_symbols": sum(r["status"] == "empty_needs_review" for r in records),
            "full_window_symbols": sum(r.get("full_window", False) for r in records),
            "missing_stock_sessions": sum(len(r.get("missing_sessions", sessions)) for r in records),
            "suspended_stock_sessions": sum(len(r.get("suspended_sessions", [])) for r in records),
            "st_stock_sessions": sum(len(r.get("st_sessions", [])) for r in records),
            "ready_for_returns_or_trading": False, "records": records}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "fetch", "audit"))
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=Path("research/short_term_reversal_v2/protocol.json"))
    parser.add_argument("--calendar", type=Path, default=Path("research/short_term_reversal_v2/exchange_calendar.json"))
    parser.add_argument("--sdk-wheel", type=Path)
    parser.add_argument("--allow-network", action="store_true")
    args = parser.parse_args()
    if args.action != "audit" and (not args.allow_network or args.sdk_wheel is None):
        parser.error("freeze/fetch require explicit --allow-network and --sdk-wheel")
    if args.action == "freeze":
        result = freeze(args.protocol, args.calendar, args.bundle, args.sdk_wheel)
        print(json.dumps({"frozen": len(result["selection"]["selected"]), "quotas": result["selection"]["quotas"]}))
    else:
        if args.action == "fetch":
            collect(args.bundle, args.sdk_wheel)
        result = audit_bundle(args.bundle)
        if args.action == "fetch":
            write_new(args.bundle / "audit.json", result)
        print(json.dumps({k: v for k, v in result.items() if k != "records"}, indent=2))
        if result["query_failures"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
