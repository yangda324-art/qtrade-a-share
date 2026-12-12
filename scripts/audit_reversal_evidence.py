#!/usr/bin/env python3
"""Audit frozen raw evidence offline; --fetch explicitly creates a NEW evidence directory."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import time
from datetime import date
from pathlib import Path

import requests

from qtrade.backtest.reversal_research import validate_reversal_plan
from qtrade.data import research_evidence
from qtrade.data.research_snapshot import load_frozen_daily_bars, research_sessions


def collect(plan: dict, sessions, output: Path, input_hashes: dict[str, str]) -> dict:
    """One request per symbol, one worker; existing directories always refused."""
    if len(sessions) > 640 or not 1 <= len(plan["symbols"]) <= 30:
        raise ValueError("evidence collection exceeds one-request-per-symbol budget")
    output.mkdir(parents=False, exist_ok=False)
    start, end = date.fromisoformat(plan["data_start"]), date.fromisoformat(plan["periods"]["validation"]["end"])
    records, failures = [], 0
    with requests.Session() as session:
        source = research_evidence.TencentResearchSource(session=session)
        for symbol in plan["symbols"]:
            record = {"symbol": symbol}
            if failures >= 3:
                record["error"] = "not_attempted_after_three_consecutive_failures"
            else:
                try:
                    raw, meta = source.fetch(symbol, start, end)
                    record.update(meta, file=f"{symbol}.json.gz")
                    # Preserve the original response even when schema validation fails.
                    with (output / record["file"]).open("xb") as stream:
                        stream.write(gzip.compress(raw, mtime=0))
                    frame, events = research_evidence.parse_raw_evidence(raw, symbol=symbol, start=start, end=end)
                    record.update(rows=len(frame), action_hints=len(events))
                    failures = 0
                except (requests.RequestException, ValueError, KeyError, TypeError, OSError) as exc:
                    record["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
                    failures += 1
                time.sleep(.25)
            records.append(record)
            print(f"{len(records)}/{len(plan['symbols'])} {symbol}: {record.get('error', str(record.get('rows')) + ' rows')}", file=sys.stderr)
    manifest = {"schema": "raw_research_evidence_v1", "start": str(start), "end": str(end),
                "symbols": plan["symbols"], "input_sha256": input_hashes, "records": records,
                "retention": "Full public HTTP responses retained compressed; only scoped raw day rows are analyzed, never ancillary current quotes.",
                "price_status": "independent_public_source_not_exchange_certified"}
    with (output / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("research/short_term_reversal/plan.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--bundle", type=Path, required=True, help="Evidence directory; must NOT exist with --fetch")
    parser.add_argument("--fetch", action="store_true", help="Explicitly query public data and create a new evidence directory")
    args = parser.parse_args()
    root = args.plan.resolve().parent
    plan_bytes = args.plan.read_bytes()
    plan = json.loads(plan_bytes)
    validate_reversal_plan(plan)
    calendar_bytes = (root / "exchange_calendar.json").read_bytes()
    snapshot_bytes = (root / plan["data_snapshot"]).read_bytes()
    review_bytes = (root / "action_reviews.json").read_bytes()
    hashes = {"plan": hashlib.sha256(plan_bytes).hexdigest(), "calendar": hashlib.sha256(calendar_bytes).hexdigest(),
              "qfq_snapshot": hashlib.sha256(snapshot_bytes).hexdigest()}
    start, end = date.fromisoformat(plan["data_start"]), date.fromisoformat(plan["periods"]["validation"]["end"])
    sessions = research_sessions(json.loads(calendar_bytes), start=start, end=end)
    adjusted = load_frozen_daily_bars(cache_dir=args.cache_dir, snapshot=json.loads(snapshot_bytes),
                                     symbols=plan["symbols"], start=start, end=end)
    if args.fetch:
        manifest = collect(plan, sessions, args.bundle, hashes)
    else:
        manifest = json.loads((args.bundle / "manifest.json").read_text())
    if manifest["input_sha256"] != hashes:
        raise ValueError("evidence plan/calendar/qfq snapshot fingerprints changed")
    reviews = json.loads(review_bytes)
    if reviews["schema"] != "reviewed_corporate_actions_v1":
        raise ValueError("unknown action review schema")
    report = research_evidence.audit_research_evidence(
        plan=plan, manifest=manifest, bundle=args.bundle, adjusted=adjusted, sessions=sessions,
        reviews=reviews["events"],
    )
    report["reproducibility"] = {**hashes, "action_reviews": hashlib.sha256(review_bytes).hexdigest(),
                                 "manifest": hashlib.sha256((args.bundle / "manifest.json").read_bytes()).hexdigest(),
                                 "code": hashlib.sha256(Path(research_evidence.__file__).read_bytes()).hexdigest(),
                                 "runner": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    if report["symbols_with_errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
