#!/usr/bin/env python3
"""Build a NEW research-only dataset from frozen archives; strictly offline."""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qtrade.data import research_normalization
from qtrade.data.research_cohort import read_archive, sha256
from qtrade.data.research_normalization import (
    normalize_daily,
    review_listing_end,
    validate_delisting_review,
)

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("frozen_collector", ROOT / "scripts/collect_research_cohort.py")
collector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)


def consistent_archives(bundle: Path, record: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Latest archived response is allowed only if all retries agree on data."""
    previous, chosen, payload = None, None, None
    for attempt in record["attempts"]:
        if "file" not in attempt:
            continue
        if attempt["file"] != f"{record['code']}.{attempt['number']}.json.gz":
            raise ValueError("unexpected response path")
        payload = read_archive(bundle / "prices" / attempt["file"], attempt["sha256"])
        comparable = {k: v for k, v in payload.items() if k != "fetched_at"}
        if previous is not None and comparable != previous:
            raise ValueError(f"conflicting archived retries: {record['code']}")
        previous, chosen = comparable, attempt
    if chosen is None:
        raise ValueError(f"missing archived response: {record['code']}")
    return payload, chosen


def normalize_bundle(bundle: Path, output: Path, notice_path: Path) -> dict[str, Any]:
    """Validate frozen evidence and write per-symbol Parquet without overwrites."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output must be a new directory: {output}")
    if output.resolve().is_relative_to(bundle.resolve()):
        raise ValueError("output must be outside the frozen bundle")
    started = time.monotonic()
    plan, lock, sessions = collector.load_frozen(bundle)
    strict = collector.audit_bundle(bundle)
    manifest_raw = (bundle / "manifest.json").read_bytes()
    manifest = json.loads(manifest_raw)
    notices_raw = notice_path.read_bytes()
    notices = json.loads(notices_raw)
    events = validate_delisting_review(notices, {r["code"] for r in manifest["records"]})
    output.mkdir(parents=False, exist_ok=False)
    (output / "bars").mkdir()
    with (output / "delisting_review.json").open("xb") as stream:
        stream.write(notices_raw)
    records = []
    try:
        for record in manifest["records"]:
            payload, attempt = consistent_archives(bundle, record)
            frame, summary = normalize_daily(payload, code=record["code"], plan=plan, sessions=sessions)
            summary["listing_end_review"] = review_listing_end(frame, summary, events.get(record["code"]))
            filename = f"bars/{record['code']}.parquet"
            with (output / filename).open("xb") as stream:
                frame.to_parquet(stream, engine="pyarrow", index=False, compression="zstd")
            records.append({**summary, "file": filename,
                            "file_sha256": sha256((output / filename).read_bytes()),
                            "source_file": attempt["file"], "source_sha256": attempt["sha256"],
                            "source_fetched_at": payload["fetched_at"]})
        if sum(r["rows"] for r in records) > plan["budget"]["max_total_rows"]:
            raise ValueError("total row budget exceeded")
        if (bundle / "manifest.json").read_bytes() != manifest_raw:
            raise ValueError("source manifest changed during normalization")
        collector.load_frozen(bundle)
        conflicts = sum(len(r["quality_issues"]) + len(r["listing_end_review"]["conflicts"]) for r in records)
        unexplained = sum(len(r["listing_end_review"]["unexplained_missing_sessions"]) for r in records)
        divisor = 1024 ** 2 if sys.platform == "darwin" else 1024
        result = {
            "schema": "historical_cohort_normalization_v1",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "normalized_with_review_items" if conflicts or unexplained else "normalized",
            "source_bundle": str(bundle.resolve()), "source_manifest_sha256": sha256(manifest_raw),
            "cohort_sha256": manifest["cohort_sha256"], "notices_sha256": sha256(notices_raw),
            "code_sha256": {"normalizer": sha256(Path(research_normalization.__file__).read_bytes()),
                            "runner": sha256(Path(__file__).read_bytes())},
            "versions": {k: importlib.metadata.version(k) for k in ("pandas", "pyarrow")},
            "historical_data_only": True, "source": "baostock_vendor_history",
            "adjustment": "none (vendor adjustflag=3)",
            "date_semantics": "Unchanged YYYY-MM-DD exchange session labels in Asia/Shanghai; not timestamps",
            "nullable_policy": "Empty volume/amount on vendor-suspended rows only -> null, never zero",
            "activity_flag_semantics": "observed_activity_blocked=False is NOT permission to trade",
            "notice_policy": "Retrospective audit only; not joined into bars, features or selection",
            "selected_symbols": len(lock["selection"]["selected"]), "normalized_symbols": len(records),
            "total_rows": sum(r["rows"] for r in records),
            "strict_original_accepted_symbols": len(records) - strict["query_failures"],
            "strict_original_accepted_rows": strict["total_rows"],
            "actual_missing_stock_sessions": sum(len(r["missing_sessions"]) for r in records),
            "explained_post_delisting_missing_sessions": sum(
                len(r["listing_end_review"]["missing_on_or_after_delisting"]) for r in records),
            "unexplained_missing_stock_sessions": unexplained,
            "suspended_stock_sessions": sum(len(r["suspended_sessions"]) for r in records),
            "unknown_activity_stock_sessions": sum(len(r["unknown_activity_sessions"]) for r in records),
            "st_stock_sessions": sum(len(r["st_sessions"]) for r in records),
            "quality_review_items": conflicts, "reviewed_delisted_symbols": len(events),
            "ready_for_returns_or_trading": False,
            "remaining_gates": ["Corporate actions and total-return construction",
                                "Delisting holdings, transfers and terminal proceeds",
                                "Price limits, suspension and execution constraints",
                                "Resolve vendor quality flags; historical universe is not certified point-in-time",
                                "Validation overlaps V1 development; not fresh independent out-of-sample"],
            "measurement": {"seconds": round(time.monotonic() - started, 3), "workers": 1,
                            "process_peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor, 3)},
            "records": records,
        }
        collector.write_new(output / "manifest.json", result)
        return result
    except Exception as exc:
        collector.write_new(output / "failure.json", {"status": "incomplete_do_not_use", "error": str(exc)[:1000]})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="NEW directory only")
    parser.add_argument("--delisting-review", type=Path, required=True, help="Retrospective audit index")
    args = parser.parse_args()
    result = normalize_bundle(args.bundle, args.output, args.delisting_review)
    print(json.dumps({k: v for k, v in result.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()
