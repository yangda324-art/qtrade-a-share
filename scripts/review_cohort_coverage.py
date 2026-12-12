#!/usr/bin/env python3
"""Descriptive inventory only: retain invalid rows, never approve them for research."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

from qtrade.data.research_cohort import read_archive, sha256

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("runner", ROOT / "scripts/collect_research_cohort.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def review(bundle: Path) -> dict:
    """Inventory the latest archived attempt, including rows quarantined by QA."""
    _, _, sessions = runner.load_frozen(bundle)
    strict = runner.audit_bundle(bundle)
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    records = []
    for record in manifest["records"]:
        archives = [a for a in record["attempts"] if "file" in a]
        if not archives:
            records.append({"code": record["code"], "response_received": False,
                            "error": record.get("error"), "raw_rows": 0, "missing_sessions": sorted(sessions)})
            continue
        attempt = archives[-1]
        payload = read_archive(bundle / "prices" / attempt["file"], attempt["sha256"])
        rows, fields = payload["rows"], payload["fields"]
        if len(rows) > 1500 or fields != runner.research_baostock.FIELDS.split(","):
            raise ValueError("unexpected inventory row count/fields")
        dates, blank = set(), []
        for row in rows:
            if len(row) != len(fields) or row[1] != record["code"] or row[9] != "3":
                raise ValueError("unexpected inventory code/adjustment")
            if row[0] not in sessions or row[0] in dates:
                raise ValueError("unexpected inventory date/duplicate")
            dates.add(row[0])
            empty = [field for field, value in zip(fields, row, strict=True) if value == ""]
            if empty:
                blank.append({"date": row[0], "fields": empty, "trade_status": row[10], "is_st": row[11]})
        records.append({"code": record["code"], "response_received": True,
                        "chosen_file": attempt["file"], "response_sha256": attempt["sha256"],
                        "strictly_accepted": "accepted_attempt" in record, "raw_rows": len(rows),
                        "first": min(dates) if dates else None, "last": max(dates) if dates else None,
                        "missing_sessions": sorted(sessions - dates), "blank_field_rows": blank,
                        "suspended_rows": sum(r[10] == "0" for r in rows),
                        "st_rows": sum(r[11] == "1" for r in rows)})
    return {
        "schema": "descriptive_cohort_coverage_review_v1",
        "method": "One latest archived response per selected stock; count dates without filtering blank fields. "
                  "Retried responses are not double-counted. Empty fields remain unknown, never zero. "
                  "This inventory does not replace the stricter audit or approve any rows for returns.",
        "manifest_sha256": sha256((bundle / "manifest.json").read_bytes()),
        "inspection_script_sha256": sha256(Path(__file__).read_bytes()),
        "selected_symbols": len(records),
        "response_received_symbols": sum(r["response_received"] for r in records),
        "strictly_accepted_symbols": len(records) - strict["query_failures"],
        "strictly_accepted_rows": strict["total_rows"],
        "archived_rows_without_duplicate_attempts": sum(r["raw_rows"] for r in records),
        "symbols_with_all_expected_dates": sum(not r["missing_sessions"] for r in records),
        "actual_missing_stock_sessions": sum(len(r["missing_sessions"]) for r in records),
        "blank_field_stock_sessions": sum(len(r.get("blank_field_rows", [])) for r in records),
        "blank_fields_on_suspended_rows_only": all(e["trade_status"] == "0" for r in records for e in r.get("blank_field_rows", [])),
        "blank_fields_columns": sorted({f for r in records for e in r.get("blank_field_rows", []) for f in e["fields"]}),
        "suspended_stock_sessions": sum(r.get("suspended_rows", 0) for r in records),
        "st_stock_sessions": sum(r.get("st_rows", 0) for r in records),
        "ready_for_returns_or_trading": False,
        "measurement": manifest["measurement"],
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Optional NEW report; never overwrite")
    args = parser.parse_args()
    result = review(args.bundle)
    if args.output:
        runner.write_new(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()
