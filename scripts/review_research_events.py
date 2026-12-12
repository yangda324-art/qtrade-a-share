#!/usr/bin/env python3
"""Offline event audit and backtest preflight. Never changes bars or sends orders."""
from __future__ import annotations

import argparse
import gzip
import json
import resource
import sys
import time
from pathlib import Path

import pandas as pd

from qtrade.backtest import research_safety
from qtrade.backtest.research_safety import assess_holding, backtest_preflight
from qtrade.data import research_actions, research_dividends, research_event_review
from qtrade.data.research_actions import MAX_BYTES, parse_actions
from qtrade.data.research_cohort import sha256
from qtrade.data.research_dividends import read_dividends
from qtrade.data.research_event_review import crosscheck_dividends, review_references


def read_response(directory: Path, record: dict, suffix: str) -> bytes:
    if record["file"] != record["code"] + suffix:
        raise ValueError("archive path does not match security")
    with gzip.open(directory / record["file"], "rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES or sha256(raw) != record["sha256"]:
        raise ValueError("response fingerprint/size mismatch")
    return raw


def review(normalized: Path, actions_dir: Path, dividends_dir: Path, notices_path: Path) -> dict:
    started = time.monotonic()
    inputs = {"normalized": (normalized / "manifest.json").read_bytes(),
              "actions": (actions_dir / "manifest.json").read_bytes(),
              "dividends": (dividends_dir / "manifest.json").read_bytes(),
              "notices": notices_path.read_bytes()}
    manifests = {k: json.loads(raw) for k, raw in inputs.items()}
    normalized_manifest, notices = manifests["normalized"], manifests["notices"]
    if (normalized_manifest["schema"] != "historical_cohort_normalization_v1"
            or notices["schema"] != "retrospective_corporate_action_review_v1"
            or notices["usage"] != "audit_only_not_point_in_time_features"):
        raise ValueError("unsupported review inputs")
    codes = [r["code"] for r in normalized_manifest["records"]]
    if not 1 <= len(codes) <= 100 or len(set(codes)) != len(codes):
        raise ValueError("invalid cohort size/identity")
    for key, schema in (("actions", "research_actions_collection_v1"),
                        ("dividends", "research_dividends_collection_v1")):
        manifest = manifests[key]
        if (manifest["schema"] != schema or manifest["normalized_manifest_sha256"] != sha256(inputs["normalized"])
                or [r["code"] for r in manifest["records"]] != codes):
            raise ValueError("evidence cohort mismatch")
    action_records = {r["code"]: r for r in manifests["actions"]["records"]}
    dividend_records = {r["code"]: r for r in manifests["dividends"]["records"]}
    blockers, results, row_count, blocked_rows, anomalous, delistings = [], [], 0, 0, [], []
    for record in normalized_manifest["records"]:
        code = record["code"]
        research_actions.action_url(code)
        if record["file"] != f"bars/{code}.parquet":
            raise ValueError("unexpected normalized path")
        path = normalized / record["file"]
        if path.stat().st_size > 2 * 1024 * 1024 or sha256(path.read_bytes()) != record["file_sha256"]:
            raise ValueError("bar fingerprint/size mismatch")
        frame = pd.read_parquet(path)
        if len(frame) != record["rows"] or not 1 <= len(frame) <= 1500:
            raise ValueError("bar row budget/count mismatch")
        row_count += len(frame)
        if row_count > 150000:
            raise ValueError("total row budget exceeded")
        blocked_rows += int(frame.observed_activity_blocked.sum())
        for issue in record["quality_issues"]:
            row = frame.loc[frame.session_date == issue["date"]].iloc[0].to_dict()
            decision = assess_holding(day=issue["date"], quantity=0, row=row)
            matching = [n for n in notices["halt_notices"] if n["code"] == code and n["date"] == issue["date"]]
            anomalous.append({"code": code, **issue, "source_volume": float(row["volume"]),
                              "source_amount": float(row["amount"]), "execution_check": decision,
                              "notice": matching, "raw_data_changed": False})
            if not matching or decision["market_data_eligible"]:
                blockers.append({"code": code, "date": issue["date"], "reason": "unreviewed_activity_anomaly"})
        ending = record["listing_end_review"]
        if ending["conflicts"] or ending["unexplained_missing_sessions"]:
            blockers.append({"code": code, "reason": "unexplained_listing_or_session_gap"})
        if ending["delisting_date"]:
            delistings.append({"code": code, "delisting_date": ending["delisting_date"],
                               "terminal_proceeds": None, "holdings_policy": "retain_unvalued_claim_no_synthetic_sale",
                               "not_a_universe_exclusion": True})
        item = {"code": code}
        first, second = action_records[code], dividend_records[code]
        if "error" in first:
            blockers.append({"code": code, "reason": "missing_or_invalid_action_response", "detail": first["error"]})
        else:
            events = parse_actions(read_response(actions_dir, first, ".html.gz"), code=code,
                                   start="2020-01-01", end="2024-12-31")
            item["reference_review"] = review_references(frame, events, notices["reference_notices"])
            blockers.extend({"code": code, "reason": "unresolved_price_reference", **issue}
                            for issue in item["reference_review"]["issues"])
            if "error" in second:
                blockers.append({"code": code, "reason": "missing_secondary_dividend_response", "detail": second["error"]})
            else:
                rows = read_dividends(read_response(dividends_dir, second, ".json.gz"), code)
                item["crosscheck"] = crosscheck_dividends(events, rows)
                blockers.extend({"code": code, **issue} for issue in item["crosscheck"]["issues"])
        results.append(item)
    divisor = 1024 ** 2 if sys.platform == "darwin" else 1024
    return {"schema": "research_event_audit_v1", "rows": row_count, "securities": len(codes),
            "period": ["2020-01-01", "2024-12-31"], "observed_activity_blocked_rows": blocked_rows,
            "anomalies": anomalous, "delisting_review": delistings, "records": results, "blockers": blockers,
            "input_sha256": {k: sha256(v) for k, v in inputs.items()},
            "code_sha256": {Path(m.__file__).name: sha256(Path(m.__file__).read_bytes())
                            for m in (research_actions, research_dividends, research_event_review, research_safety)},
            "runner_sha256": sha256(Path(__file__).read_bytes()),
            "measurement": {"seconds": round(time.monotonic() - started, 3), "workers": 1,
                            "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normalized", type=Path, required=True)
    parser.add_argument("--actions", type=Path, required=True)
    parser.add_argument("--dividends", type=Path, required=True)
    parser.add_argument("--notices", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory only")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must not already exist")
    audit = review(args.normalized, args.actions, args.dividends, args.notices)
    preflight = backtest_preflight(audit)
    args.output.mkdir(exist_ok=False)
    for name, value in (("audit.json", audit), ("backtest_preflight.json", preflight)):
        with (args.output / name).open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps({"securities": audit["securities"], "rows": audit["rows"], "blockers": len(audit["blockers"]),
                      "backtest_status": preflight["status"], "measurement": audit["measurement"]}))
    raise SystemExit(2 if preflight["blockers"] else 0)


if __name__ == "__main__":
    main()
