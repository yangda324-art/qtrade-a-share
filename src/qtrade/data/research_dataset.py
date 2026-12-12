"""Bounded, offline loading of the explicitly reviewed V2 historical cohort."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import pandas as pd

from qtrade.data.research_actions import MAX_BYTES, action_url, parse_actions
from qtrade.data.research_cohort import sha256
from qtrade.data.research_event_review import crosscheck_dividends, review_references
from qtrade.data.research_resolution import canonical_dividends, reference_terms


def _response(directory: Path, record: dict, suffix: str) -> bytes:
    if record["file"] != record["code"] + suffix:
        raise ValueError("unexpected archive path")
    with gzip.open(directory / record["file"], "rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES or sha256(raw) != record["sha256"]:
        raise ValueError("response fingerprint/size mismatch")
    return raw


def load_reviewed_cohort(root: Path) -> tuple[dict[str, pd.DataFrame], list[dict], dict, dict]:
    """Return bars, actual events, delist dates and audit; fail before any strategy on issues."""
    paths = {"bars": root / "normalization_v1/manifest.json",
             "actions": root / "actions_2026-11-06_retry1/manifest.json",
             "dividends": root / "dividends_2026-11-06_retry1/manifest.json",
             "review": root / "action_review_v1.json",
             "resolution": root / "action_resolution_v1.json"}
    raw = {k: p.read_bytes() for k, p in paths.items()}
    inputs = {k: json.loads(v) for k, v in raw.items()}
    if (inputs["bars"]["schema"] != "historical_cohort_normalization_v1"
            or inputs["resolution"]["schema"] != "research_action_resolution_v1"):
        raise ValueError("unsupported cohort/review schema")
    records = inputs["bars"]["records"]
    codes = [r["code"] for r in records]
    if not 1 <= len(codes) <= 100 or len(codes) != len(set(codes)):
        raise ValueError("invalid cohort size/identity")
    for key, schema in (("actions", "research_actions_collection_v1"),
                        ("dividends", "research_dividends_collection_v1")):
        m = inputs[key]
        if (m["schema"] != schema or m["normalized_manifest_sha256"] != sha256(raw["bars"])
                or [r["code"] for r in m["records"]] != codes):
            raise ValueError("cohort evidence mismatch")
    notices = reference_terms(inputs["review"]["reference_notices"] + inputs["resolution"]["reference_notices"])
    frames, events, delistings, reviews, duplicates, anomalies = {}, [], {}, [], [], []
    count = 0
    matched_notices = set()
    for record, first, second in zip(records, inputs["actions"]["records"], inputs["dividends"]["records"], strict=True):
        code = record["code"]
        action_url(code)
        if record["file"] != f"bars/{code}.parquet":
            raise ValueError("unexpected bar path")
        path = paths["bars"].parent / record["file"]
        if path.stat().st_size > 2 * 1024**2 or sha256(path.read_bytes()) != record["file_sha256"]:
            raise ValueError("bar fingerprint/size mismatch")
        frame = pd.read_parquet(path)
        count += len(frame)
        if len(frame) != record["rows"] or not 1 <= len(frame) <= 1500 or count > 150000:
            raise ValueError("bar row budget/count mismatch")
        if (set(frame.vendor_code) != {code} or set(frame.adjustflag) != {"3"}
                or frame.session_date.duplicated().any() or not frame.session_date.is_monotonic_increasing):
            raise ValueError("invalid bar identity/adjustment/order")
        ending = record["listing_end_review"]
        if ending["conflicts"] or ending["unexplained_missing_sessions"]:
            raise ValueError(f"unexplained session gaps: {code}")
        if ending["delisting_date"]:
            delistings[code] = ending["delisting_date"]
        for issue in record["quality_issues"]:
            matching = [n for n in inputs["review"]["halt_notices"]
                        if n["code"] == code and n["date"] == issue["date"]]
            row = frame.loc[frame.session_date == issue["date"]].iloc[0]
            if not matching or row.vendor_trade_status != "0" or not row.observed_activity_blocked:
                raise ValueError("unreviewed activity anomaly")
            anomalies.append({"code": code, **issue, "raw_changed": False,
                              "policy": "no_fill_preserve_holding", "evidence": matching})
        actions = parse_actions(_response(paths["actions"].parent, first, ".html.gz"), code=code,
                                start="2020-01-01", end="2024-12-31")
        rows, merged = canonical_dividends(_response(paths["dividends"].parent, second, ".json.gz"), code)
        duplicates.extend(merged)
        check = crosscheck_dividends(actions, rows)
        reference = review_references(frame, actions, notices)
        if actions["rights"] or check["issues"] or reference["issues"]:
            raise ValueError(f"unresolved events: {code}: {check['issues']} {reference['issues']}")
        for item in reference["price_reference_checks"]:
            if "notice_url" in item:
                matched_notices.add((code, item["date"]))
        reviewed = {e["date"]: e for e in check["events"]}
        for event in actions["dividends"]:
            timing = reviewed[event["ex_date"]]
            events.append({**event, "event_id": f"{code}:{event['ex_date']}",
                           "cash_pay_date": timing["cash_pay_date"],
                           "bonus_listing_date": timing["bonus_listing_date"],
                           "data_kind": "historical_event_not_live_quote"})
        frames[code] = frame
        reviews.append({"code": code, "reference": reference, "crosscheck": check})
    if matched_notices != {(n["code"], n["ex_date"]) for n in notices}:
        raise ValueError("unmatched/duplicate reviewed reference notices")
    return frames, events, delistings, {
        "schema": "resolved_cohort_events_v1", "securities": len(codes), "rows": count,
        "event_count": len(events), "blockers": [], "duplicates": duplicates,
        "reference_resolutions": notices, "anomalies": anomalies, "delistings": delistings,
        "records": reviews, "input_sha256": {k: sha256(v) for k, v in raw.items()},
        "historical_only": True, "certified_point_in_time": False,
        "terminal_recoveries_verified": False, "primary_verified_all_events": False}
