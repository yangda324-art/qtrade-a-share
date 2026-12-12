"""Explicit partial-cohort diagnostics, separate from complete-sample inference."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from qtrade.data.research_cohort import sha256
from qtrade.execution.historical_account import CorporateAction


def coverage_impact(lock: dict, received_codes: list[str]) -> dict:
    """Count missing coverage without inventing returns or treating absences as HOLD."""
    selected = lock["selection"]["selected"]
    members = {r["code"]: r["stratum"] for r in selected}
    received = set(received_codes)
    if (len(members) != len(selected) or len(members) != 100
            or len(received) != len(received_codes) or not received <= members.keys()):
        raise ValueError("invalid frozen cohort/received identity")
    missing = [c for c in lock["collection_order"] if c not in received]
    if set(lock["collection_order"]) != members.keys() or len(lock["collection_order"]) != 100:
        raise ValueError("invalid frozen order")
    strata = []
    for group in lock["strata"]:
        planned = sum(s == group for s in members.values())
        count = sum(members[c] == group for c in received)
        strata.append({"stratum": group, "planned": planned, "received": count,
                       "missing": planned - count, "planned_weight": planned / len(members),
                       "received_weight": count / len(received) if received else None})
    return {"planned_additional": len(members), "received_raw_responses": len(received),
            "missing_count": len(missing), "missing_codes": missing, "strata": strata,
            "missing_return_effect": None, "missing_returns_assumed_zero": False,
            "raw_availability_is_not_backtest_approval": True,
            "complete_cohort_inference_allowed": False,
            "decision": "defer_downloads_continue_fixed_pilot_engineering_only"}


def load_diagnostic_pilot(normalized: Path, codes: list[str], events: list[dict]) -> tuple[dict, list[dict]]:
    """Load exactly the freshly re-audited pilot, not the arbitrary available subset.

    The orchestrator must recompute the event/notice audit first. This boundary
    additionally checks bar identity, continuity and accounting-event consistency.
    """
    if len(codes) != len(set(codes)) or len(codes) != 20:
        raise ValueError("diagnostic requires exactly the fixed 20-name pilot")
    manifest = json.loads((normalized / "manifest.json").read_bytes())
    if (manifest["schema"] != "historical_cohort_normalization_v1"
            or [r["code"] for r in manifest["records"]] != codes):
        raise ValueError("pilot membership changed")
    frames, total = {}, 0
    for record in manifest["records"]:
        code, filename = record["code"], record["file"]
        if filename != f"bars/{code}.parquet":
            raise ValueError("unexpected pilot bar path")
        path = normalized / filename
        if (path.is_symlink() or path.stat().st_size > 2 * 1024**2
                or sha256(path.read_bytes()) != record["file_sha256"]):
            raise ValueError("pilot bar fingerprint/size mismatch")
        ending = record["listing_end_review"]
        if (record["missing_sessions"] or record["quality_issues"] or ending["delisting_date"]
                or ending["conflicts"] or ending["unexplained_missing_sessions"]):
            raise ValueError("unresolved pilot sessions/listing/activity; never silently drop security")
        frame = pd.read_parquet(path)
        total += len(frame)
        if (not 1 <= len(frame) <= 1500 or len(frame) != record["rows"] or total > 30000
                or set(frame.vendor_code) != {code} or set(frame.adjustflag) != {"3"}
                or frame.session_date.duplicated().any() or not frame.session_date.is_monotonic_increasing
                or not frame.session_date.between("2020-01-01", "2024-12-31").all()):
            raise ValueError("invalid pilot bar identity/order/scope/budget")
        frames[code] = frame
    actual, seen = [], set()
    for event in events:
        key = (event["code"], event["ex_date"])
        if key in seen or key[0] not in frames or event["timing_issues"]:
            raise ValueError("duplicate/foreign/unresolved pilot event")
        seen.add(key)
        if not "2020-01-01" <= key[1] <= "2024-12-31":
            raise ValueError("event outside diagnostic period")
        value = {**event, "event_id": f"{key[0]}:{key[1]}",
                 "data_kind": "historical_diagnostic_event_not_live_quote"}
        CorporateAction.from_event(value)
        actual.append(value)
    return frames, actual
