"""Offline research-only normalization; not the runtime Bar or quote schema."""
from __future__ import annotations

import math
import re
from datetime import date, datetime
from typing import Any
from urllib.parse import urlparse

import pandas as pd

from qtrade.data.research_baostock import FIELDS
from qtrade.data.research_cohort import validate_protocol

NUMERIC = ("open", "high", "low", "close", "preclose", "volume", "amount")
COLUMNS = ("session_date", "vendor_code", *NUMERIC, "adjustflag", "vendor_trade_status",
           "vendor_is_st", "source_fetched_at", "quality_flags", "observed_activity_blocked")


def normalize_daily(
    payload: dict[str, Any], *, code: str, plan: dict[str, Any], sessions: set[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Keep vendor rows and unknowns; never fill gaps or infer executable prices."""
    validate_protocol(plan)
    if (not re.fullmatch(r"(?:sh|sz)\.\d{6}", code)
            or payload.get("kind") != "daily" or payload.get("code") != code
            or payload.get("start") != plan["start"] or payload.get("end") != plan["end"]
            or payload.get("fields") != FIELDS.split(",")):
        raise ValueError("unexpected daily request/field schema")
    fetched_at = datetime.fromisoformat(payload["fetched_at"])
    if fetched_at.utcoffset() is None:
        raise ValueError("source fetched_at must include timezone")
    rows = payload["rows"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= plan["budget"]["max_rows_per_symbol"]:
        raise ValueError("empty response or daily row budget exceeded")
    normalized, issues, seen = [], [], set()
    suspended, st_days, unknown_days, active_days = [], [], [], []
    previous = ""
    for row in rows:
        if not isinstance(row, list) or len(row) != 12 or not all(isinstance(x, str) for x in row):
            raise ValueError("malformed daily row")
        day, actual_code, *_, adjust, status, st = row
        if (date.fromisoformat(day).isoformat() != day or day not in sessions
                or not plan["start"] <= day <= plan["end"] or day <= previous
                or actual_code != code or adjust != "3"):
            raise ValueError("daily code/date/order/adjustment mismatch")
        if status not in {"0", "1"} or st not in {"0", "1"}:
            raise ValueError("unknown daily trade/ST status")
        values: list[float | None] = []
        for field, raw in zip(NUMERIC, row[2:9], strict=True):
            if raw == "" and status == "0" and field in {"volume", "amount"}:
                values.append(None)
                continue
            value = float(raw)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid {field} on {day}")
            values.append(value)
        op, hi, lo, cl, pre, volume, amount = values
        if hi < max(op, lo, cl) or lo > min(op, hi, cl) or (status == "1" and min(op, hi, lo, cl, pre) <= 0):
            raise ValueError("invalid OHLC/preclose values")
        flags = []
        if status == "0":
            suspended.append(day)
            flags.append("vendor_suspended")
            if any(v is not None and v > 0 for v in (volume, amount)):
                issues.append({"date": day, "reason": "suspended_with_positive_activity"})
                flags.append("suspended_with_positive_activity")
        else:
            active_days.append(day)
            if volume == 0 or amount == 0:
                issues.append({"date": day, "reason": "active_without_positive_activity"})
                flags.append("active_without_positive_activity")
        if volume is None or amount is None:
            unknown_days.append(day)
            flags.append("unknown_activity")
        if st == "1":
            st_days.append(day)
        blocked = status == "0" or any(v is None or v == 0 for v in (volume, amount))
        normalized.append([day, code, *values, adjust, status, st, payload["fetched_at"],
                           ",".join(flags), blocked])
        seen.add(day)
        previous = day
    frame = pd.DataFrame(normalized, columns=COLUMNS)
    for field in NUMERIC:
        frame[field] = frame[field].astype("Float64")
    for field in set(COLUMNS) - set(NUMERIC) - {"observed_activity_blocked"}:
        frame[field] = frame[field].astype("string")
    return frame, {
        "code": code, "rows": len(frame), "first": min(seen), "last": max(seen),
        "last_vendor_active_date": max(active_days) if active_days else None,
        "missing_sessions": sorted(sessions - seen), "suspended_sessions": suspended,
        "st_sessions": st_days, "unknown_activity_sessions": unknown_days,
        "quality_issues": issues, "observed_activity_blocked_rows": int(frame.observed_activity_blocked.sum()),
    }


def validate_delisting_review(review: dict[str, Any], codes: set[str]) -> dict[str, dict[str, Any]]:
    """Validate a human-curated, retrospective notice index, never an as-of signal."""
    if (review.get("schema") != "retrospective_delisting_review_v1"
            or review.get("usage") != "audit_only_not_features_or_universe_filter"):
        raise ValueError("unsupported delisting review")
    checked = datetime.fromisoformat(review["checked_at"])
    if checked.utcoffset() is None:
        raise ValueError("review time must include timezone")
    events = {}
    for event in review["events"]:
        code = event["code"]
        if code not in codes or code in events:
            raise ValueError("duplicate or non-cohort delisting code")
        effective = date.fromisoformat(event["delisting_date"])
        if effective.isoformat() != event["delisting_date"] or effective > checked.date():
            raise ValueError("invalid delisting date")
        last = event.get("notice_last_trading_date")
        if last is not None and (date.fromisoformat(last).isoformat() != last or last >= event["delisting_date"]):
            raise ValueError("last trading date must precede delisting")
        if not event.get("sources"):
            raise ValueError("delisting evidence required")
        for source in event["sources"]:
            url = urlparse(source["url"])
            if (url.scheme != "https" or not url.hostname or not source.get("publisher")
                    or not source.get("locator") or not source.get("evidence_type")):
                raise ValueError("invalid notice source")
            # A document date is NOT proof of historical publication/availability time.
            if date.fromisoformat(source["document_date"]) > checked.date():
                raise ValueError("source document postdates review")
        events[code] = event
    return events


def review_listing_end(
    frame: pd.DataFrame, summary: dict[str, Any], event: dict[str, Any] | None,
) -> dict[str, Any]:
    """Explain gaps separately from bars; do not drop securities or infer proceeds."""
    missing = summary["missing_sessions"]
    if event is None:
        return {"delisting_date": None, "missing_on_or_after_delisting": [],
                "unexplained_missing_sessions": missing, "conflicts": []}
    if event["code"] != summary["code"]:
        raise ValueError("delisting code mismatch")
    end = event["delisting_date"]
    after = frame.loc[frame.session_date >= end]
    active_after = after.loc[after.vendor_trade_status == "1", "session_date"].tolist()
    conflicts = []
    if active_after:
        conflicts.append({"reason": "vendor_active_on_or_after_delisting", "dates": active_after})
    last = event.get("notice_last_trading_date")
    if last is not None and summary["last_vendor_active_date"] != last:
        conflicts.append({"reason": "last_vendor_active_date_differs_from_notice",
                          "notice_date": last, "vendor_date": summary["last_vendor_active_date"]})
    return {
        "delisting_date": end, "notice_last_trading_date": last,
        "missing_on_or_after_delisting": [d for d in missing if d >= end],
        "unexplained_missing_sessions": [d for d in missing if d < end],
        "nontrading_vendor_rows_on_or_after_delisting": after.loc[
            after.vendor_trade_status == "0", "session_date"
        ].tolist(),
        "conflicts": conflicts,
        "terminal_proceeds": None,
        "terminal_proceeds_status": "unknown_not_zero_not_last_close",
    }
