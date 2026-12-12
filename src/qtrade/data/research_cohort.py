"""Deterministic historical cohort selection and bounded, offline daily-data QA."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from qtrade.data.research_baostock import FIELDS, MAX_BYTES

STRATA = ("sh_main", "sz_main_sme", "chinext", "star")


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def validate_protocol(plan: dict[str, Any]) -> None:
    """Check this collector's intentionally narrow budget, not V1 backtest limits."""
    if (plan.get("schema") != "research_cohort_protocol_v1"
            or plan.get("selection") != "proportional_largest_remainder_then_sha256_seed_colon_code"
            or tuple(plan.get("strata", [])) != STRATA
            or plan.get("frequency") != "d" or plan.get("adjustflag") != "3"):
        raise ValueError("unsupported cohort protocol")
    before, start, end = (date.fromisoformat(plan[k]) for k in ("universe_date", "start", "end"))
    if not before < start <= end or (end - start).days > 5 * 366:
        raise ValueError("universe must precede a bounded five-year daily window")
    if type(plan["sample_size"]) is not int or not 1 <= plan["sample_size"] <= 100 or not plan["seed"]:
        raise ValueError("invalid sample size or seed")
    expected = {"workers": 1, "max_symbols": 100, "max_total_rows": 150000,
                "max_rows_per_symbol": 1500, "max_universe_rows": 7000,
                "max_response_bytes": MAX_BYTES, "query_timeout_seconds": 35,
                "attempts_per_symbol": 2, "pause_seconds": 0.3,
                "max_batch_seconds": 1200, "stop_after_consecutive_failed_symbols": 3}
    if plan.get("budget") != expected:
        raise ValueError("unsupported collection budget")
    development, validation = (plan["periods"][k] for k in ("development", "validation"))
    a, b, c, d = map(date.fromisoformat, (*development, *validation))
    if not start == a <= b < c <= d == end:
        raise ValueError("invalid development/validation periods")


def _stratum(code: str) -> str | None:
    for pattern, name in ((r"sh\.60\d{4}", "sh_main"), (r"sz\.00\d{4}", "sz_main_sme"),
                          (r"sz\.30\d{4}", "chinext"), (r"sh\.68\d{4}", "star")):
        if re.fullmatch(pattern, code):
            return name
    return None


def select_cohort(universe: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    """Largest-remainder quotas, then hash ordering; no price/name/status filters."""
    validate_protocol(plan)
    if (universe.get("kind") != "universe" or universe.get("start") != plan["universe_date"]
            or universe.get("end") != plan["universe_date"]
            or universe.get("fields") != ["code", "tradeStatus", "code_name"]):
        raise ValueError("unexpected universe schema/date")
    if not 1 <= len(universe["rows"]) <= 7000:
        raise ValueError("universe row budget exceeded")
    candidates, seen = [], set()
    for row in universe["rows"]:
        if len(row) != 3 or not all(isinstance(x, str) for x in row):
            raise ValueError("malformed universe row")
        code, status, name = row
        if code in seen:
            raise ValueError("duplicate universe code")
        seen.add(code)
        stratum = _stratum(code)
        if stratum:
            if status not in {"0", "1"}:
                raise ValueError("unknown universe status")
            candidates.append({"code": code, "name_as_returned": name, "trade_status": status,
                               "stratum": stratum, "selection_hash": sha256(f"{plan['seed']}:{code}".encode())})
    counts = Counter(row["stratum"] for row in candidates)
    total, size = len(candidates), plan["sample_size"]
    if total < size:
        raise ValueError("not enough historical stock candidates")
    quotas = {key: size * counts[key] // total for key in STRATA}
    order = sorted(STRATA, key=lambda key: (-(size * counts[key] % total), key))
    for key in order[:size - sum(quotas.values())]:
        quotas[key] += 1
    selected = []
    for key in STRATA:
        group = sorted((row for row in candidates if row["stratum"] == key),
                       key=lambda row: (row["selection_hash"], row["code"]))
        selected.extend(group[:quotas[key]])
    return {"candidate_count": total, "candidate_counts": dict(sorted(counts.items())),
            "quotas": quotas, "selected": sorted(selected, key=lambda row: row["code"])}


def read_archive(path: Path, expected_sha256: str) -> dict[str, Any]:
    """Bound decompression and authenticate the serialized SDK rows."""
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("compressed response exceeds byte budget")
    with gzip.open(path, "rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES or sha256(raw) != expected_sha256:
        raise ValueError("response byte budget/fingerprint mismatch")
    return json.loads(raw)


def audit_daily(payload: dict[str, Any], *, code: str, plan: dict[str, Any], sessions: set[str]) -> dict[str, Any]:
    """Check raw values; retain missing days, never fill, adjust or calculate PnL."""
    validate_protocol(plan)
    if (payload.get("kind") != "daily" or payload.get("code") != code
            or payload.get("start") != plan["start"] or payload.get("end") != plan["end"]
            or payload.get("fields") != FIELDS.split(",")):
        raise ValueError("unexpected daily request/field schema")
    rows = payload["rows"]
    if len(rows) > plan["budget"]["max_rows_per_symbol"]:
        raise ValueError("daily row budget exceeded")
    seen: set[str] = set()
    suspended, st_days, zero_volume = [], [], []
    previous = ""
    for row in rows:
        if len(row) != 12 or not all(isinstance(x, str) for x in row):
            raise ValueError("malformed daily row")
        day, actual_code, op, hi, lo, cl, pre, volume, amount, adjust, status, st = row
        if day not in sessions or day <= previous or actual_code != code or adjust != "3":
            raise ValueError("daily code/date/order/adjustment mismatch")
        if status not in {"0", "1"} or st not in {"0", "1"}:
            raise ValueError("unknown daily trade/ST status")
        values = list(map(float, (op, hi, lo, cl, pre, volume, amount)))
        if not all(math.isfinite(value) and value >= 0 for value in values):
            raise ValueError("invalid numeric daily values")
        o, h, low, c, p, v, _ = values
        if h < max(o, low, c) or low > min(o, h, c) or (status == "1" and min(o, h, low, c, p) <= 0):
            raise ValueError("invalid OHLC/preclose values")
        if status == "0":
            suspended.append(day)
        if st == "1":
            st_days.append(day)
        if v == 0:
            zero_volume.append(day)
        seen.add(day)
        previous = day
    missing = sorted(sessions - seen)
    return {"rows": len(rows), "first": min(seen) if seen else None, "last": max(seen) if seen else None,
            "missing_sessions": missing, "suspended_sessions": suspended, "st_sessions": st_days,
            "zero_volume_sessions": zero_volume, "full_window": not missing,
            "status": "empty_needs_review" if not rows else "gaps_need_review" if missing else "structurally_valid"}
