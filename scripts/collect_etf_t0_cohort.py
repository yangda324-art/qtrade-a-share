#!/usr/bin/env python3
"""Fetch and verify bounded BaoStock five-minute ETF research batches."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import resource
import sys
import time
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from qtrade.data.research_baostock import SDK_SHA256, SDK_URL, check_sdk
from qtrade.data.research_etf_baostock import MAX_ROWS, QUERY_TIMEOUT, query_minutes
from qtrade.data.research_etf_minutes import BAR_ENDS, ETF_SYMBOLS, ETF_TICK, FIELDS, SHANGHAI

ROOT = Path(__file__).resolve().parents[1]
UNIVERSE = ROOT / "research/etf_t0_cohort_v1/universe.json"
RESEARCH_DATA = ROOT / "data/research"
REFERENCE = RESEARCH_DATA / "baostock_etf_5m_20260105_20261120_v1/manifest.json"
DESTINATION = RESEARCH_DATA / "baostock_etf_5m_t0_cohort_20260105_20261120_v1"
WINDOWS = (
    ("2026-01-05", "2026-02-13"), ("2026-02-24", "2026-05-20"),
    ("2026-05-21", "2026-08-20"), ("2026-08-21", "2026-11-20"),
)
START, END = WINDOWS[0][0], WINDOWS[-1][1]
HOLIDAYS = (
    ("2026-02-15", "2026-02-23"), ("2026-04-04", "2026-04-06"),
    ("2026-05-01", "2026-05-05"), ("2026-06-19", "2026-06-21"),
    ("2026-09-25", "2026-09-27"), ("2026-10-01", "2026-10-07"),
)
BATCH_SECONDS = 1500
BATCH_SYMBOL_LIMIT = 8
SHORT_SLICE_SESSIONS = 40
FAILURE_LIMIT = 4
TRANSPORT_RETRY_LIMIT = 4
PAUSE_SECONDS = 0.8
SCHEMA = "etf_t0_5min_research_snapshot_v1"
BAR_SCHEMA = "baostock_etf_5min_bars_v1"
SCREENED_SCHEMA = "etf_t0_research_candidate_screen_v1"


def _json_bytes(data: Any, *, pretty: bool = False) -> bytes:
    return (json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2 if pretty else None) + "\n").encode()


def _vendor_code(symbol: str) -> str:
    if re.fullmatch(r"[0-9]{6}\.(?:SH|SZ)", symbol) is None:
        raise ValueError(f"invalid ETF symbol: {symbol}")
    number, market = symbol.split(".")
    return f"{market.lower()}.{number}"


def _protocol() -> tuple[dict[str, Any], tuple[str, ...], dict[str, str]]:
    universe_bytes = UNIVERSE.read_bytes()
    universe = json.loads(universe_bytes)
    names = universe["candidates"]
    symbols = [item["symbol"] for item in names]
    if (universe["schema"] != "etf_t0_research_universe_v1" or len(symbols) != 15
            or len(set(symbols)) != 15 or len({item["benchmark"] for item in names}) != 15
            or set(ETF_SYMBOLS).intersection(symbols) or tuple(universe["existing_not_recollected"]) != ETF_SYMBOLS
            or any(not item["sources"] or not date.fromisoformat(item["listed_on"]) < date.fromisoformat(START)
                   for item in names)):
        raise ValueError("unexpected or overlapping ETF candidate universe")
    for symbol in symbols:
        _vendor_code(symbol)
    calendar, baseline_hash = _reference_calendar()
    return universe, calendar, {"universe_sha256": sha256(universe_bytes).hexdigest(),
                                "baseline_manifest_sha256": baseline_hash}


def _reference_calendar() -> tuple[tuple[str, ...], str]:
    first, last = date.fromisoformat(START), date.fromisoformat(END)
    days = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    calendar = tuple(day.isoformat() for day in days if day.weekday() < 5
                     and not any(lo <= day.isoformat() <= hi for lo, hi in HOLIDAYS))
    baseline_bytes = REFERENCE.read_bytes()
    baseline = json.loads(baseline_bytes)
    if (len(calendar) != 213 or tuple(baseline["calendar"]["session_dates"]) != calendar
            or [day for lo, hi in WINDOWS for day in calendar if lo <= day <= hi] != list(calendar)):
        raise ValueError("calendar or segment coverage differs from the existing 213 sessions")
    return calendar, sha256(baseline_bytes).hexdigest()


def _batch_protocol(
    universe_path: Path | None, symbols: tuple[str, ...],
) -> tuple[dict[str, Any], tuple[str, ...], dict[str, str]]:
    if universe_path is None and not symbols:
        return _protocol()
    if (universe_path is None or not 1 <= len(symbols) <= BATCH_SYMBOL_LIMIT
            or len(set(symbols)) != len(symbols) or set(ETF_SYMBOLS).intersection(symbols)):
        raise ValueError(f"select 1 to {BATCH_SYMBOL_LIMIT} distinct screened ETF symbols")
    raw = universe_path.read_bytes()
    universe = json.loads(raw)
    target = universe["target_minutes"]
    if (universe["schema"] != SCREENED_SCHEMA or universe["status"] != "documentary_screen_only"
            or target != {"provider": "BaoStock", "start_date": START, "end_date": END,
                          "frequency": "5min", "adjustflag": "3", "expected_sessions": 213,
                          "expected_bars_per_session": len(BAR_ENDS), "status": "not_requested"}):
        raise ValueError("screened universe does not use the frozen BaoStock scope")
    candidates = {item["symbol"]: item for item in universe["candidates"]}
    if len(candidates) != len(universe["candidates"]) or not set(symbols) <= candidates.keys():
        raise ValueError("duplicate or unscreened ETF symbol")
    selected = [candidates[symbol] for symbol in symbols]
    if (len({item["benchmark"] for item in selected}) != len(selected)
            or any(not item["sources"] or date.fromisoformat(item["listed_on"]) >= date.fromisoformat(START)
                   or item.get("known_trading_halts") for item in selected)):
        raise ValueError("selected ETF is duplicated, late-listed, halted, or missing evidence")
    for symbol in symbols:
        _vendor_code(symbol)
    calendar, baseline_hash = _reference_calendar()
    return {**universe, "candidates": selected}, calendar, {
        "universe_sha256": sha256(raw).hexdigest(), "baseline_manifest_sha256": baseline_hash,
    }


def audit_rows(rows: list[Any], symbol: str, sessions: tuple[str, ...]) -> dict[str, Any]:
    """Check original interval labels, activity, and unscaled volume/amount."""
    code = _vendor_code(symbol)
    clock_labels = [clock.strftime("%H%M%S") + "000" for clock in BAR_ENDS]
    expected = {day.replace("-", "") + label: (day, slot) for day in sessions
                for slot, label in enumerate(clock_labels)}
    half = len(BAR_ENDS) // 2
    seen: set[str] = set()
    with_decrease: set[tuple[str, int]] = set()
    prior: tuple[str, int, int] | None = None
    counters: Counter[str] = Counter()
    examples: list[dict[str, str]] = []
    prev_stamp = ""

    def flag(kind: str, stamp: str) -> None:
        counters[kind] += 1
        if len(examples) < 30:
            examples.append({"kind": kind, "raw_time": stamp})

    for row in rows:
        if not isinstance(row, list) or len(row) != len(FIELDS) or not all(isinstance(x, str) for x in row):
            flag("invalid_rows", "")
            continue
        day, stamp, row_code, op, hi, lo, cl, vol, amount, adjust = row
        if stamp not in expected or day != expected[stamp][0]:
            flag("unexpected_times", stamp)
            continue
        if stamp in seen:
            flag("duplicates", stamp)
        seen.add(stamp)
        if stamp < prev_stamp:
            flag("out_of_order", stamp)
        prev_stamp = stamp
        if row_code != code or adjust != "3":
            flag("wrong_code_or_adjustment", stamp)
            continue
        try:
            prices = tuple(map(Decimal, (op, hi, lo, cl)))
            opened, high, low, close = prices
            cash = Decimal(amount)
            if (not all(p.is_finite() and p > 0 and p % ETF_TICK == 0 for p in prices)
                    or not low <= min(opened, close) <= max(opened, close) <= high
                    or not vol.isascii() or not vol.isdecimal() or len(vol) > 16
                    or not cash.is_finite() or cash < 0):
                raise ValueError("invalid OHLC or transaction values")
            units = int(vol)
            if (units == 0) != (cash == 0):
                raise ValueError("volume and amount disagree on whether there was activity")
        except (InvalidOperation, ValueError):
            flag("invalid_ohlcv_amount", stamp)
            continue
        if units == 0:
            flag("zero_volume", stamp)
            continue
        lower, upper = (low - ETF_TICK) * units, (high + ETF_TICK) * units
        if not lower <= cash <= upper:
            flag("amount_per_unit_outliers", stamp)
        if lower * 100 <= cash <= upper * 100 or lower <= cash * 100 <= upper:
            flag("lot_scale_matches", stamp)
        _, slot = expected[stamp]
        if prior is not None and prior[:2] == (day, slot - 1) and slot != half and units < prior[2]:
            with_decrease.add((day, slot // half))
        prior = (day, slot, units)

    found = Counter(expected[stamp][0] for stamp in seen)
    missing_days = [day for day in sessions if not found[day]]
    partial: dict[str, list[str]] = {}
    for stamp, (day, slot) in expected.items():
        if found[day] and stamp not in seen:
            partial.setdefault(day, []).append(BAR_ENDS[slot].isoformat(timespec="minutes"))
    missing_bars = len(expected) - len(seen)
    both_halves = sum((day, 0) in with_decrease and (day, 1) in with_decrease for day in sessions)
    codes = ("invalid_rows", "unexpected_times", "duplicates", "out_of_order", "wrong_code_or_adjustment",
             "invalid_ohlcv_amount", "zero_volume", "amount_per_unit_outliers", "lot_scale_matches")
    return {"expected_bars": len(expected), "received_bars": len(rows), "days_with_rows": len(found),
            "complete_sessions": len(sessions) - len(missing_days) - len(partial),
            "not_observed_bars": missing_bars, "missing_days": missing_days, "partial_days": partial,
            "sessions_with_within_half_volume_decreases": both_halves,
            "first_bar_time": min(seen, default=None), "last_bar_time": max(seen, default=None),
            "counts": {key: counters[key] for key in codes}, "examples": examples,
            "passes": not missing_bars and not counters and both_halves == len(sessions)}


def _archive_payload(symbol: str, rows: list[Any]) -> dict[str, Any]:
    return {"schema": BAR_SCHEMA, "provider": "BaoStock", "symbol": symbol, "vendor_code": _vendor_code(symbol),
            "frequency": "5min", "adjustflag": "3", "market_timezone": SHANGHAI.key,
            "fields": list(FIELDS), "rows": rows}


def _select_payload(raw: bytes, start: str, end: str) -> dict[str, Any]:
    payload = json.loads(raw)
    rows = payload["rows"]
    if (tuple(payload["fields"]) != FIELDS or not isinstance(rows, list) or len(rows) > MAX_ROWS
            or payload["header_adjustflag"] not in {"", "3"} or not payload["fetched_at"]
            or any(isinstance(row, list) and row and isinstance(row[0], str) and not start <= row[0] <= end
                   for row in rows)):
        raise ValueError("unexpected query fields, response length or segment dates")
    return payload


def _slice_sessions(sessions: tuple[str, ...], *, short_slices: bool) -> list[tuple[str, str, tuple[str, ...]]]:
    if not short_slices:
        return [(lo, hi, tuple(day for day in sessions if lo <= day <= hi)) for lo, hi in WINDOWS]
    # 40 complete sessions fit below the pinned SDK's 2,000-row page size.
    segments = [sessions[i:i + SHORT_SLICE_SESSIONS] for i in range(0, len(sessions), SHORT_SLICE_SESSIONS)]
    return [(segment[0], segment[-1], segment) for segment in segments]


def _retryable_transport(exc: Exception) -> bool:
    return isinstance(exc, (TimeoutError, ConnectionError)) or "BaoStock query 10002007:" in str(exc)


def collect(
    sdk: Path, output: Path = DESTINATION, *, universe_path: Path | None = None,
    symbols: tuple[str, ...] = (), short_slices: bool = False, retry_transport: bool = False,
) -> dict[str, Any]:
    """Stage in a fresh directory; publish only validated data plus the audit."""
    universe, sessions, binding = _batch_protocol(universe_path, symbols)
    sliced_sessions = _slice_sessions(sessions, short_slices=short_slices)
    max_retries = TRANSPORT_RETRY_LIMIT if retry_transport else 0
    request_budget = len(universe["candidates"]) * len(sliced_sessions) + max_retries
    if output.exists():
        raise FileExistsError(f"will not replace snapshot: {output}")
    check_sdk(sdk)
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"

    started = time.monotonic()
    last_start = started + BATCH_SECONDS - QUERY_TIMEOUT - PAUSE_SECONDS
    started_at = datetime.now(timezone.utc).isoformat()
    records, files = {}, {}
    streak, attempts, transport_retries = 0, 0, 0
    stop = None
    with TemporaryDirectory(prefix=".etf-t0-stage-", dir=output.parent) as scratch:
        stage = Path(scratch) / "snapshot"
        stage.mkdir()
        for pos, item in enumerate(universe["candidates"], 1):
            symbol = item["symbol"]
            rows: list[Any] = []
            requests: list[dict[str, Any]] = []
            skip_remaining = None
            for lo, hi, segment in sliced_sessions:
                expected_rows = len(segment) * len(BAR_ENDS)
                request: dict[str, Any] = {"start": lo, "end": hi, "expected_bars": expected_rows}
                requests.append(request)
                if streak >= FAILURE_LIMIT:
                    stop = "consecutive_request_failures"
                if time.monotonic() > last_start:
                    stop = stop or "batch_deadline"
                if stop or skip_remaining:
                    request.update(status="not_attempted", reason=skip_remaining or stop)
                    continue
                while True:
                    attempts += 1
                    try:
                        raw = query_minutes(sdk, code=_vendor_code(symbol), start=lo, end=hi)
                        payload = _select_payload(raw, lo, hi)
                    except (OSError, ValueError, TypeError, KeyError) as exc:
                        error = f"{type(exc).__name__}: {str(exc)[-350:]}"
                        streak += 1
                        if ("first_transport_error" not in request and _retryable_transport(exc)
                                and transport_retries < max_retries and streak < FAILURE_LIMIT
                                and time.monotonic() + PAUSE_SECONDS <= last_start):
                            request["first_transport_error"] = error
                            transport_retries += 1
                            print(f"{attempts}/{request_budget} {symbol} {lo}..{hi}: retrying failed slice", flush=True)
                            time.sleep(PAUSE_SECONDS)
                            continue
                        request.update(status="request_failed", error=error)
                        if universe_path is not None:
                            skip_remaining = "earlier_segment_request_failed"
                        if streak >= FAILURE_LIMIT:
                            stop = "consecutive_request_failures"
                    else:
                        rows.extend(payload["rows"])
                        request.update(status="received", bars=len(payload["rows"]),
                                       header_adjustflag=payload["header_adjustflag"],
                                       response_sha256=sha256(raw).hexdigest(), fetched_at=payload["fetched_at"])
                        streak = 0
                        if universe_path is not None:
                            segment_audit = audit_rows(payload["rows"], symbol, segment)
                            if not segment_audit["passes"]:
                                skip_remaining = "earlier_segment_failed_quality"
                                request["segment_audit"] = segment_audit
                    break
                outcome = "quality_failed" if "segment_audit" in request else request["status"]
                print(f"{attempts}/{request_budget} {symbol} {lo}..{hi}: {outcome} "
                      f"({request.get('bars', '-')}/{expected_rows})",
                      flush=True)
                time.sleep(PAUSE_SECONDS)

            audit = audit_rows(rows, symbol, sessions)
            reasons = []
            if any(request["status"] != "received" and request.get("reason") != "earlier_segment_failed_quality"
                   for request in requests):
                reasons.append("unverified_request_windows")
            if item.get("known_trading_halts"):
                reasons.append("documented_trading_halt")
            if not audit["passes"]:
                reasons.append("bar_coverage_or_quality")
            records[symbol] = {"status": "excluded" if reasons else "archived", "reasons": reasons,
                               "requests": requests, "audit": audit}
            if not reasons:
                blob = gzip.compress(_json_bytes(_archive_payload(symbol, rows)), mtime=0)
                filename = f"{symbol}.json.gz"
                (stage / filename).write_bytes(blob)
                files[symbol] = {"file": filename, "sha256": sha256(blob).hexdigest(), "bytes": len(blob)}
            print(f"ETF {pos}/{len(universe['candidates'])} {symbol}: {records[symbol]['status']}; "
                  f"{audit['complete_sessions']}/{len(sessions)} observed complete days",
                  flush=True)

        scale = 1024 ** (2 if sys.platform == "darwin" else 1)
        manifest = {"schema": SCHEMA, "status": "ready" if len(files) == len(records) else "partial",
                    "scope": {"start_date": START, "end_date": END, "frequency": "5min", "adjustflag": "3",
                              "symbols": list(files), "research_only": True},
                    "universe": universe, "input_fingerprints": binding,
                    "calendar": {"session_dates": sessions, "expected_bars_per_session": len(BAR_ENDS)},
                    "source": {"name": "BaoStock", "api": "query_history_k_data_plus", "access": "anonymous",
                               "sdk_version": "0.9.4", "sdk_sha256": SDK_SHA256, "sdk_url": SDK_URL,
                               "sdk_parameters": {"frequency": "5", "adjustflag": "3", "fields": FIELDS}},
                    "conventions": {"timestamp": "interval_end, YYYYMMDDHHMMSSsss, Asia/Shanghai",
                                    "volume": "shares per bar, not lots or cumulative; no scaling",
                                    "amount": "CNY per bar; checked against OHLC with 0.001 CNY/share tolerance",
                                    "format": "raw SDK string rows as gzip JSON; no filling, sorting or adjustments",
                                    "auction": "provider aggregation retained; not separately certified"},
                    "admission": "exact grid, all active OHLCV rows, no unit check exceptions or known trading halts",
                    "records": records, "files": files,
                    "collection": {"started_at": started_at, "completed_at": datetime.now(timezone.utc).isoformat(),
                                   "attempts": attempts, "max_attempts": request_budget, "active_workers": 1,
                                   "stop_reason": stop, "transport_retries": transport_retries,
                                   "elapsed_seconds": round(time.monotonic() - started, 2),
                                   "parent_peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale, 2),
                                   "worker_peak_rss_mib": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / scale, 2)}}
        (stage / "manifest.json").write_bytes(_json_bytes(manifest, pretty=True))
        verify(stage, universe_path=universe_path, symbols=symbols)
        if output.exists():
            raise FileExistsError(f"will not replace snapshot: {output}")
        stage.rename(output)
    return manifest


def verify(
    output: Path = DESTINATION, *, universe_path: Path | None = None, symbols: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Re-read accepted files and independently reproduce their audit."""
    universe, sessions, binding = _batch_protocol(universe_path, symbols)
    manifest = json.loads((output / "manifest.json").read_bytes())
    files = manifest["files"]
    expected_symbols = [item["symbol"] for item in universe["candidates"]]
    if (manifest["schema"] != SCHEMA or manifest["input_fingerprints"] != binding
            or manifest["universe"] != universe or list(manifest["records"]) != expected_symbols
            or manifest["calendar"]["session_dates"] != list(sessions)
            or manifest["scope"]["symbols"] != list(files)
            or set(files) != {symbol for symbol, record in manifest["records"].items() if record["status"] == "archived"}
            or {path.name for path in output.glob("*.json.gz")} != {f"{symbol}.json.gz" for symbol in files}):
        raise ValueError("snapshot membership or provenance differs from its frozen inputs")
    for symbol, file in files.items():
        filename = f"{symbol}.json.gz"
        if file["file"] != filename:
            raise ValueError(f"unexpected archive filename: {symbol}")
        blob = (output / filename).read_bytes()
        if len(blob) != file["bytes"] or sha256(blob).hexdigest() != file["sha256"]:
            raise ValueError(f"archive hash mismatch: {symbol}")
        payload = json.loads(gzip.decompress(blob))
        if payload != _archive_payload(symbol, payload["rows"]):
            raise ValueError(f"minute archive payload identity mismatch: {symbol}")
        audit = audit_rows(payload["rows"], symbol, sessions)
        if not audit["passes"] or audit != manifest["records"][symbol]["audit"]:
            raise ValueError(f"minute audit does not reproduce: {symbol}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "verify"))
    parser.add_argument("--sdk-wheel", type=Path)
    parser.add_argument("--output", type=Path, default=DESTINATION)
    parser.add_argument("--universe", type=Path, help="documentary-screened candidate file")
    parser.add_argument("--symbols", nargs="+", default=(), help="ordered subset from --universe")
    parser.add_argument("--short-slices", action="store_true", help="use at most 40 trading days per request")
    parser.add_argument("--retry-transport", action="store_true", help="retry individual network failures at most once")
    parser.add_argument("--allow-network", action="store_true")
    args = parser.parse_args()
    if (args.universe is None) != (not args.symbols):
        parser.error("--universe and --symbols must be used together")
    if args.universe is not None and args.output == DESTINATION:
        parser.error("screened batches require a separate --output directory")
    selection = {"universe_path": args.universe, "symbols": tuple(args.symbols)}
    if args.action == "collect":
        if args.sdk_wheel is None or not args.allow_network:
            parser.error("collect requires --sdk-wheel and --allow-network")
        manifest = collect(args.sdk_wheel, output=args.output, short_slices=args.short_slices,
                           retry_transport=args.retry_transport, **selection)
    else:
        manifest = verify(args.output, **selection)
    print(json.dumps({"archived": len(manifest["files"]), "candidates": len(manifest["records"]),
                      "collection": manifest["collection"], "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
