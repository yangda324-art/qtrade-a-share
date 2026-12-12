"""Independent raw-price evidence for offline research, never a trading feed."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from qtrade.data.research_audit import _inspect_frame
from qtrade.data.schema import normalize_symbol

EVIDENCE_URL = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"
MAX_BYTES = 2 * 1024 * 1024
PRICE_TOLERANCE = .015  # Diagnostic tolerance in qfq price units, NOT a fill tolerance.
PRICE_COLUMNS = ["open", "close", "high", "low"]


def _provider_symbol(symbol: str) -> str:
    if normalize_symbol(symbol) != symbol or symbol[-2:] not in {"SH", "SZ"}:
        raise ValueError("only normalized SH/SZ symbols supported")
    return symbol[-2:].lower() + symbol[:6]


class TencentResearchSource:
    """Explicit bounded public-data adapter, independent of production settings/IO."""

    def __init__(self, session: requests.Session | None = None) -> None:
        self.session = session if session is not None else requests.Session()

    def fetch(self, symbol: str, start: date, end: date) -> tuple[bytes, dict[str, Any]]:
        if start > end or (end - start).days > 1000:
            raise ValueError("invalid or oversized evidence window")
        params = {"param": f"{_provider_symbol(symbol)},day,{start},{end},640,"}
        started = time.monotonic()
        with self.session.get(EVIDENCE_URL, params=params, timeout=(4, 12), stream=True) as response:
            response.raise_for_status()
            chunks, size = [], 0
            for chunk in response.iter_content(chunk_size=65536):
                size += len(chunk)
                if size > MAX_BYTES or time.monotonic() - started > 25:
                    raise ValueError("response exceeds evidence budget")
                chunks.append(chunk)
            raw = b"".join(chunks)
        return raw, {
            "url": EVIDENCE_URL, "params": params,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "response_sha256": hashlib.sha256(raw).hexdigest(), "response_bytes": len(raw),
        }


def parse_raw_evidence(
    raw: bytes, *, symbol: str, start: date, end: date,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Read only raw daily rows in scope; never use adjusted fallback or quote metadata."""
    if len(raw) > MAX_BYTES:
        raise ValueError("oversized evidence payload")
    payload = json.loads(raw)
    if not isinstance(payload, dict) or payload.get("code") != 0:
        raise ValueError("provider error or unknown response status")
    block = payload.get("data", {}).get(_provider_symbol(symbol), {})
    rows = block.get("day")
    if not isinstance(rows, list) or not 1 <= len(rows) <= 640:
        raise ValueError("missing raw day array; no qfq fallback")
    bars, events = [], []
    for row in rows:
        if not isinstance(row, list) or len(row) < 7:
            raise ValueError("malformed daily row or missing event metadata")
        day = date.fromisoformat(row[0])
        if not start <= day <= end:
            continue
        prices = [float(value) for value in row[1:6]]
        bars.append({
            "date": pd.Timestamp(day), "open": prices[0], "close": prices[1],
            "high": prices[2], "low": prices[3], "volume": prices[4] * 100,
            "amount": 0., "symbol": symbol, "adjust": "none",
        })
        metadata = row[6]
        if not isinstance(metadata, dict):
            raise ValueError("unknown corporate-action metadata")
        if metadata:
            if metadata.get("cqr") != day.isoformat():
                raise ValueError("corporate-action date differs from daily row")
            cash = None
            if metadata.get("fh_sh") not in (None, ""):
                cash = float(metadata["fh_sh"]) / 10
                if not math.isfinite(cash) or cash < 0:
                    raise ValueError("invalid cash distribution")
            events.append({
                "symbol": symbol, "ex_date": day.isoformat(),
                "provider_cash_per_share": cash,
                "share_multiplier": None, "reference_cash_per_share": None,
                "announcement_date": None, "status": "provider_hint_not_verified",
                "provider_metadata": metadata,
            })
    frame = pd.DataFrame(bars)
    checks, frame = _inspect_frame(frame, symbol=symbol, adjust="none", start=start, end=end)
    if checks["errors"]:
        raise ValueError(f"invalid raw evidence: {checks['errors']}")
    return frame.reset_index(drop=True), events


def read_response(bundle: Path, record: dict[str, Any]) -> bytes:
    """Verify the archived response; bounded decompression, no refresh or fallback."""
    expected = f"{record['symbol']}.json.gz"
    if record.get("file") != expected:
        raise ValueError("unexpected evidence filename")
    path = (bundle / expected).resolve()
    if not path.is_relative_to(bundle.resolve()) or path.stat().st_size > MAX_BYTES:
        raise ValueError("invalid evidence path or size")
    with gzip.open(path, "rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES or hashlib.sha256(raw).hexdigest() != record["response_sha256"]:
        raise ValueError("evidence fingerprint mismatch or oversized response")
    return raw


def adjustment_segments(
    raw: pd.DataFrame, adjusted: pd.DataFrame, events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Fit qfq = a*raw+b between event hints, only as a consistency diagnostic.

    This is data reconciliation, not factor fitting or an adjustment correction.
    All four OHLC fields share a mapping; nothing is replaced by fitted values.
    """
    joined = raw[["date", *PRICE_COLUMNS]].merge(
        adjusted[["date", *PRICE_COLUMNS]], on="date", validate="one_to_one",
        suffixes=("_raw", "_qfq"),
    )
    boundaries = np.array(sorted(pd.Timestamp(e["ex_date"]).value for e in events), dtype=np.int64)
    segments = np.searchsorted(boundaries, joined.date.to_numpy(dtype="datetime64[ns]").astype(np.int64), side="right")
    result = []
    for _, part in joined.groupby(segments):
        x = part[[f"{c}_raw" for c in PRICE_COLUMNS]].to_numpy(dtype=float).ravel()
        y = part[[f"{c}_qfq" for c in PRICE_COLUMNS]].to_numpy(dtype=float).ravel()
        item = {"start": part.date.min().date().isoformat(), "end": part.date.max().date().isoformat(),
                "sessions": len(part), "a": None, "b": None, "max_residual": None,
                "status": "insufficient_price_variation"}
        if len(part) >= 2 and np.ptp(x) >= .01:
            center = float(x.mean())
            a, centered_b = np.linalg.lstsq(np.column_stack([x - center, np.ones(len(x))]), y, rcond=None)[0]
            b = centered_b - a * center
            residual = float(np.max(np.abs(y - (a * x + b))))
            item.update(a=float(a), b=float(b), max_residual=residual,
                        status="affine_consistent_not_verified" if a > 0 and residual <= PRICE_TOLERANCE else "review_required")
        result.append(item)
    return result


def reviewed_action_checks(
    events: list[dict[str, Any]], segments: list[dict[str, Any]], reviews: list[dict[str, Any]],
    *, symbol: str,
) -> list[dict[str, Any]]:
    """Use declared cash and reference cash separately; never infer shares from prose."""
    checks = []
    hints = {e["ex_date"]: e for e in events}
    for review in reviews:
        if review["symbol"] != symbol:
            continue
        day = review["ex_date"]
        if not review.get("source") or not review["announcement_date"] <= day:
            raise ValueError("review requires a timely primary source")
        for field in ("cash_per_share", "reference_cash_per_share", "share_multiplier"):
            if not math.isfinite(review[field]) or review[field] < 0:
                raise ValueError("invalid reviewed action amount")
        if review["share_multiplier"] <= 0:
            raise ValueError("invalid reviewed share multiplier")
        hint = hints.get(day)
        before = next((s for s in reversed(segments) if s["end"] < day), None)
        after = next((s for s in segments if s["start"] == day), None)
        check = {**review, "provider_hint_found": hint is not None,
                 "provider_cash_matches": bool(hint and hint["provider_cash_per_share"] is not None
                                               and abs(hint["provider_cash_per_share"] - review["cash_per_share"]) <= .0001),
                 "implied_share_multiplier": None, "implied_reference_cash": None,
                 "mapping_check": "unavailable"}
        if (before and after and before["status"] == after["status"] == "affine_consistent_not_verified"):
            implied_shares = after["a"] / before["a"]
            implied_cash = (after["b"] - before["b"]) / before["a"]
            # Coefficient/rounding errors propagate into the inferred cash amount.
            cash_tolerance = 2 * PRICE_TOLERANCE / before["a"]
            compatible = (abs(implied_shares - review["share_multiplier"]) <= .01
                          and abs(implied_cash - review["reference_cash_per_share"]) <= cash_tolerance)
            check.update(implied_share_multiplier=float(implied_shares), implied_reference_cash=float(implied_cash),
                         mapping_check="compatible_not_verified" if compatible else "review_required")
        checks.append(check)
    return checks


def audit_research_evidence(
    *, plan: dict[str, Any], manifest: dict[str, Any], bundle: Path,
    adjusted: dict[str, pd.DataFrame], sessions: pd.DatetimeIndex, reviews: list[dict[str, Any]],
) -> dict[str, Any]:
    """No strategy metrics, no holdout analysis and no execution permission."""
    start, end = date.fromisoformat(plan["data_start"]), date.fromisoformat(plan["periods"]["validation"]["end"])
    if (manifest.get("schema") != "raw_research_evidence_v1" or manifest.get("start") != str(start)
            or manifest.get("end") != str(end) or manifest.get("symbols") != plan["symbols"]):
        raise ValueError("evidence scope differs from frozen training/validation plan")
    records = manifest["records"]
    if len(records) != len(plan["symbols"]) or {r["symbol"] for r in records} != set(plan["symbols"]):
        raise ValueError("evidence universe is incomplete")
    expected = sessions[(sessions >= pd.Timestamp(start)) & (sessions <= pd.Timestamp(end))]
    out = []
    for record in records:
        symbol = record["symbol"]
        item: dict[str, Any] = {"symbol": symbol, "errors": [], "rows": 0}
        try:
            if record.get("error"):
                raise ValueError(record["error"])
            raw, events = parse_raw_evidence(read_response(bundle, record), symbol=symbol, start=start, end=end)
            dates = pd.DatetimeIndex(raw.date)
            missing = expected.difference(dates).strftime("%Y-%m-%d").tolist()
            extra = dates.difference(expected).strftime("%Y-%m-%d").tolist()
            if missing or extra or (raw.volume <= 0).any():
                item["errors"].append("incomplete_calendar_or_zero_volume")
            prior = adjusted[symbol]
            prior = prior[prior.date.between(pd.Timestamp(start), pd.Timestamp(end))]
            if not pd.DatetimeIndex(prior.date).equals(expected):
                item["errors"].append("frozen_qfq_calendar_incomplete")
            segments = adjustment_segments(raw, prior, events)
            checks = reviewed_action_checks(events, segments, reviews, symbol=symbol)
            item.update(rows=len(raw), missing_sessions=missing, extra_dates=extra,
                        zero_volume_rows=int((raw.volume <= 0).sum()),
                        corporate_action_hints=events, adjustment_segments=segments, reviewed_actions=checks,
                        historical_st_status="unknown", exchange_limit_prices="unavailable",
                        suspension_status="not_inferred_from_daily_volume")
        except (ValueError, KeyError, TypeError, OSError) as exc:
            item["errors"].append(f"{type(exc).__name__}: {exc}")
        out.append(item)
    return {
        "schema": "raw_research_evidence_audit_v1", "status": "research_only_not_execution_ready",
        "start": str(start), "end": str(end), "reserved_test_evaluated": False,
        "raw_rows": sum(r["rows"] for r in out), "symbols_with_errors": sum(bool(r["errors"]) for r in out),
        "corporate_action_hints": sum(len(r.get("corporate_action_hints", [])) for r in out),
        "reviewed_action_count": sum(len(r.get("reviewed_actions", [])) for r in out),
        "blocks": ["full_corporate_action_history_unverified", "historical_st_and_listing_status_missing",
                   "exchange_reference_and_limit_prices_missing", "intraday_tradeability_not_established",
                   "point_in_time_total_return_not_constructed"],
        "affine_price_tolerance": PRICE_TOLERANCE, "records": out,
    }
