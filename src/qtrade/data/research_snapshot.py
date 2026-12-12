"""Bounded, fingerprint-checked offline inputs for a frozen research study."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from qtrade.data.research_audit import _inspect_frame, _read_snapshot
from qtrade.data.schema import normalize_symbol


def research_sessions(calendar: dict[str, Any], *, start: date, end: date) -> pd.DatetimeIndex:
    """Build only years covered by the cited research calendar; no fallback."""
    if start > end or end.year - start.year > 10:
        raise ValueError("invalid or oversized calendar range")
    if (calendar.get("schema") != "research_exchange_calendar_v1"
            or calendar.get("timezone") != "Asia/Shanghai"
            or calendar.get("weekend_closed") is not True
            or set(calendar.get("exchanges", [])) != {"SH", "SZ"}):
        raise ValueError("unsupported research calendar")
    result = pd.DatetimeIndex([])
    for year in range(start.year, end.year + 1):
        entry = calendar.get("years", {}).get(str(year))
        if not entry or not entry.get("sources"):
            raise ValueError(f"no verified research calendar for {year}")
        days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="B")
        for first, last in entry["closures"]:
            a, b = pd.Timestamp(first), pd.Timestamp(last)
            if a.year != year or b.year != year or a > b:
                raise ValueError("invalid calendar closure")
            days = days[~((days >= a) & (days <= b))]
        if len(days) != entry["session_count"]:
            raise ValueError(f"calendar session count mismatch: {year}")
        result = result.append(days)
    return result[(result >= pd.Timestamp(start)) & (result <= pd.Timestamp(end))]


def load_frozen_daily_bars(
    *, cache_dir: str | Path, snapshot: dict[str, Any], symbols: list[str],
    start: date, end: date, max_rows: int = 100_000,
) -> dict[str, pd.DataFrame]:
    """Return only the requested dates from exactly the audited files.

    Full file bytes are hashed, but later dates never leave this data boundary.
    There is no loader fallback, network refresh, cache migration, or database IO.
    """
    if not 1 <= len(symbols) <= 30 or not 1 <= max_rows <= 100_000:
        raise ValueError("research input exceeds resource limits")
    if len(set(symbols)) != len(symbols) or any(normalize_symbol(s) != s for s in symbols):
        raise ValueError("symbols must be unique and normalized")
    if (snapshot.get("schema") != "daily_cache_audit_v1" or snapshot.get("status") == "blocked"
            or snapshot.get("adjust") != "qfq"):
        raise ValueError("a non-blocked qfq audit snapshot is required")
    if not date.fromisoformat(snapshot["start"]) <= start <= end <= date.fromisoformat(snapshot["end"]):
        raise ValueError("requested dates are outside the audited range")
    records = snapshot["records"]
    if len(records) != len(symbols) or {r["symbol"] for r in records} != set(symbols):
        raise ValueError("universe differs from audit snapshot")
    root = Path(cache_dir).expanduser().resolve()
    frames: dict[str, pd.DataFrame] = {}
    total_rows = 0
    for record in records:
        symbol = record["symbol"]
        allowed_paths = {f"bars/{symbol}/daily/qfq.parquet", f"bars/{symbol}/qfq.parquet"}
        if record["path"] not in allowed_paths or record.get("errors"):
            raise ValueError(f"invalid audited input: {symbol}")
        path = (root / record["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("snapshot path escapes cache directory")
        frame, digest = _read_snapshot(path)
        if digest != record["sha256"]:
            raise ValueError(f"cache fingerprint changed: {symbol}; do not overwrite the study baseline")
        checks, sample = _inspect_frame(frame, symbol=symbol, adjust="qfq", start=start, end=end)
        if checks["errors"]:
            raise ValueError(f"invalid daily input {symbol}: {checks['errors']}")
        total_rows += len(sample)
        if total_rows > max_rows:
            raise ValueError("research input exceeds row budget")
        frames[symbol] = sample.reset_index(drop=True)
    return frames
