"""Read-only checks of cached daily bars; never fetch, repair, or merge data."""
from __future__ import annotations

import hashlib
from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from qtrade.data.schema import BAR_COLUMNS, AdjustMode, normalize_symbol

_MAX_FILE_BYTES = 32 * 1024 * 1024
_MAX_FILE_ROWS = 100_000


def _read_snapshot(path: Path) -> tuple[pd.DataFrame, str]:
    # Read bounded bytes once so the fingerprint describes exactly what we inspect.
    with path.open("rb") as stream:
        raw = stream.read(_MAX_FILE_BYTES + 1)
    if len(raw) > _MAX_FILE_BYTES:
        raise ValueError("cache file exceeds 32 MiB audit limit")
    parquet = pq.ParquetFile(BytesIO(raw))
    if parquet.metadata.num_rows > _MAX_FILE_ROWS:
        raise ValueError("cache file exceeds 100000 row audit limit")
    return parquet.read().to_pandas(), hashlib.sha256(raw).hexdigest()


def _inspect_frame(
    frame: pd.DataFrame, *, symbol: str, adjust: AdjustMode, start: date, end: date,
) -> tuple[dict[str, Any], pd.DataFrame]:
    result: dict[str, Any] = {"rows": len(frame), "errors": [], "warnings": []}
    missing = sorted(set(BAR_COLUMNS) - set(frame.columns))
    if missing:
        result["errors"].append(f"missing_columns:{','.join(missing)}")
        return result, pd.DataFrame()
    dates = pd.to_datetime(frame["date"], errors="coerce")
    if dates.dt.tz is not None:
        result["errors"].append("timezone_aware_daily_dates_not_normalized")
        return result, pd.DataFrame()
    if dates.isna().any():
        result["errors"].append("invalid_dates")
    if not dates.equals(dates.dt.normalize()):
        result["errors"].append("non_midnight_daily_dates")
    if not dates.is_monotonic_increasing:
        result["errors"].append("dates_not_sorted")
    if dates.duplicated().any():
        result["errors"].append("duplicate_dates")
    if not frame["symbol"].eq(symbol).fillna(False).all():
        result["errors"].append("symbol_mismatch")
    if not frame["adjust"].eq(adjust).fillna(False).all():
        result["errors"].append("adjust_mismatch")
    result["cache_start"] = dates.min().date().isoformat() if dates.notna().any() else None
    result["cache_end"] = dates.max().date().isoformat() if dates.notna().any() else None
    sample = frame.loc[dates.between(pd.Timestamp(start), pd.Timestamp(end))].copy()
    sample["date"] = dates.loc[sample.index]
    result["window_rows"] = len(sample)
    result["rows_by_year"] = {
        str(year): int(count) for year, count in sample.groupby(sample["date"].dt.year).size().items()
    }
    if sample.empty:
        result["errors"].append("empty_requested_window")
        return result, sample
    numbers = sample[["open", "high", "low", "close", "volume", "amount"]].apply(
        pd.to_numeric, errors="coerce",
    )
    prices = numbers[["open", "high", "low", "close"]]
    invalid = (
        ~np.isfinite(numbers).all(axis=1)
        | (prices <= 0).any(axis=1)
        | (numbers[["volume", "amount"]] < 0).any(axis=1)
        | (prices["high"] < prices.max(axis=1) - 1e-8)
        | (prices["low"] > prices.min(axis=1) + 1e-8)
    )
    result["invalid_ohlcva_rows"] = int(invalid.sum())
    result["zero_volume_rows"] = int((numbers["volume"] == 0).sum())
    if invalid.any():
        result["errors"].append("invalid_ohlcva")
    if result["zero_volume_rows"]:
        result["warnings"].append("zero_volume_requires_tradeability_review")
    if "source" not in frame or frame["source"].isna().any():
        result["warnings"].append("source_provenance_unavailable")
    if adjust != "none":
        result["warnings"].append("adjustment_basis_not_verified_by_adjust_column")
    return result, sample


def audit_daily_cache(
    *, cache_dir: str | Path, symbols: list[str], start: date, end: date,
    adjust: AdjustMode = "qfq",
) -> dict[str, Any]:
    """Inspect a fixed universe sequentially without opening databases or adapters.

    Peer dates are a coverage diagnostic, NOT an official exchange calendar.
    Missing dates are not filled and are not presumed to be data errors.
    """
    if start > end:
        raise ValueError("start must not be after end")
    if adjust not in {"qfq", "hfq", "none"}:
        raise ValueError("unsupported adjust mode")
    universe = list(dict.fromkeys(normalize_symbol(s) for s in symbols))
    if not 1 <= len(universe) <= 30:
        raise ValueError("audit requires 1-30 distinct symbols")
    root = Path(cache_dir).expanduser().resolve()
    records: list[dict[str, Any]] = []
    dates_by_symbol: dict[str, set[str]] = {}
    for symbol in universe:
        current = root / "bars" / symbol / "daily" / f"{adjust}.parquet"
        legacy = root / "bars" / symbol / f"{adjust}.parquet"
        selected = current if current.is_file() else legacy
        record: dict[str, Any] = {
            "symbol": symbol, "path": selected.relative_to(root).as_posix(),
            "sha256": None, "errors": [], "warnings": [],
        }
        dates_by_symbol[symbol] = set()
        if not selected.is_file():
            record["errors"].append("cache_missing")
            records.append(record)
            continue
        try:
            frame, record["sha256"] = _read_snapshot(selected)
            checks, sample = _inspect_frame(frame, symbol=symbol, adjust=adjust, start=start, end=end)
            record.update(checks)
            if not record["errors"]:
                dates_by_symbol[symbol] = set(sample["date"].dt.strftime("%Y-%m-%d"))
            if selected == legacy:
                record["warnings"].append("legacy_layout_selected_no_migration")
            elif legacy.is_file():
                old, old_hash = _read_snapshot(legacy)
                old_checks, old_sample = _inspect_frame(old, symbol=symbol, adjust=adjust, start=start, end=end)
                comparison: dict[str, Any] = {
                    "path": legacy.relative_to(root).as_posix(), "sha256": old_hash,
                    "errors": old_checks["errors"],
                }
                if not old_checks["errors"] and not record["errors"]:
                    overlap = sample[["date", "close"]].merge(
                        old_sample[["date", "close"]], on="date", suffixes=("_selected", "_legacy"),
                        validate="one_to_one",
                    )
                    delta = (overlap["close_selected"].astype(float) - overlap["close_legacy"].astype(float)).abs()
                    comparison.update({
                        "overlap_rows": len(overlap), "different_close_rows": int((delta > 1e-8).sum()),
                        "max_abs_close_difference": float(delta.max()) if len(delta) else None,
                    })
                    if (delta > 1e-8).any():
                        record["warnings"].append("legacy_close_differs_do_not_merge")
                record["legacy_comparison"] = comparison
        except Exception as exc:
            record["errors"].append(f"cache_inspection_failed:{type(exc).__name__}")
            dates_by_symbol[symbol] = set()
        records.append(record)

    union = set().union(*dates_by_symbol.values())
    common = set.intersection(*dates_by_symbol.values())
    for record in records:
        record["missing_vs_peer_dates"] = sorted(union - dates_by_symbol[record["symbol"]])
        if record["missing_vs_peer_dates"]:
            record["warnings"].append("missing_vs_peers_not_proof_of_missing_exchange_sessions")
    return {
        "schema": "daily_cache_audit_v1", "start": start.isoformat(), "end": end.isoformat(),
        "adjust": adjust, "symbol_count": len(universe),
        "peer_date_union_count": len(union), "common_date_count": len(common),
        "status": "blocked" if any(r["errors"] for r in records) else "review_required",
        "notes": [
            "Read-only audit: no downloads, database access, cache repair, orders, or LLM calls.",
            "Matching qfq flags and valid OHLC do not prove a consistent adjustment basis.",
            "Peer dates cannot detect dates absent from every symbol; exchange calendar review is still needed.",
            "No signal returns, IC, or strategy performance have been calculated.",
        ],
        "records": records,
    }
