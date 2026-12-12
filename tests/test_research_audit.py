"""Research audits must be bounded, offline, read-only, and explicit about gaps."""
from datetime import date
from hashlib import sha256

import pandas as pd
import pytest

from qtrade.data import research_audit
from qtrade.data.research_audit import audit_daily_cache


def _frame(symbol="000001.SZ"):
    return pd.DataFrame({
        "date": pd.to_datetime(["2023-01-03", "2023-01-04", "2023-01-05"]),
        "symbol": symbol, "adjust": "qfq", "open": [10., 11., 12.],
        "close": [10., 11., 12.], "high": [11., 12., 13.], "low": [9., 10., 11.],
        "volume": [100., 200., 300.], "amount": [1000., 2200., 3600.],
    })


def _save(root, frame, symbol="000001.SZ", legacy=False):
    path = root / "bars" / symbol
    if not legacy:
        path /= "daily"
    path.mkdir(parents=True, exist_ok=True)
    path /= "qfq.parquet"
    frame.to_parquet(path, index=False)
    return path


def _audit(root, symbols=None):
    return audit_daily_cache(
        cache_dir=root, symbols=symbols or ["000001.SZ"],
        start=date(2023, 1, 1), end=date(2023, 1, 31),
    )


def test_audit_uses_current_layout_without_merging_or_writing(tmp_path, monkeypatch):
    from qtrade.data.loader import DataLoader

    def forbidden(*args, **kwargs):
        raise AssertionError("audit must not use data loaders or download data")

    monkeypatch.setattr(DataLoader, "get_daily_bars", forbidden)
    old = _frame()
    old[["open", "high", "low", "close"]] *= .9
    paths = [_save(tmp_path, _frame()), _save(tmp_path, old, legacy=True)]
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in paths}
    report = _audit(tmp_path, ["000001", "000001.SZ"])
    record = report["records"][0]
    assert report["symbol_count"] == 1
    assert record["path"] == "bars/000001.SZ/daily/qfq.parquet"
    assert record["sha256"] == sha256(before[paths[0]][0]).hexdigest()
    assert record["legacy_comparison"]["different_close_rows"] == 3
    assert "legacy_close_differs_do_not_merge" in record["warnings"]
    assert "adjustment_basis_not_verified_by_adjust_column" in record["warnings"]
    assert report["status"] == "review_required"
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in paths} == before
    assert sorted(tmp_path.rglob("*.parquet")) == sorted(paths)


def test_missing_peer_dates_are_not_filled_or_called_exchange_errors(tmp_path):
    _save(tmp_path, _frame())
    _save(tmp_path, _frame("600519.SH").iloc[[0, 2]], symbol="600519.SH", legacy=True)
    result = _audit(tmp_path, ["000001", "600519"])
    assert result["peer_date_union_count"] == 3
    assert result["common_date_count"] == 2
    record = result["records"][1]
    assert record["missing_vs_peer_dates"] == ["2023-01-04"]
    assert record["errors"] == []
    assert "legacy_layout_selected_no_migration" in record["warnings"]
    assert not (tmp_path / "bars/600519.SH/daily").exists()


@pytest.mark.parametrize("problem,expected", [
    ("duplicate", "duplicate_dates"),
    ("adjust", "adjust_mismatch"),
    ("symbol", "symbol_mismatch"),
    ("negative", "invalid_ohlcva"),
    ("infinite", "invalid_ohlcva"),
    ("ohlc", "invalid_ohlcva"),
    ("unordered", "dates_not_sorted"),
    ("timezone", "timezone_aware_daily_dates_not_normalized"),
    ("intraday", "non_midnight_daily_dates"),
])
def test_audit_blocks_bad_data_without_repair(tmp_path, problem, expected):
    frame = _frame()
    if problem == "duplicate":
        frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    elif problem in {"adjust", "symbol"}:
        frame.loc[0, problem] = "bad"
    elif problem == "negative":
        frame.loc[0, "volume"] = -1
    elif problem == "infinite":
        frame.loc[0, "amount"] = float("inf")
    elif problem == "ohlc":
        frame.loc[0, "high"] = 1
    elif problem == "unordered":
        frame = frame.iloc[::-1]
    elif problem == "timezone":
        frame["date"] = frame["date"].dt.tz_localize("Asia/Shanghai")
    elif problem == "intraday":
        frame["date"] += pd.Timedelta(hours=15)
    path = _save(tmp_path, frame)
    before = path.read_bytes()
    result = _audit(tmp_path)
    assert result["status"] == "blocked"
    assert expected in result["records"][0]["errors"]
    assert path.read_bytes() == before


def test_missing_file_does_not_create_cache_or_fallback(tmp_path):
    root = tmp_path / "nonexistent"
    result = _audit(root)
    assert result["status"] == "blocked"
    assert result["records"][0]["errors"] == ["cache_missing"]
    assert not root.exists()


def test_unreadable_current_file_does_not_silently_fallback(tmp_path):
    current = _save(tmp_path, _frame())
    _save(tmp_path, _frame(), legacy=True)
    current.write_bytes(b"not parquet")
    result = _audit(tmp_path)
    assert result["status"] == "blocked"
    assert result["records"][0]["path"].endswith("daily/qfq.parquet")


def test_zero_volume_is_flagged_not_automatically_dropped(tmp_path):
    frame = _frame()
    frame.loc[1, ["volume", "amount"]] = 0
    _save(tmp_path, frame)
    result = _audit(tmp_path)
    record = result["records"][0]
    assert record["window_rows"] == 3
    assert record["zero_volume_rows"] == 1
    assert "zero_volume_requires_tradeability_review" in record["warnings"]


def test_resource_limits_block_before_full_table_read(tmp_path, monkeypatch):
    _save(tmp_path, _frame())
    monkeypatch.setattr(research_audit, "_MAX_FILE_ROWS", 2)
    result = _audit(tmp_path)
    assert result["status"] == "blocked"
    assert "cache_inspection_failed:ValueError" in result["records"][0]["errors"]
    with pytest.raises(ValueError, match="1-30"):
        _audit(tmp_path, [f"{n:06d}.SZ" for n in range(31)])
