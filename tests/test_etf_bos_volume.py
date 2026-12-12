from __future__ import annotations

import gzip
import json
from datetime import datetime, time, timedelta
from decimal import Decimal as D
from hashlib import sha256
from pathlib import Path

import pytest

from qtrade.backtest.etf_bos import replay, verify_daily_bands
from qtrade.data.research_etf_minutes import (
    BAR_ENDS,
    ETF_SYMBOLS,
    FIELDS,
    SHANGHAI,
    EtfBar,
    load_etf_archive,
)
from qtrade.execution.research_etf_fills import affordable_units, daily_band, etf_fee, exit_levels
from qtrade.strategies.research_etf_bos import BosSignal, scan_upward_bos


def bar(end: str, op="10", hi="10", lo="10", cl="10", volume=10_000_000) -> EtfBar:
    at = datetime.fromisoformat(end).replace(tzinfo=SHANGHAI)
    return EtfBar(at, D(op), D(hi), D(lo), D(cl), volume)


PRIOR = bar("2026-01-05T15:00")
CONFIRM = bar("2026-01-06T10:00", "10", "10.95", "9.1", "10.01")


def intent(signal_bar=CONFIRM, volumes=(100_000, 200_000, 300_000)) -> BosSignal:
    ts = signal_bar.end
    return BosSignal(
        ts,
        ts - timedelta(minutes=15),
        ts - timedelta(minutes=5),
        D("10.000"),
        signal_bar.close,
        volumes,
    )


def test_swing_is_confirmed_before_break_and_used_only_once() -> None:
    start = datetime(2026, 1, 5, 9, 35, tzinfo=SHANGHAI)
    ohlc = [
        ("10.10", "9.90", "10.00"),
        ("10.20", "9.96", "10.15"),
        ("10.40", "10.05", "10.25"),
        ("10.25", "9.90", "10.10"),
        ("10.15", "9.80", "9.95"),
        ("10.30", "9.95", "10.23"),
        ("10.50", "10.02", "10.35"),
        ("10.32", "10.00", "10.10"),
        ("10.25", "9.90", "10.10"),
        ("10.30", "10.05", "10.20"),
        ("10.42", "10.12", "10.32"),
        ("10.53", "10.25", "10.52"),
        ("10.56", "10.31", "10.54"),
        ("10.46", "10.20", "10.45"),
        ("10.64", "10.28", "10.62"),
    ]
    bars = tuple(
        EtfBar(start + timedelta(minutes=5 * i), D(close), D(high), D(low), D(close), 2000 + i)
        for i, (high, low, close) in enumerate(ohlc)
    )
    assert scan_upward_bos(bars[:11]) == ()
    (signal,) = scan_upward_bos(bars)
    assert scan_upward_bos(bars[:12]) == (signal,)
    assert signal.confirmed_at == bars[11].end
    assert signal.prior_high_at == bars[6].end
    assert signal.prior_high_confirmed_at == bars[8].end
    assert signal.prior_high == D("10.5") and signal.increasing

    across_dates = tuple(
        EtfBar(
            b.end + timedelta(days=1) if i >= 11 else b.end,
            b.open,
            b.high,
            b.low,
            b.close,
            b.volume,
        )
        for i, b in enumerate(bars)
    )
    assert scan_upward_bos(across_dates) == ()


def test_fixed_percentage_triggers_commission_and_lot_cap() -> None:
    assert exit_levels(D("10.005")) == (D("9.804"), D("10.506"))
    assert etf_fee(D("10000")) == D("5.00") and etf_fee(D("40000")) == D("10.00")
    assert daily_band(D("0.455")) == (D("0.410"), D("0.501"))
    assert affordable_units(D("10.005"), D("10000"), 1_000_000) == 900
    assert affordable_units(D("10.005"), D("10000"), 49_999) == 400


def test_next_open_stop_first_and_exact_cost_reconciliation() -> None:
    nxt = bar("2026-01-06T10:05", "10", "10.70", "9.70", "10.30")
    outcome = replay((PRIOR, CONFIRM, nxt), (intent(),), require_increasing=True)
    (trade,) = outcome["trades"]
    assert trade["entry_at"] == CONFIRM.end and trade["entry"]["reference"] == nxt.open
    assert trade["entry"]["price"] == D("10.005")
    assert trade["reason"] == "stop" and trade["ambiguous_stop_first"]
    assert trade["exit"]["reference"] == trade["stop"] == D("9.804")
    assert trade["exit"]["price"] == D("9.799")
    assert trade["fees"] == D("10") and trade["modeled_slippage"] == D("9")
    assert trade["net_pnl"] == D("-195.40")
    assert outcome["equity"][-1][1] == D("99804.60")
    assert outcome["summary"]["stop_first_count"] == 1


def test_arm_difference_is_only_volume_and_time_exit_is_at_open() -> None:
    nxt = bar("2026-01-06T10:05", "10", "10.20", "9.90", "10.10")
    tail = bar("2026-01-06T14:55", "10.10", "10.90", "9.50", "10.50")
    rows = (PRIOR, CONFIRM, nxt, tail)
    signals = (intent(volumes=(200_000, 200_000, 300_000)),)
    (trade,) = replay(rows, signals, require_increasing=False)["trades"]
    assert trade["reason"] == "time" and trade["exit_at_open"].time() == time(14, 50)
    assert trade["exit"]["reference"] == tail.open and not trade["ambiguous_stop_first"]
    assert replay(rows, signals, require_increasing=True)["trades"] == []


def test_target_and_downward_gap() -> None:
    buy = bar("2026-01-06T10:05", "10", "10.10", "9.90", "10.00")
    for op, hi, lo, reason, reference in (
        ("10", "10.60", "9.90", "target", "10.506"),
        ("9.70", "10.60", "9.68", "stop", "9.70"),
    ):
        tail = bar("2026-01-06T10:10", op, hi, lo, op)
        (trade,) = replay((PRIOR, CONFIRM, buy, tail), (intent(),), require_increasing=False)[
            "trades"
        ]
        assert trade["reason"] == reason and trade["exit"]["reference"] == D(reference)
        assert not trade["ambiguous_stop_first"]


def test_limits_reject_buy_and_defer_sell_without_fake_liquidation() -> None:
    queued = bar("2026-01-06T10:05", "11", "11", "11", "11")
    summary = replay((PRIOR, CONFIRM, queued), (intent(),), require_increasing=False)["summary"]
    assert summary["skip_counts"] == {"buy_limit_queue": 1}
    buy = bar("2026-01-06T10:05")
    down = bar("2026-01-06T10:10", "9", "9", "9", "9")
    rows = (PRIOR, CONFIRM, buy, down)
    with pytest.raises(ValueError, match="could not flatten"):
        replay(rows, (intent(),), require_increasing=False)
    thawed = bar("2026-01-06T10:15", "9.10", "9.10", "9.10", "9.10")
    (trade,) = replay((*rows, thawed), (intent(),), require_increasing=False)["trades"]
    assert trade["reason"] == "stop" and trade["deferred_sell_bars"] == 1
    assert trade["exit"]["reference"] == D("9.10")
    with pytest.raises(ValueError, match="outside modeled"):
        verify_daily_bands((PRIOR, bar("2026-01-06T09:35", hi="11.01")))


def test_prior_close_interval_audits_point_mismatch_but_disallows_uncertain_fill() -> None:
    prior = bar("2026-01-05T15:00", hi="10.005", lo="9.995")
    buy_near_limit = bar("2026-01-06T10:05", "8.998", "8.999", "8.997", "8.998")
    rows = (prior, CONFIRM, buy_near_limit)
    assert verify_daily_bands(rows) == ["2026-01-06"]
    result = replay(rows, (intent(),), require_increasing=False)
    assert result["summary"]["skip_counts"] == {"buy_limit_queue": 1}


def test_signal_cannot_cross_lunch_or_be_bought_after_cutoff() -> None:
    lunch = bar("2026-01-06T11:30")
    late = bar("2026-01-06T14:45")
    result = replay(
        (PRIOR, lunch, bar("2026-01-06T13:05"), late, bar("2026-01-06T14:50")),
        (intent(lunch), intent(late)),
        require_increasing=False,
    )
    assert result["summary"]["skip_counts"] == {"no_contiguous_next_bar": 1, "entry_cutoff": 1}


def test_archive_hash_scope_and_bar_grid(tmp_path: Path) -> None:
    day = "2026-01-05"
    manifest = {
        "schema": "etf_5min_research_snapshot_v1",
        "status": "complete",
        "source": {"name": "BaoStock"},
        "scope": {
            "symbols": ETF_SYMBOLS,
            "market": "SSE",
            "frequency": "5min",
            "start_date": day,
            "end_date": day,
            "adjustflag": "3",
        },
        "calendar": {"session_dates": [day], "session_count": 1},
        "timestamps": {
            "timezone": SHANGHAI.key,
            "expected_bar_ends": [t.isoformat() for t in BAR_ENDS],
        },
        "files": {},
        "quality": {"amount_volume_price_check": "flagged"},
    }
    for symbol in ETF_SYMBOLS:
        code = f"sh.{symbol[:6]}"
        rows = [
            [
                day,
                "20260105" + clock.strftime("%H%M%S") + "000",
                code,
                "10.000",
                "10.010",
                "10.000",
                "10.005",
                "3000000",
                "0",
                "3",
            ]
            for clock in BAR_ENDS
        ]
        raw = {
            "schema": "baostock_etf_5min_bars_v1",
            "provider": "BaoStock",
            "symbol": symbol,
            "vendor_code": code,
            "frequency": "5min",
            "adjustflag": "3",
            "market_timezone": SHANGHAI.key,
            "fields": FIELDS,
            "rows": rows,
        }
        filename = f"{symbol}.json.gz"
        payload = gzip.compress(json.dumps(raw).encode())
        (tmp_path / filename).write_bytes(payload)
        manifest["files"][symbol] = {"file": filename, "sha256": sha256(payload).hexdigest()}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    assert all(len(rows) == 48 for rows in load_etf_archive(tmp_path).bars.values())
    (tmp_path / filename).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_etf_archive(tmp_path)
    raw["rows"][1] = raw["rows"][0]
    payload = gzip.compress(json.dumps(raw).encode())
    (tmp_path / filename).write_bytes(payload)
    manifest["files"][symbol]["sha256"] = sha256(payload).hexdigest()
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="duplicate or unexpected bar"):
        load_etf_archive(tmp_path)
