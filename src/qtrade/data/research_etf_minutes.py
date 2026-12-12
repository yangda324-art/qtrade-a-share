"""Read-only loader for the archived Shanghai ETF five-minute research bars."""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo

SHANGHAI = ZoneInfo("Asia/Shanghai")
FIVE_MINUTES = timedelta(minutes=5)
ETF_TICK = Decimal("0.001")
ETF_SYMBOLS = ("518880.SH", "513130.SH")
FIELDS = ("date", "time", "code", "open", "high", "low", "close", "volume", "amount", "adjustflag")
BAR_ENDS = tuple(time(*divmod(minute, 60)) for minute in (*range(575, 691, 5), *range(785, 901, 5)))


@dataclass(frozen=True)
class EtfBar:
    end: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: int

    @property
    def start(self) -> datetime:
        return self.end - FIVE_MINUTES


@dataclass(frozen=True)
class EtfArchive:
    sessions: tuple[date, ...]
    bars: dict[str, tuple[EtfBar, ...]]
    hashes: dict[str, str]
    amount_quality: str


def _read_bars(blob: bytes, symbol: str, sessions: tuple[date, ...]) -> tuple[EtfBar, ...]:
    raw = json.loads(gzip.decompress(blob))
    code = "sh." + symbol.split(".")[0]
    if (
        raw["schema"] != "baostock_etf_5min_bars_v1"
        or raw["provider"] != "BaoStock"
        or raw["symbol"] != symbol
        or raw["vendor_code"] != code
        or raw["frequency"] != "5min"
        or raw["adjustflag"] != "3"
        or raw["market_timezone"] != SHANGHAI.key
        or tuple(raw["fields"]) != FIELDS
    ):
        raise ValueError(f"Unexpected archive identity/schema: {symbol}")

    rows = raw["rows"]
    if len(rows) != len(sessions) * len(BAR_ENDS):
        raise ValueError(f"Unexpected bar count: {symbol}")
    expected = (datetime.combine(day, clock, SHANGHAI) for day in sessions for clock in BAR_ENDS)
    result = []
    for row, end in zip(rows, expected, strict=True):
        day, stamp, vendor_code, op, hi, lo, cl, vol, _amount, adjust = row
        if (day, stamp, vendor_code, adjust) != (
            end.date().isoformat(),
            end.strftime("%Y%m%d%H%M%S") + "000",
            code,
            "3",
        ):
            raise ValueError(f"Missing, duplicate or unexpected bar: {symbol} {end.isoformat()}")
        prices = tuple(map(Decimal, (op, hi, lo, cl)))
        if any(not p.is_finite() or p <= 0 or p % ETF_TICK for p in prices):
            raise ValueError(f"Invalid ETF price grid: {symbol} {stamp}")
        opened, high, low, close = prices
        volume = int(vol)
        if volume <= 0 or not low <= min(opened, close) <= max(opened, close) <= high:
            raise ValueError(f"Invalid ETF activity or OHLC: {symbol} {stamp}")
        result.append(EtfBar(end, opened, high, low, close, volume))
    return tuple(result)


def load_etf_archive(directory: Path) -> EtfArchive:
    """Verify the existing raw archive, without fixing or filling any records."""
    manifest_bytes = (directory / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    scope = manifest["scope"]
    sessions = tuple(map(date.fromisoformat, manifest["calendar"]["session_dates"]))
    if (
        manifest["schema"] != "etf_5min_research_snapshot_v1"
        or manifest["status"] != "complete"
        or manifest["source"]["name"] != "BaoStock"
        or tuple(scope["symbols"]) != ETF_SYMBOLS
        or scope["adjustflag"] != "3"
        or scope["market"] != "SSE"
        or scope["frequency"] != "5min"
        or not 0 < len(sessions) <= 250
        or tuple(sorted(set(sessions))) != sessions
        or (sessions[0].isoformat(), sessions[-1].isoformat())
        != (scope["start_date"], scope["end_date"])
        or len(sessions) != manifest["calendar"]["session_count"]
        or manifest["timestamps"]["timezone"] != SHANGHAI.key
        or tuple(map(time.fromisoformat, manifest["timestamps"]["expected_bar_ends"])) != BAR_ENDS
    ):
        raise ValueError("Unexpected archived ETF scope/calendar")

    hashes = {"manifest.json": sha256(manifest_bytes).hexdigest()}
    bars = {}
    for symbol in ETF_SYMBOLS:
        filename = f"{symbol}.json.gz"
        record = manifest["files"][symbol]
        if record["file"] != filename:
            raise ValueError(f"Unexpected archive filename: {symbol}")
        blob = (directory / filename).read_bytes()
        digest = sha256(blob).hexdigest()
        if digest != record["sha256"]:
            raise ValueError(f"Archive hash mismatch: {symbol}")
        hashes[filename] = digest
        bars[symbol] = _read_bars(blob, symbol, sessions)
    return EtfArchive(sessions, bars, hashes, manifest["quality"]["amount_volume_price_check"])
