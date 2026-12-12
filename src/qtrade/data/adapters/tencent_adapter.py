"""Tencent market-data fallback for A-share quotes and K-lines."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from typing import Any

import pandas as pd
import requests

from qtrade.core.config import get_settings
from qtrade.core.exceptions import DataError
from qtrade.core.time import MARKET_TZ, utcnow
from qtrade.data.adapters.base import (
    QUOTE_STALE_MISSING_SOURCE_TIMESTAMP,
    QUOTE_STALE_SOURCE_TIMESTAMP_FUTURE,
    QUOTE_STALE_SOURCE_TIMESTAMP_OLD,
    DataAdapter,
    Quote,
)
from qtrade.data.http import create_market_data_session
from qtrade.data.schema import AdjustMode, normalize_symbol, split_symbol

_QUOTE_URL = "https://qt.gtimg.cn/q"
_FQ_KLINE_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
_RAW_KLINE_URL = "https://web.ifzq.gtimg.cn/appstock/app/kline/kline"
_MINUTE_KLINE_URL = "https://ifzq.gtimg.cn/appstock/app/kline/mkline"
_LONG_KLINE_LIMIT = 640
# Tencent caps one response at 640 bars; this stays safely below that for A-share daily data.
_DAILY_CHUNK_CALENDAR_DAYS = 700
_PERIOD_KEY = {
    "daily": "day",
    "weekly": "week",
    "monthly": "month",
    "5min": "m5",
    "15min": "m15",
    "30min": "m30",
    "60min": "m60",
}
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
    ),
    "Referer": "https://gu.qq.com/",
}


class TencentAdapter(DataAdapter):
    """Direct Tencent fallback with explicit quote timestamps and adjustment."""

    name = "tencent"

    def __init__(
        self,
        *,
        timeout_s: float = 8.0,
        session: requests.Session | None = None,
    ) -> None:
        self.timeout_s = timeout_s
        self._session = session or create_market_data_session()

    def fetch_daily_bars(
        self,
        symbol: str,
        start: date,
        end: date,
        adjust: AdjustMode = "qfq",
    ) -> pd.DataFrame:
        return self.fetch_bars(symbol, start, end, adjust=adjust, period="daily")

    def fetch_bars(
        self,
        symbol: str,
        start: date,
        end: date,
        *,
        adjust: AdjustMode = "qfq",
        period: str = "daily",
    ) -> pd.DataFrame:
        sym = normalize_symbol(symbol)
        if period not in _PERIOD_KEY:
            raise DataError(f"{self.name} 不支持周期 {period}")
        if period.endswith("min"):
            return self._fetch_minute_bars(sym, start, end, adjust=adjust, period=period)
        return self._fetch_long_bars(sym, start, end, adjust=adjust, period=period)

    def fetch_quotes(self, symbols: list[str]) -> dict[str, Quote]:
        normalized = [normalize_symbol(symbol) for symbol in symbols]
        if not normalized:
            return {}
        wanted = {split_symbol(symbol)[0]: symbol for symbol in normalized}
        query = ",".join(_to_tencent_symbol(symbol) for symbol in normalized)
        try:
            response = self._session.get(
                _QUOTE_URL,
                params={"q": query},
                headers=_HEADERS,
                timeout=self.timeout_s,
            )
            response.raise_for_status()
            text = response.content.decode("gb18030", errors="replace")
        except Exception as exc:
            raise DataError(f"tencent quote fetch failed: {exc}") from exc

        fetched_at = utcnow()
        max_age = get_settings().trading.realtime.max_quote_age_seconds
        out: dict[str, Quote] = {}
        for line in text.splitlines():
            values = _quote_values(line)
            if len(values) < 38:
                continue
            symbol = wanted.get(values[2])
            price = _num(values[3])
            if symbol is None or price <= 0:
                continue
            source_ts = _quote_timestamp(values[30])
            stale_reason = _source_timestamp_reason(
                source_ts,
                fetched_at=fetched_at,
                max_age_seconds=max_age,
            )
            out[symbol] = Quote(
                symbol=symbol,
                price=price,
                open=_num(values[5], price),
                high=_num(values[33], price),
                low=_num(values[34], price),
                prev_close=_num(values[4], price),
                volume=_num(values[6]) * 100,
                amount=_quote_amount(values),
                ts=source_ts or fetched_at,
                fetched_at=fetched_at,
                source=self.name,
                stale_reason=stale_reason,
            )
        return out

    def _fetch_long_bars(
        self,
        symbol: str,
        start: date,
        end: date,
        *,
        adjust: AdjustMode,
        period: str,
    ) -> pd.DataFrame:
        code = _to_tencent_symbol(symbol)
        period_key = _PERIOD_KEY[period]
        response_key = period_key if adjust == "none" else f"{adjust}{period_key}"
        frames: list[pd.DataFrame] = []
        for chunk_start, chunk_end in _long_bar_ranges(start, end, period=period):
            if adjust == "none":
                url = _RAW_KLINE_URL
                param = (
                    f"{code},{period_key},{chunk_start.isoformat()},"
                    f"{chunk_end.isoformat()},{_LONG_KLINE_LIMIT}"
                )
            else:
                url = _FQ_KLINE_URL
                param = (
                    f"{code},{period_key},{chunk_start.isoformat()},"
                    f"{chunk_end.isoformat()},{_LONG_KLINE_LIMIT},{adjust}"
                )
            payload = self._get_json(
                url,
                params={"param": param},
                label=f"{period} {adjust}",
            )
            block = (payload.get("data") or {}).get(code) or {}
            rows = block.get(response_key) or []
            frames.append(
                _bars_frame(
                    rows,
                    symbol=symbol,
                    adjust=adjust,
                    start=chunk_start,
                    end=chunk_end,
                    intraday=False,
                )
            )

        combined = pd.concat(frames, ignore_index=True)
        if combined.empty:
            return combined
        return (
            combined.sort_values("date")
            .drop_duplicates(subset=["date"], keep="last")
            .reset_index(drop=True)
        )

    def _fetch_minute_bars(
        self,
        symbol: str,
        start: date,
        end: date,
        *,
        adjust: AdjustMode,
        period: str,
    ) -> pd.DataFrame:
        code = _to_tencent_symbol(symbol)
        period_key = _PERIOD_KEY[period]
        payload = self._get_json(
            _MINUTE_KLINE_URL,
            params={"param": f"{code},{period_key},,320"},
            label=period,
        )
        rows = ((payload.get("data") or {}).get(code) or {}).get(period_key) or []
        frame = _bars_frame(
            rows,
            symbol=symbol,
            adjust="none",
            start=start,
            end=end,
            intraday=True,
        )
        if frame.empty or adjust == "none":
            frame["adjust"] = adjust
            return frame

        raw_daily = self._fetch_long_bars(
            symbol,
            start,
            end,
            adjust="none",
            period="daily",
        )
        adjusted_daily = self._fetch_long_bars(
            symbol,
            start,
            end,
            adjust=adjust,
            period="daily",
        )
        factors = _daily_adjustment_factors(raw_daily, adjusted_daily)
        dates = frame["date"].dt.date
        missing = sorted({day for day in dates if day not in factors})
        if missing:
            raise DataError(
                f"tencent {period} {adjust} 缺少 {len(missing)} 个交易日的复权因子"
            )
        factor_series = dates.map(factors).astype(float)
        for column in ("open", "high", "low", "close"):
            frame[column] = frame[column].astype(float) * factor_series
        frame["adjust"] = adjust
        return frame

    def _get_json(self, url: str, *, params: dict[str, str], label: str) -> dict:
        try:
            response = self._session.get(
                url,
                params=params,
                headers=_HEADERS,
                timeout=self.timeout_s,
            )
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            raise DataError(f"tencent {label} fetch failed: {exc}") from exc
        if not isinstance(payload, dict):
            raise DataError(f"tencent {label} response is not JSON object")
        return payload


def _to_tencent_symbol(symbol: str) -> str:
    code, exchange = split_symbol(normalize_symbol(symbol))
    prefix = "sh" if exchange == "SH" else "sz"
    return f"{prefix}{code}"


def _long_bar_ranges(start: date, end: date, *, period: str) -> list[tuple[date, date]]:
    if period != "daily" or (end - start).days < _DAILY_CHUNK_CALENDAR_DAYS:
        return [(start, end)]

    ranges: list[tuple[date, date]] = []
    chunk_start = start
    while chunk_start <= end:
        chunk_end = min(
            chunk_start + timedelta(days=_DAILY_CHUNK_CALENDAR_DAYS - 1),
            end,
        )
        ranges.append((chunk_start, chunk_end))
        chunk_start = chunk_end + timedelta(days=1)
    return ranges


def _quote_values(line: str) -> list[str]:
    if '="' not in line:
        return []
    raw = line.split('="', 1)[1].rsplit('"', 1)[0]
    return raw.split("~")


def _quote_timestamp(raw: str) -> datetime | None:
    try:
        market_time = datetime.strptime(raw, "%Y%m%d%H%M%S").replace(tzinfo=MARKET_TZ)
    except (TypeError, ValueError):
        return None
    return market_time.astimezone(timezone.utc).replace(tzinfo=None)


def _source_timestamp_reason(
    source_ts: datetime | None,
    *,
    fetched_at: datetime,
    max_age_seconds: int,
) -> str | None:
    if source_ts is None:
        return QUOTE_STALE_MISSING_SOURCE_TIMESTAMP
    age_seconds = (fetched_at - source_ts).total_seconds()
    if age_seconds < -5:
        return QUOTE_STALE_SOURCE_TIMESTAMP_FUTURE
    if age_seconds > max_age_seconds:
        return QUOTE_STALE_SOURCE_TIMESTAMP_OLD
    return None


def _quote_amount(values: list[str]) -> float:
    summary = values[35].split("/") if len(values) > 35 else []
    if len(summary) >= 3:
        return _num(summary[2])
    return _num(values[57]) * 10_000 if len(values) > 57 else 0.0


def _bars_frame(
    rows: list,
    *,
    symbol: str,
    adjust: AdjustMode,
    start: date,
    end: date,
    intraday: bool,
) -> pd.DataFrame:
    parsed: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, list | tuple) or len(row) < 6:
            continue
        try:
            ts = pd.to_datetime(row[0], format="%Y%m%d%H%M" if intraday else None)
            open_ = float(row[1])
            close = float(row[2])
            high = float(row[3])
            low = float(row[4])
            volume = float(row[5]) * 100
        except (TypeError, ValueError):
            continue
        parsed.append(
            {
                "date": ts,
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
                # Tencent K-line payload does not expose exact turnover here.
                "amount": 0.0,
                "symbol": symbol,
                "adjust": adjust,
            }
        )
    frame = pd.DataFrame(
        parsed,
        columns=["date", "open", "high", "low", "close", "volume", "amount", "symbol", "adjust"],
    )
    if frame.empty:
        return frame
    start_ts = pd.Timestamp(datetime.combine(start, time.min))
    end_ts = pd.Timestamp(datetime.combine(end, time.max if intraday else time.min))
    return frame[(frame["date"] >= start_ts) & (frame["date"] <= end_ts)].reset_index(drop=True)


def _daily_adjustment_factors(
    raw_daily: pd.DataFrame,
    adjusted_daily: pd.DataFrame,
) -> dict[date, float]:
    if raw_daily.empty or adjusted_daily.empty:
        return {}
    raw = raw_daily[["date", "close"]].rename(columns={"close": "raw_close"})
    adjusted = adjusted_daily[["date", "close"]].rename(columns={"close": "adjusted_close"})
    merged = raw.merge(adjusted, on="date", how="inner")
    merged = merged[merged["raw_close"].astype(float) > 0].copy()
    merged["factor"] = (
        merged["adjusted_close"].astype(float) / merged["raw_close"].astype(float)
    )
    return {
        pd.Timestamp(row.date).date(): float(row.factor)
        for row in merged.itertuples(index=False)
    }


def _num(value: Any, default: float = 0.0) -> float:
    if value in (None, "", "-", "--"):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
