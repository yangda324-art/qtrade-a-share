from __future__ import annotations

from datetime import date

import pytest

from qtrade.data.adapters.base import QUOTE_STALE_SOURCE_TIMESTAMP_OLD
from qtrade.data.adapters.tencent_adapter import TencentAdapter


class _Response:
    def __init__(self, *, payload=None, content: bytes = b"") -> None:
        self._payload = payload
        self.content = content

    def raise_for_status(self) -> None:
        return None

    def json(self):
        return self._payload


class _Session:
    trust_env = False

    def __init__(self, handler) -> None:
        self.handler = handler
        self.calls = []

    def get(self, url, *, params, headers, timeout):
        self.calls.append({"url": url, "params": params, "timeout": timeout})
        return self.handler(url, params)


def test_tencent_adapter_parses_quote_and_marks_old_source_timestamp():
    values = [""] * 60
    values[1] = "平安银行"
    values[2] = "000001"
    values[3] = "10.45"
    values[4] = "10.49"
    values[5] = "10.50"
    values[6] = "957320"
    values[30] = "20260710150000"
    values[33] = "10.51"
    values[34] = "10.40"
    values[35] = "10.45/957320/999718249"
    content = f'v_sz000001="{"~".join(values)}";'.encode("gb18030")
    session = _Session(lambda _url, _params: _Response(content=content))
    adapter = TencentAdapter(timeout_s=3, session=session)

    quotes = adapter.fetch_quotes(["000001"])

    quote = quotes["000001.SZ"]
    assert session.calls[0]["params"]["q"] == "sz000001"
    assert quote.source == "tencent"
    assert quote.price == 10.45
    assert quote.prev_close == 10.49
    assert quote.volume == 95_732_000
    assert quote.amount == 999_718_249
    assert quote.stale_reason == QUOTE_STALE_SOURCE_TIMESTAMP_OLD


def test_tencent_adapter_parses_adjusted_daily_bars():
    payload = {
        "data": {
            "sz000001": {
                "qfqday": [
                    ["2026-07-09", "10.00", "10.20", "10.30", "9.90", "123"],
                    ["2026-07-10", "10.20", "10.10", "10.40", "10.00", "456"],
                ]
            }
        }
    }
    session = _Session(lambda _url, _params: _Response(payload=payload))
    adapter = TencentAdapter(timeout_s=3, session=session)

    frame = adapter.fetch_bars(
        "000001",
        date(2026, 7, 9),
        date(2026, 7, 10),
        adjust="qfq",
        period="daily",
    )

    assert session.calls[0]["params"]["param"].endswith(",640,qfq")
    assert list(frame["close"]) == [10.2, 10.1]
    assert list(frame["volume"]) == [12_300.0, 45_600.0]
    assert list(frame["amount"]) == [0.0, 0.0]
    assert set(frame["symbol"]) == {"000001.SZ"}
    assert set(frame["adjust"]) == {"qfq"}


def test_tencent_adapter_chunks_long_daily_ranges_and_combines_rows():
    def handler(_url, params):
        _code, _period, start, end, _limit, _adjust = params["param"].split(",")
        payload = {
            "data": {
                "sz000001": {
                    "qfqday": [
                        [start, "10.00", "10.10", "10.20", "9.90", "100"],
                        [end, "10.10", "10.20", "10.30", "10.00", "200"],
                    ]
                }
            }
        }
        return _Response(payload=payload)

    session = _Session(handler)
    adapter = TencentAdapter(timeout_s=3, session=session)

    frame = adapter.fetch_bars(
        "000001",
        date(2023, 1, 1),
        date(2026, 7, 16),
        adjust="qfq",
        period="daily",
    )

    assert len(session.calls) == 2
    first = session.calls[0]["params"]["param"].split(",")
    second = session.calls[1]["params"]["param"].split(",")
    assert first[2] == "2023-01-01"
    assert first[4] == "640"
    assert date.fromisoformat(first[3]) < date.fromisoformat(second[2])
    assert second[3] == "2026-07-16"
    assert list(frame["date"].dt.date)[0] == date(2023, 1, 1)
    assert list(frame["date"].dt.date)[-1] == date(2026, 7, 16)


def test_tencent_adapter_applies_daily_factor_to_minute_prices():
    minute_payload = {
        "data": {
            "sz000001": {
                "m5": [
                    ["202607101455", "10.00", "11.00", "12.00", "9.00", "100"],
                ]
            }
        }
    }
    raw_payload = {
        "data": {
            "sz000001": {
                "day": [["2026-07-10", "10.00", "10.00", "10.00", "10.00", "1000"]]
            }
        }
    }
    adjusted_payload = {
        "data": {
            "sz000001": {
                "qfqday": [["2026-07-10", "5.00", "5.00", "5.00", "5.00", "1000"]]
            }
        }
    }

    def handler(url, _params):
        if "mkline" in url:
            return _Response(payload=minute_payload)
        if "fqkline" in url:
            return _Response(payload=adjusted_payload)
        return _Response(payload=raw_payload)

    adapter = TencentAdapter(session=_Session(handler))

    frame = adapter.fetch_bars(
        "000001",
        date(2026, 7, 10),
        date(2026, 7, 10),
        adjust="qfq",
        period="5min",
    )

    assert frame.iloc[0]["open"] == pytest.approx(5.0)
    assert frame.iloc[0]["close"] == pytest.approx(5.5)
    assert frame.iloc[0]["high"] == pytest.approx(6.0)
    assert frame.iloc[0]["low"] == pytest.approx(4.5)
    assert frame.iloc[0]["volume"] == 10_000
    assert frame.iloc[0]["adjust"] == "qfq"
