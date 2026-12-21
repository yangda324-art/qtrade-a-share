"""Bounded 2025 supplemental feeds. No runtime registration or order access."""

from __future__ import annotations

import socket
import sys
import time
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

import requests

from qtrade.data.research_amihud_size import EQUITY_URL, URL, equity_query
from qtrade.data.research_baostock import FIELDS, check_sdk
from qtrade.data.research_dividends import FIELDS as DIV_FIELDS
from qtrade.data.research_size_transfer import dividend_params

START, END = "2024-12-30", "2025-12-31"


def stream(
    sdk: Path, codes: list[str], *, dividends_only: bool = False
) -> Iterator[tuple[str, dict]]:
    """One short-lived official SDK session for a serial batch, supervised by the parent."""
    check_sdk(sdk)
    sys.path.insert(0, str(sdk.resolve()))
    socket.setdefaulttimeout(10)
    import baostock as bs
    from baostock.common import context

    def read(rs, fields: list, limit: int) -> list:
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
            if len(rows) > limit:
                raise ValueError("Unexpected row count")
        if rs.error_code != "0" or rs.fields != fields:
            raise ValueError(f"Unverified SDK schema/status: {rs.error_code} {rs.fields}")
        return rows

    if not 1 <= len(codes) <= 10:
        raise ValueError("Unexpected batch size")
    try:
        if bs.login().error_code != "0":
            raise ValueError("SDK login failed")
        for c in codes:
            if not dividends_only:
                result = bs.query_history_k_data_plus(
                    c, FIELDS, start_date=START, end_date=END, frequency="d", adjustflag="3"
                )
                rows = read(result, FIELDS.split(","), 245)
                yield (
                    "bars_" + c,
                    dict(
                        kind="daily",
                        start=START,
                        end=END,
                        code=c,
                        fetched_at=datetime.now(timezone.utc).isoformat(),
                        fields=result.fields,
                        rows=rows,
                    ),
                )
                time.sleep(0.3)
            result = bs.query_dividend_data(c, "2025", "operate")
            rows = read(result, DIV_FIELDS, 20)
            yield (
                "div_" + c,
                dict(
                    kind="dividends",
                    code=c,
                    year=2025,
                    fields=DIV_FIELDS,
                    fetched_at=datetime.now(timezone.utc).isoformat(),
                    rows=rows,
                ),
            )
            time.sleep(0.3)
    finally:
        connection = getattr(context, "default_socket", None)
        if connection is not None:
            connection.close()


def em_request(codes: list[str], category: str) -> tuple[str, dict]:
    if category not in {"equity", "actions"}:
        raise ValueError("Unknown source")
    names = ",".join('"' + c[3:] + '"' for c in codes)
    if category == "equity":
        base = equity_query(codes, ["2023-12-14"])
        filt = f"""(SECURITY_CODE in ({names}))(END_DATE<='2025-12-01')(NOTICE_DATE<'2025-12-01')"""
        url = EQUITY_URL
    else:
        base = dividend_params(codes)
        filt = f"""(SECURITY_CODE in ({names}))(EX_DIVIDEND_DATE>='2024-01-01')(EX_DIVIDEND_DATE<='2025-12-31')"""
        url = URL
    return url, base | dict(filter=filt)


def em(codes: list[str], category: str) -> bytes:
    url, params = em_request(codes, category)
    with requests.get(
        url, params=params, stream=True, timeout=(5, 12), allow_redirects=False
    ) as resp:
        resp.raise_for_status()
        data = resp.raw.read(1024**2 + 1, decode_content=True)
        if len(data) > 1024**2 or resp.status_code != 200:
            raise ValueError("Response error")
        return data
