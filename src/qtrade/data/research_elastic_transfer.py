"""Daily history and paid actions for the disjoint 2025 research sample only."""

from __future__ import annotations

import socket
import sys
import time
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

from qtrade.data.research_baostock import FIELDS, check_sdk
from qtrade.data.research_dividends import FIELDS as DIV

START = "2024-01-04"
END = "2025-12-31"


def stream(sdk: Path, codes: list[str]) -> Iterator[tuple[str, dict]]:
    check_sdk(sdk)
    if not 1 <= len(codes) <= 5:
        raise ValueError("Batch size")
    sys.path.insert(0, str(sdk.resolve()))
    socket.setdefaulttimeout(10)
    import baostock as bs
    from baostock.common import context

    def read(rs, fields, limit):
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
            if len(rows) > limit:
                raise ValueError("Row budget")
        if rs.error_code != "0" or rs.fields != fields:
            raise ValueError(f"Provider error: {rs.error_code} {rs.fields}")
        return dict(fields=fields, rows=rows, fetched_at=datetime.now(timezone.utc).isoformat())

    try:
        if bs.login().error_code != "0":
            raise ValueError("Could not log in")
        for c in codes:
            bars = bs.query_history_k_data_plus(
                c, FIELDS, start_date=START, end_date=END, frequency="d", adjustflag="3"
            )
            data = read(bars, FIELDS.split(","), 483)
            yield "bars_" + c, dict(kind="daily", code=c, start=START, end=END, **data)
            time.sleep(0.3)
            if data["rows"]:
                for year in [2024, 2025]:
                    payment = bs.query_dividend_data(c, str(year), "operate")
                    yield (
                        f"div_{year}_{c}",
                        dict(kind="dividends", code=c, year=year, **read(payment, DIV, 20)),
                    )
                    time.sleep(0.3)
    finally:
        sock = getattr(context, "default_socket", None)
        if sock:
            sock.close()
