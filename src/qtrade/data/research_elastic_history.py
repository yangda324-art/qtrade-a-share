"""Free, serial gap fill for the 2023 and 2024 replication. No trading adapters."""

from __future__ import annotations

import json
import socket
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import requests

from qtrade.data.research_baostock import FIELDS, check_sdk
from qtrade.data.research_dividends import FIELDS as CASH
from qtrade.data.research_elastic_holdout import em_request

START, OVERLAP = "2022-01-06", "2024-01-04"


def stream(sdk: Path, jobs: dict[str, set[str]]) -> Iterator[tuple[str, dict]]:
    """Use one connection per small batch; skip already archived responses."""
    check_sdk(sdk)
    if not 1 <= len(jobs) <= 5:
        raise ValueError("Batch budget")
    sys.path.insert(0, str(sdk.resolve()))
    socket.setdefaulttimeout(12)
    import baostock as bs
    from baostock.common import context

    def read(rs, fields, limit):
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
            if len(rows) > limit:
                raise ValueError("Row budget")
        if rs.error_code != "0" or rs.fields != fields:
            raise ValueError(f"BaoStock schema or status {rs.error_code}")
        return dict(fields=fields, rows=rows)

    try:
        if bs.login().error_code != "0":
            raise ValueError("SDK login")
        for code, missing in jobs.items():
            if "bars" in missing:
                rs = bs.query_history_k_data_plus(
                    code, FIELDS, start_date=START, end_date=OVERLAP, frequency="d", adjustflag="3"
                )
                yield (
                    "bars_" + code,
                    dict(
                        kind="daily",
                        start=START,
                        end=OVERLAP,
                        code=code,
                        **read(rs, FIELDS.split(","), 485),
                    ),
                )
                time.sleep(0.22)
            for year in [2022, 2023]:
                if str(year) in missing:
                    rs = bs.query_dividend_data(code, str(year), "operate")
                    yield (
                        f"div_{year}_{code}",
                        dict(kind="dividends", year=year, code=code, **read(rs, CASH, 20)),
                    )
                    time.sleep(0.22)
    finally:
        sock = getattr(context, "default_socket", None)
        if sock:
            sock.close()


def actions(codes: list[str]) -> dict:
    url, params = em_request(codes, "actions")
    names = ",".join('"' + c[3:] + '"' for c in codes)
    params["filter"] = (
        f"(SECURITY_CODE in ({names}))"
        "(EX_DIVIDEND_DATE>='2022-01-01')(EX_DIVIDEND_DATE<='2023-12-31')"
    )
    with requests.get(
        url, params=params, stream=True, timeout=(5, 14), allow_redirects=False
    ) as res:
        body = res.raw.read(1048577, decode_content=True)
        if res.status_code != 200 or len(body) > 1048576:
            raise ValueError("Invalid distribution response")
        response = json.loads(body)
    page = response.get("result")
    if (
        not response.get("success")
        or not page
        or page["pages"] != 1
        or page["count"] != len(page["data"])
    ):
        raise ValueError(f"Distribution page: {str(response)[:120]}")
    return dict(response=response, url=url, params=params)
