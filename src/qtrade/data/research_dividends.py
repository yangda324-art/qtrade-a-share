"""Isolated secondary dividend evidence, never a registered live adapter."""
from __future__ import annotations

import contextlib
import json
import resource
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qtrade.data.research_actions import MAX_BYTES, action_url
from qtrade.data.research_baostock import check_sdk

FIELDS = ["code", "dividPreNoticeDate", "dividAgmPumDate", "dividPlanAnnounceDate",
          "dividPlanDate", "dividRegistDate", "dividOperateDate", "dividPayDate",
          "dividStockMarketDate", "dividCashPsBeforeTax", "dividCashPsAfterTax",
          "dividStocksPs", "dividCashStock", "dividReserveToStockPs"]
YEARS = tuple(range(2020, 2025))


def query_worker(sdk: Path, code: str) -> dict[str, Any]:
    """Five explicit operation years on one connection, supervised by parent timeout."""
    action_url(code)
    check_sdk(sdk)
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_BYTES, MAX_BYTES))
    sys.path.insert(0, str(sdk))
    socket.setdefaulttimeout(8)
    import baostock as bs
    from baostock.common import context

    years = []
    try:
        login = bs.login()
        if login.error_code != "0":
            raise ValueError(f"login failed: {login.error_code}")
        for year in YEARS:
            response = bs.query_dividend_data(code, str(year), "operate")
            rows = []
            while response.error_code == "0" and response.next():
                rows.append(response.get_row_data())
                if len(rows) > 20:
                    raise ValueError("dividend row budget exceeded")
            if response.error_code != "0" or response.fields != FIELDS:
                raise ValueError(f"dividend query error/schema: {response.error_code}")
            years.append({"year": year, "fields": response.fields, "rows": rows})
        return {"code": code, "kind": "dividends_by_operation_year", "years": years,
                "fetched_at": datetime.now(timezone.utc).isoformat()}
    finally:
        connection = getattr(context, "default_socket", None)
        if connection is not None:
            connection.close()


def read_dividends(raw: bytes, code: str) -> list[dict[str, str]]:
    """Validate identity/coverage, preserving empty values rather than inventing zeros."""
    if len(raw) > MAX_BYTES:
        raise ValueError("dividend response too large")
    payload = json.loads(raw)
    if (payload["code"] != code or payload["kind"] != "dividends_by_operation_year"
            or [y["year"] for y in payload["years"]] != list(YEARS)):
        raise ValueError("dividend response identity/coverage mismatch")
    result = []
    for year in payload["years"]:
        if year["fields"] != FIELDS or len(year["rows"]) > 20:
            raise ValueError("dividend response schema/row budget mismatch")
        for values in year["rows"]:
            if len(values) != len(FIELDS) or any(not isinstance(v, str) for v in values):
                raise ValueError("invalid dividend row")
            row = dict(zip(FIELDS, values, strict=True))
            if row["code"] != code or row["dividOperateDate"][:4] != str(year["year"]):
                raise ValueError("dividend code/date mismatch")
            result.append(row)
    if len({r["dividOperateDate"] for r in result}) != len(result):
        raise ValueError("duplicate dividend operation date")
    return result


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        payload = query_worker(Path(sys.argv[1]), sys.argv[2])
    print(json.dumps(payload, ensure_ascii=False, allow_nan=False))
