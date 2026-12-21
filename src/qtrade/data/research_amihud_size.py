"""Bounded historical Eastmoney valuation snapshots; never fetch an unfiltered series."""

from __future__ import annotations

import json
import re
from datetime import date
from decimal import Decimal
from typing import Any

import requests

URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
EQUITY_URL = "https://datacenter.eastmoney.com/securities/api/data/v1/get"
COLUMNS = (
    "SECURITY_CODE,TRADE_DATE,CLOSE_PRICE,TOTAL_MARKET_CAP,"
    "NOTLIMITED_MARKETCAP_A,TOTAL_SHARES,FREE_SHARES_A"
)


def query(codes: list[str], dates: list[str]) -> dict[str, str]:
    if not 1 <= len(codes) <= 5 or len({c[3:] for c in codes}) != len(codes):
        raise ValueError("Invalid batch")
    if not all(re.fullmatch(r"(?:sh|sz)\.\d{6}", c) for c in codes):
        raise ValueError("Invalid symbol")
    if not 1 <= len(dates) <= 72 or dates != sorted(set(dates)):
        raise ValueError("Invalid signal calendar")
    for d in dates:
        if date.fromisoformat(d).isoformat() != d or not "2021-01-04" <= d <= "2023-12-14":
            raise ValueError("Date outside study")
    symbols = ",".join(f'"{c[3:]}"' for c in codes)
    days = ",".join(f"'{d}'" for d in dates)
    return {
        "sortColumns": "TRADE_DATE",
        "sortTypes": "1",
        "pageSize": "500",
        "pageNumber": "1",
        "reportName": "RPT_VALUEANALYSIS_DET",
        "columns": COLUMNS,
        "source": "WEB",
        "client": "WEB",
        "filter": f"(SECURITY_CODE in ({symbols}))(TRADE_DATE in ({days}))",
    }


def equity_query(codes: list[str], dates: list[str]) -> dict[str, str]:
    p = query(codes, dates)
    names = ",".join(f'"{c[3:]}"' for c in codes)
    return p | {
        "reportName": "RPT_F10_EH_EQUITY",
        "columns": "SECUCODE,SECURITY_CODE,END_DATE,TOTAL_SHARES,LISTED_A_SHARES,NOTICE_DATE,LISTING_DATE,CHANGE_REASON",
        "filter": f"""(SECURITY_CODE in ({names}))(END_DATE<='{dates[-1]}')(NOTICE_DATE<'{dates[-1]}')""",
        "source": "HSF10",
        "client": "PC",
        "sortTypes": "-1",
        "sortColumns": "END_DATE",
    }


def fetch(codes: list[str], dates: list[str], *, equity: bool = False) -> bytes:
    params = equity_query(codes, dates) if equity else query(codes, dates)
    url = EQUITY_URL if equity else URL
    with requests.get(url, params=params, timeout=(5, 12), allow_redirects=False, stream=True) as r:
        r.raise_for_status()
        if r.status_code != 200:
            raise ValueError(f"Unexpected response {r.status_code}")
        buf = bytearray()
        for chunk in r.iter_content(chunk_size=32768):
            buf.extend(chunk)
            if len(buf) > 1024**2:
                raise ValueError("Oversize response")
    return bytes(buf)


def share_events(raw: bytes, codes: list[str], dates: list[str]) -> dict[str, list[dict]]:
    query(codes, dates)
    result = json.loads(raw).get("result")
    if not result or result["count"] != len(result["data"]) or result.get("pages", 1) != 1:
        raise ValueError("Incomplete equity history")
    out: dict[str, list[dict]] = {c: [] for c in codes}
    for r in result["data"]:
        code = r["SECUCODE"][-2:].lower() + "." + r["SECURITY_CODE"]
        if code not in out or r["SECUCODE"][:6] != code[3:]:
            raise ValueError("Wrong equity security")
        end, notice, listing = (
            date.fromisoformat(r[k][:10]).isoformat() if r[k] else None
            for k in ("END_DATE", "NOTICE_DATE", "LISTING_DATE")
        )
        if not end or not notice or end > dates[-1] or notice >= dates[-1]:
            raise ValueError("Unexpected share date")
        out[code].append(
            dict(
                effective=max(end, listing or end),
                change=end,
                notice=notice,
                shares=r["TOTAL_SHARES"],
                listed=r["LISTED_A_SHARES"],
            )
        )
    return out


def known_size(events: list[dict], day: str, close: float) -> dict:
    visible = [x for x in events if x["effective"] <= day and x["notice"] < day]
    if not visible:
        return {"status": "no_disclosure"}

    def key(x: dict) -> tuple:
        return x["change"], x["notice"]

    last = max(visible, key=key)
    total, listed = last["shares"], last["listed"]
    if any((x["shares"], x["listed"]) != (total, listed) for x in visible if key(x) == key(last)):
        return {"status": "ambiguous"}
    if (
        not total
        or not listed
        or not 0 < listed <= total
        or int(listed) != listed
        or int(total) != total
    ):
        return {"status": "invalid_shares"}
    price = Decimal(str(close))
    if not price.is_finite() or price <= 0:
        raise ValueError("Invalid close")
    return {
        **last,
        "total": str(price * int(total)),
        "float": str(price * int(listed)),
        "status": "ok",
    }


def parse(raw: bytes, codes: list[str], dates: list[str]) -> dict[tuple[str, str], dict]:
    query(codes, dates)
    result = json.loads(raw, parse_float=Decimal).get("result")
    if not result or result["count"] != len(result["data"]) or result.get("pages", 1) != 1:
        raise ValueError("Invalid or incomplete page")
    names = {c[3:]: c for c in codes}
    out = {}
    for row in result["data"]:
        stamp = row["TRADE_DATE"]
        day = stamp[:10]
        if (
            stamp not in (day, day + " 00:00:00")
            or day not in dates
            or row["SECURITY_CODE"] not in names
        ):
            raise ValueError("Unexpected symbol/date")
        key = names[row["SECURITY_CODE"]], day
        if key in out:
            raise ValueError("Duplicate symbol/date")
        out[key] = row
    return out


def validate(row: dict[str, Any], close: float) -> dict[str, Decimal]:
    fields = {
        "total": "TOTAL_MARKET_CAP",
        "float": "NOTLIMITED_MARKETCAP_A",
        "shares": "TOTAL_SHARES",
        "listed": "FREE_SHARES_A",
        "price": "CLOSE_PRICE",
    }
    data = {}
    for k, col in fields.items():
        x = row.get(col)
        if not isinstance(x, (float, int, Decimal)) or isinstance(x, bool):
            raise ValueError(f"Missing {col}")
        v = Decimal(str(x))
        if not v.is_finite() or v <= 0:
            raise ValueError(f"Invalid {col}")
        data[k] = v
    if data["price"] != Decimal(str(close)):
        raise ValueError("Price mismatch")
    if data["listed"] > data["shares"] or data["float"] > data["total"]:
        raise ValueError("Float exceeds total")
    for cap, shares in (("total", "shares"), ("float", "listed")):
        n = data[shares]
        if n != int(n) or abs(data[cap] - data["price"] * n) > 1:
            raise ValueError(f"Invalid {cap} valuation")
    return data
