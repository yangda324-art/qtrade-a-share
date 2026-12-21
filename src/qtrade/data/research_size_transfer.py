"""Time-bounded inputs for new securities without a previous equity archive."""

from __future__ import annotations

import json
import re
from datetime import date
from decimal import Decimal

import requests

from qtrade.data.research_amihud_size import URL
from qtrade.data.research_size_review import LAST_SIGNAL, params


def equity_rows(raw: bytes, codes: list[str]) -> dict:
    result = json.loads(raw).get("result")
    if (
        not result
        or result["pages"] != 1
        or result["count"] != len(result["data"])
        or result["count"] > 500
    ):
        raise ValueError("Incomplete equity history")
    out = {c: [] for c in codes}
    for row in result["data"]:
        s, exchange = row["SECUCODE"].split(".")
        c = exchange.lower() + "." + s
        end, notice, listing = (
            date.fromisoformat(row[k][:10]).isoformat() if row[k] else None
            for k in ("END_DATE", "NOTICE_DATE", "LISTING_DATE")
        )
        if (
            s != row["SECURITY_CODE"]
            or c not in out
            or not end
            or not notice
            or end > LAST_SIGNAL
            or notice >= LAST_SIGNAL
        ):
            raise ValueError("Equity date or code mismatch")
        out[c].append(
            dict(
                change=end,
                notice=notice,
                effective=max(end, listing or end),
                shares=row["TOTAL_SHARES"],
                listed=row["LISTED_A_SHARES"],
            )
        )
    if not all(out.values()):
        raise ValueError("Missing equity history")
    return out


def dividend_params(codes: list[str]) -> dict:
    settings = params(codes)
    tickers = ",".join(f'"{c[3:]}"' for c in codes)
    return settings | dict(
        reportName="RPT_SHAREBONUS_DET",
        source="WEB",
        client="WEB",
        columns="SECUCODE,SECURITY_CODE,BONUS_RATIO,IT_RATIO,PRETAX_BONUS_RMB,NOTICE_DATE,EQUITY_RECORD_DATE,EX_DIVIDEND_DATE",
        filter=f"(SECURITY_CODE in ({tickers}))(EX_DIVIDEND_DATE>='2020-01-01')(EX_DIVIDEND_DATE<='2024-12-31')",
        sortColumns="EX_DIVIDEND_DATE",
    )


def dividends(codes: list[str]) -> bytes:
    with requests.get(
        URL, params=dividend_params(codes), timeout=(5, 12), stream=True, allow_redirects=False
    ) as r:
        r.raise_for_status()
        blob = bytearray()
        for b in r.iter_content(32768):
            blob.extend(b)
            if len(blob) > 1024**2:
                raise ValueError("Oversized response")
        return bytes(blob)


def action_rows(raw: bytes, codes: list[str]) -> dict:
    result = json.loads(raw).get("result")
    if not result or result["pages"] != 1 or result["count"] != len(result["data"]):
        raise ValueError("Incomplete distribution history")
    rows = {c: {} for c in codes}
    for row in result["data"]:
        s, exchange = row["SECUCODE"].split(".")
        c = exchange.lower() + "." + s
        ex = date.fromisoformat(row["EX_DIVIDEND_DATE"][:10]).isoformat()
        if (
            c not in rows
            or s != row["SECURITY_CODE"]
            or not "2020-01-01" <= ex <= "2024-12-31"
            or ex in rows[c]
        ):
            raise ValueError("Unexpected or duplicate distribution")
        rows[c][ex] = row
    return rows


def distribution(code: str, row: dict, payment: dict) -> dict:
    """Join paid terms to a separately reported per-ten-share distribution."""
    ex = row["EX_DIVIDEND_DATE"][:10]
    record = row["EQUITY_RECORD_DATE"][:10]
    notice = max(row["NOTICE_DATE"][:10], payment["dividPlanDate"])
    if (
        payment["code"] != code
        or payment["dividOperateDate"] != ex
        or row["SECURITY_CODE"] != code[3:]
        or payment["dividRegistDate"] != record
        or not payment["dividPlanDate"]
        or not notice <= record < ex
    ):
        raise ValueError(f"Distribution timing conflict {code} {ex}")
    amounts = []
    for a, b in [
        ("PRETAX_BONUS_RMB", "dividCashPsBeforeTax"),
        ("BONUS_RATIO", "dividStocksPs"),
        ("IT_RATIO", "dividReserveToStockPs"),
    ]:
        qty = Decimal(str(row[a] or 0)) / 10
        other = Decimal(payment[b] or 0)
        if qty != other:
            # BaoStock's numeric fields have only six places. Require the
            # original per-ten-share description to match the other feed exactly.
            marker = {"PRETAX_BONUS_RMB": "派", "BONUS_RATIO": "送", "IT_RATIO": "转"}[a]
            match = re.search(marker + r"(\d+(?:\.\d+)?)", payment["dividCashStock"])
            if not match or Decimal(match[1]) != qty * 10 or abs(qty - other) > Decimal(".0000005"):
                raise ValueError(f"Distribution mismatch {code} {ex} {a}: {qty} vs {other}")
        if not qty.is_finite() or qty < 0:
            raise ValueError(f"Distribution mismatch {code} {ex} {a}: {qty} vs {other}")
        amounts.append(qty)
    cash, bonus, cap = amounts
    if not sum(amounts):
        raise ValueError("Empty distribution")
    return dict(
        code=code,
        event_id=f"{code}:{ex}",
        announcement_date=notice,
        ex_date=ex,
        record_date=record,
        cash_per_share_before_tax=float(cash),
        bonus_per_share=float(bonus),
        capitalization_per_share=float(cap),
        share_multiplier=float(1 + bonus + cap),
        cash_pay_date=payment["dividPayDate"] or None,
        bonus_listing_date=payment["dividStockMarketDate"] or None,
    )
