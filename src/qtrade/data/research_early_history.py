"""Small append-only batches for the 2019-20 Shanghai/Shenzhen input audit."""

from __future__ import annotations

import csv
import re
import time
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

import requests

from qtrade.data import research_elastic_market as em
from qtrade.data.research_dividends import FIELDS
from qtrade.data.research_panel_actions import FILTERS


def _batch(folder: Path, kind: str, tag: str, condition: str, *, download: bool) -> list[dict]:
    url, params, field = em.spec(kind)
    size = 500 if kind == "actions" else 3000
    params.update(filter=condition, pageSize=str(size))
    if download:
        folder.mkdir(exist_ok=True, parents=True)
    total = None
    records = []
    for page in range(1, 9):
        params["pageNumber"] = str(page)
        path = folder / f"{tag}_{page:02}.json.gz"
        new = download and not path.exists()
        if new:
            time.sleep(0.8)
            try:
                data = em.fetch(url, params)
            except (requests.Timeout, requests.ConnectionError):
                time.sleep(4)
                data = em.fetch(url, params)
        else:
            data = em.read(path)
        result = data["response"]["result"]
        if total is None:
            total = result["count"]
        rows = result["data"]
        if (
            data["params"] != params
            or data["url"] != url
            or result["count"] != total
            or not 1 <= result["pages"] <= 8
            or result["pages"] != (total + size - 1) // size
            or len(rows) != min(size, total - len(records))
            or not rows
        ):
            raise ValueError(f"Unexpected response for {tag} page {page}")
        for row in rows:
            code = row["SECURITY_CODE"]
            if kind == "actions":
                valid = row["SECUCODE"] == code + "." + tag[-2:] and row[field] >= "2019"
            else:
                valid = (
                    f'"{code}"' in condition
                    and row["NOTICE_DATE"] < "2021"
                    and row["SECUCODE"] == code + (".SH" if code[0] == "6" else ".SZ")
                )
            if not valid or row[field] >= "2021":
                raise ValueError(f"Unexpected stock or date for {tag}")
        if new:
            em.save(path, data)
        records.extend(rows)
        if page == result["pages"]:
            break
    if len(records) != total or len({tuple(sorted(r.items())) for r in records}) != total:
        raise ValueError(f"Incomplete or duplicate records: {tag}")
    return records


def distributions(folder: Path, *, download: bool = False) -> list[dict]:
    rows = []
    for exchange, codes in FILTERS.items():
        condition = "(EX_DIVIDEND_DATE>='2019-01-01')(EX_DIVIDEND_DATE<'2021-01-01')" + codes
        rows.extend(_batch(folder, "actions", "cash_" + exchange, condition, download=download))
    return rows


def shares(folder: Path, names: list[str], *, download: bool = False) -> list[dict]:
    if (
        names != sorted(set(names))
        or len(names) > 650
        or not all(re.fullmatch(r"(sh\.6|sz\.[03])\d{5}", c) for c in names)
    ):
        raise ValueError("Unexpected share gap list")
    rows = []
    for i in range(0, len(names), 35):
        symbols = ",".join('"' + c[3:] + '"' for c in names[i : i + 35])
        condition = (
            f"(SECURITY_CODE in ({symbols}))(END_DATE<'2021-01-01')(NOTICE_DATE<'2021-01-01')"
        )
        rows.extend(_batch(folder, "equity", f"shares_{i:04}", condition, download=download))
    return rows


def exceptions(path: Path) -> list[tuple[str, str]]:
    with path.open(encoding="utf-8") as stream:
        return sorted(
            {
                (r["code"], r["ex_date"][:4])
                for r in csv.DictReader(stream)
                if "2019" <= r["ex_date"] < "2021"
                and (
                    r["status"] in ("missing_terms", "terms_mismatch", "invalid_timing")
                    or (r["status"] == "marker_unresolved" and r["prior"])
                )
            }
        )


def payment(row: dict) -> dict:
    """Cross-check the SDK's per-share fields against its per-ten-share description."""
    dates = [
        date.fromisoformat(row[k]).isoformat()
        for k in ("dividPlanDate", "dividRegistDate", "dividOperateDate")
    ]
    if not dates[0] <= dates[1] < dates[2]:
        raise ValueError("Unknown distribution date")
    amounts = []
    for marker, key in (
        ("派", "dividCashPsBeforeTax"),
        ("送", "dividStocksPs"),
        ("转", "dividReserveToStockPs"),
    ):
        value = Decimal(row[key] or "0")
        text = row["dividCashStock"]
        match = re.search(marker + r"(?:增)?(\d+(?:\.\d+)?)", text)
        if not value.is_finite() or value < 0 or (not match and (value or marker in text)):
            raise ValueError("Missing quantity")
        exact = Decimal(match[1]) / 10 if match else Decimal(0)
        if abs(exact - value) > Decimal("0.0000005"):
            raise ValueError("Cash or share units disagree")
        amounts.append(exact)
    cash, bonus, cap = amounts
    if not sum(amounts):
        raise ValueError("Empty terms")
    return dict(
        code=row["code"],
        ex_date=dates[2],
        record_date=dates[1],
        announcement_date=dates[0],
        cash_per_share_before_tax=float(cash),
        share_multiplier=float(1 + bonus + cap),
    )


def payments(base: Path) -> tuple[dict, list]:
    jobs = exceptions(base / "audit/events.csv")
    result, rejected = {}, []
    for code, year in jobs:
        data = em.read(base / "payments" / f"{code}_{year}.json.gz")
        if (
            data["fields"] != FIELDS
            or data["code"] != code
            or data["year"] != year
            or data["source"] != "baostock-0.9.4"
        ):
            raise ValueError("Wrong secondary source")
        for values in data["rows"]:
            row = dict(zip(FIELDS, values, strict=True))
            key = code, row["dividOperateDate"]
            if row["code"] != code or key[1][:4] != year:
                raise ValueError("Wrong issuer or year")
            # Different share classes can have different entitlements on the same day.
            if key in rejected:
                continue
            if key in result:
                del result[key]
                rejected.append(key)
                continue
            try:
                result[key] = payment(row)
            except (InvalidOperation, ValueError):
                rejected.append(key)
    return result, rejected
