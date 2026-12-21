"""Read-only parsing of the two exchange formats for the dated margin pilot."""

from __future__ import annotations

import io
import json
import re
import warnings
from decimal import Decimal
from math import ceil
from zipfile import ZipFile

SZ_HEADER = (
    "证券代码",
    "证券简称",
    "融资买入额(元)",
    "融资余额(元)",
    "融券卖出量(股/份)",
    "融券余量(股/份)",
    "融券余额(元)",
    "融资融券余额(元)",
)


def _int(value: object) -> int:
    s = str(value)
    if not re.fullmatch(r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)", s):
        raise ValueError("Invalid reported quantity")
    return int(s.replace(",", ""))


def _name(prefix: str, code: str, rows: dict) -> str:
    name = f"{prefix}.{code}"
    if not re.fullmatch("[0-9]{6}", code) or name in rows:
        raise ValueError("Ambiguous exchange code")
    return name


def shanghai(day: str, raw: bytes) -> tuple[dict, dict]:
    doc = json.loads(raw)
    date = day.replace("-", "")
    page = doc["pageHelp"]
    values = doc["result"]
    if (
        doc["detailsDate"] != date
        or doc["tabType"] != "mxtype"
        or doc["actionErrors"]
        or doc["fieldErrors"]
        or not values
        or page["pageCount"] != 1
        or page["pageNo"] != 1
        or page["total"] != len(values)
        or page["pageSize"] < len(values)
    ):
        raise ValueError("Wrong or incomplete SSE report")
    rows = {}
    for v in values:
        if v["opDate"] != date:
            raise ValueError("Mixed SSE dates")
        rows[_name("sh", v["stockCode"], rows)] = _int(v["rqyl"])
    return rows, dict(date=date, count=len(rows), pages=1, fields=list(values[0]), quantity="rqyl")


def shenzhen_rows(day: str, sheet: list, meta: bytes) -> tuple[dict, dict]:
    (report,) = json.loads(meta)
    m = report["metadata"]
    first = report["data"]
    n = m["recordcount"]
    if (
        report["error"]
        or m["subname"] != day
        or m["catalogid"] != "1837_xxpl"
        or m["tabkey"] != "tab2"
        or m["name"] != "融资融券交易明细"
        or m["pageno"] != 1
        or m["pagesize"] <= 0
        or n <= 0
        or m["pagecount"] != ceil(n / m["pagesize"])
        or len(first) != min(n, m["pagesize"])
        or m["cols"]["jrrjyl"] != "融券余量<br>(万股/万份)"
        or len(sheet) != n + 1
        or tuple(sheet[0]) != SZ_HEADER
    ):
        raise ValueError("Wrong or incomplete SZSE report")
    rows = {}
    for j, row in enumerate(sheet[1:]):
        code = row[0]
        shares = _int(row[5])
        if j < len(first):
            # The web table displays only two decimal places in 10,000-share units.
            displayed = Decimal(first[j]["jrrjyl"].replace(",", "")) * 10000
            if code != first[j]["zqdm"] or abs(displayed - shares) >= 100:
                raise ValueError("SZSE web and file disagree")
        rows[_name("sz", code, rows)] = shares
    return rows, dict(
        date=m["subname"],
        count=n,
        pages=m["pagecount"],
        fields=list(sheet[0]),
        quantity=sheet[0][5],
        checked=len(first),
    )


def shenzhen(
    day: str, raw: bytes, meta: bytes, *, amounts: dict | None = None
) -> tuple[dict, dict]:
    import openpyxl

    with ZipFile(io.BytesIO(raw)) as archive:
        if sum(item.file_size for item in archive.infolist()) > 16_000_000:
            raise ValueError("Unexpected workbook size")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Workbook contains no default style.*")
        workbook = openpyxl.load_workbook(io.BytesIO(raw), read_only=True, keep_links=False)
    try:
        if workbook.sheetnames != ["融资融券交易明细"]:
            raise ValueError("Wrong sheet")
        # Exchange exports can declare an A1:A1 used range despite thousands of rows.
        workbook.active.reset_dimensions()
        sheet = list(workbook.active.values)
        result = shenzhen_rows(day, sheet, meta)
        if amounts is not None:
            amounts.update({"sz." + r[0]: Decimal(str(r[6]).replace(",", "")) for r in sheet[1:]})
        return result
    finally:
        workbook.close()
