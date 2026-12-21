"""Offline decoding of margin *purchases*, separate from securities lending."""

from __future__ import annotations

import io
import json
import warnings
from collections.abc import Callable
from decimal import Decimal
from zipfile import ZipFile

from qtrade.data.research_margin_dev import roster_rows
from qtrade.data.research_margin_pilot import _int, shanghai, shenzhen_rows


def _sheet(raw: bytes, name: str) -> list:
    import openpyxl

    with ZipFile(io.BytesIO(raw)) as archive:
        if sum(i.file_size for i in archive.infolist()) > 16_000_000:
            raise ValueError("Unexpected exchange file size")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Workbook contains no default style.*")
        book = openpyxl.load_workbook(io.BytesIO(raw), read_only=True, keep_links=False)
    try:
        if book.sheetnames != [name]:
            raise ValueError("Unexpected exchange sheet")
        book.active.reset_dimensions()
        return list(book.active.values)
    finally:
        book.close()


def financing_roster(day: str, rows: list, meta: bytes) -> set[str]:
    roster_rows(day, rows, meta)  # Check the dated workbook, including uniqueness of codes.
    (report,) = json.loads(meta)
    keys = ("rzbz", "jrkrz")
    names = ("融资标的", "当日可融资")
    if tuple(report["metadata"]["cols"][k] for k in keys) != names or any(
        rows[0].count(name) != 1 for name in names
    ):
        raise ValueError("Wrong financing flags")
    i, j = (rows[0].index(n) for n in names)
    col = rows[0].index("证券代码")
    allowed = set()
    for n, row in enumerate(rows[1:]):
        flags = (row[i], row[j])
        if not set(flags) <= {"Y", "N"}:
            raise ValueError("Unknown financing eligibility")
        if n < len(report["data"]) and flags != tuple(report["data"][n][k] for k in keys):
            raise ValueError("Inconsistent financing flags")
        if flags == ("Y", "Y"):
            allowed.add("sz." + row[col])
    return allowed


def financing_buys(day: str, rows: list, meta: bytes) -> dict[str, int]:
    shenzhen_rows(day, rows, meta)
    (report,) = json.loads(meta)
    if report["metadata"]["cols"]["jrrzmr"] != "融资买入额<br>(亿元)":
        raise ValueError("Unexpected web unit")
    result = {}
    for n, row in enumerate(rows[1:]):
        buy = _int(row[2])
        if n < len(report["data"]):
            web = Decimal(report["data"][n]["jrrzmr"].replace(",", "")) * 100_000_000
            if abs(web - buy) >= 1_000_000:
                raise ValueError("Financing units disagree")
        result["sz." + row[0]] = buy
    return result


def daily_tables(
    read: Callable[[str, str], bytes], day: str, endpoint: bool
) -> tuple[set[str], dict[str, int]]:
    raw = read("sh", day)
    sh, _ = shanghai(day, raw)
    available = financing_roster(
        day, _sheet(read("roster", day), "融资融券标的证券信息"), read("roster_meta", day)
    )
    buys = {}
    if endpoint:
        buys = {"sh." + v["stockCode"]: _int(v["rzmre"]) for v in json.loads(raw)["result"]}
        buys.update(
            financing_buys(day, _sheet(read("sz", day), "融资融券交易明细"), read("sz_meta", day))
        )
    return available.union(sh), buys


def select(
    window: list[str], tables: dict, section: dict, prior: dict, tape: dict
) -> tuple[dict, dict]:
    """Inherit only activity/action exclusions, not borrow flags or short-amount checks."""
    if len(window) != 6 or sorted(tables) != window or window[-1] >= "2023":
        raise ValueError("Incomplete development window")
    endpoints = window[::5]
    valid = set.intersection(*(tables[d][0] for d in window))
    accepted = {}
    excluded = {}
    for code in sorted(section):
        reasons = set(prior["excluded"].get(code, [])) & {
            "halt_or_uncertain",
            "bad_volume",
            "units_changed",
            "paid_rights",
        }
        if code not in valid:
            reasons.add("eligibility")
        pair = []
        for day in endpoints:
            buy = tables[day][1].get(code)
            if buy is None:
                reasons.add("missing_endpoint")
                continue
            bar = tape[day][code]
            if (bar["session_date"], bar["vendor_code"], bar["adjustflag"]) != (day, code, "3"):
                raise ValueError("Unmatched trade amount")
            amount = Decimal(str(bar["amount"]))
            if not amount.is_finite() or amount <= 0 or not 0 <= buy <= amount:
                reasons.add("bad_amount")
            pair.append(buy)
        if reasons:
            excluded[code] = sorted(reasons)
        else:
            accepted[code] = pair
    return accepted, excluded
