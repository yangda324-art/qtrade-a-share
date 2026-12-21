"""Read dated financing debt (yuan), not the daily margin purchases or short balance."""

from __future__ import annotations

import json
from collections.abc import Callable
from decimal import Decimal

from qtrade.data.research_financing import _sheet, financing_buys
from qtrade.data.research_margin_pilot import _int, shanghai


def shenzhen_debt(day: str, rows: list, meta: bytes) -> dict[str, tuple[int, int]]:
    buys = financing_buys(day, rows, meta)
    (doc,) = json.loads(meta)
    if doc["metadata"]["cols"]["jrrzye"] != "融资余额<br>(亿元)":
        raise ValueError("Invalid financing balance unit")
    result = {}
    for i, row in enumerate(rows[1:]):
        code = "sz." + row[0]
        debt = _int(row[3])
        if i < len(doc["data"]):
            displayed = Decimal(doc["data"][i]["jrrzye"].replace(",", "")) * 100_000_000
            if abs(displayed - debt) >= 1_000_000:
                raise ValueError("Financing balance does not match web table")
        result[code] = (debt, buys[code])
    return result


def endpoint(read: Callable[[str, str], bytes], day: str) -> dict[str, tuple[int, int]]:
    if not "2020-12-24" <= day < "2023":
        raise ValueError("Outside financing study")
    raw = read("sh", day)
    shanghai(day, raw)
    table = {
        "sh." + v["stockCode"]: (_int(v["rzye"]), _int(v["rzmre"]))
        for v in json.loads(raw)["result"]
    }
    sheet = _sheet(read("sz", day), "融资融券交易明细")
    table.update(shenzhen_debt(day, sheet, read("sz_meta", day)))
    return table
