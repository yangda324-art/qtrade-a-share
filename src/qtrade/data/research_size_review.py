"""Bounded 2024 equity extension. Keep the frozen 2023 adapter unchanged."""

from __future__ import annotations

import json
from collections import Counter
from datetime import date

import requests

from qtrade.data.research_amihud_size import EQUITY_URL, equity_query, known_size

OLD_END = "2023-12-14"
LAST_SIGNAL = "2024-12-02"
PILOT = ["sh.603871", "sh.600368", "sz.300109"]


def params(codes: list[str]) -> dict:
    base = equity_query(codes, [OLD_END])
    # Include the old history to detect revisions and late notices for past events.
    symbols = ",".join(f'"{c[3:]}"' for c in codes)
    return base | {
        "filter": f"(SECURITY_CODE in ({symbols}))(END_DATE<='{LAST_SIGNAL}')(NOTICE_DATE<'{LAST_SIGNAL}')"
    }


def fetch(codes: list[str]) -> bytes:
    with requests.get(
        EQUITY_URL, params=params(codes), timeout=(5, 12), allow_redirects=False, stream=True
    ) as r:
        r.raise_for_status()
        if r.status_code != 200:
            raise ValueError("Unexpected response")
        data = bytearray()
        for part in r.iter_content(32768):
            data.extend(part)
            if len(data) > 1024**2:
                raise ValueError("Oversize share history")
    return bytes(data)


def parse(raw: bytes, codes: list[str], previous: dict[str, list[dict]]) -> dict[str, list[dict]]:
    result = json.loads(raw).get("result")
    if (
        not result
        or result["pages"] != 1
        or not 0 < result["count"] <= 500
        or result["count"] != len(result["data"])
    ):
        raise ValueError("Truncated or missing history")
    out = {c: [] for c in codes}
    for row in result["data"]:
        symbol, exchange = row["SECUCODE"].split(".")
        c = exchange.lower() + "." + symbol
        if c not in out or symbol != row["SECURITY_CODE"]:
            raise ValueError("Unexpected symbol")
        end, notice, listing = (
            date.fromisoformat(row[k][:10]).isoformat() if row[k] else None
            for k in ("END_DATE", "NOTICE_DATE", "LISTING_DATE")
        )
        if not end or not notice or end > LAST_SIGNAL or notice >= LAST_SIGNAL:
            raise ValueError("Unexpected date")
        out[c].append(
            dict(
                change=end,
                notice=notice,
                effective=max(end, listing or end),
                shares=row["TOTAL_SHARES"],
                listed=row["LISTED_A_SHARES"],
            )
        )

    def signature(rows):
        return Counter(tuple(sorted(r.items())) for r in rows)

    for c, rows in out.items():
        overlap = [r for r in rows if r["change"] <= OLD_END and r["notice"] < OLD_END]
        if not overlap or signature(overlap) != signature(previous[c]):
            raise ValueError(f"Archived history changed: {c}")
    return out


def verify_pilot(equity: dict[str, list[dict]]) -> None:
    # Issuer disclosures: 603871 excludes repurchased shares; 300109 has a later cancellation.
    anchors = [
        (PILOT[0], "2024-06-17", 698840449, 698840449),
        (PILOT[0], "2024-06-20", 977149042, 977149042),
        (PILOT[1], "2024-06-19", 1238195275, 1238195275),
        (PILOT[1], "2024-06-21", 1609653858, 1609653858),
        (PILOT[2], "2024-06-11", 485252755, 440446271),
        (PILOT[2], "2024-08-21", 485252755, 449498021),
        (PILOT[2], "2024-08-22", 484700005, 448338521),
    ]
    for c, day, total, listed in anchors:
        point = known_size(equity[c], day, 1)
        if (point.get("shares"), point.get("listed")) != (total, listed):
            raise ValueError(f"Pilot mismatch: {c} {day}: {point}")
