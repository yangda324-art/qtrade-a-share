"""Narrow offline reader for the original 2020-23 BaoStock daily prefix."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from qtrade.data.research_baostock import FIELDS

END = "2023-12-29"
SESSIONS = 243 + 243 + 242 + 242


def stock_prefix(path: Path, code: str) -> list[dict]:
    """Stop after the allowed sessions, without decoding a later JSON record."""
    decoder = json.JSONDecoder()
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        text = stream.read(512)
        header, marker, tail = text.partition('"rows": [')
        if not marker:
            raise ValueError("Unknown prefix layout")
        meta = json.loads(header + '"rows": []}')
        if (
            meta["code"] != code
            or meta["start"] != "2020-01-01"
            or meta["kind"] != "daily"
            or meta["fields"] != FIELDS.split(",")
        ):
            raise ValueError("Unexpected source layout")
        for _ in range(SESSIONS):
            if len(tail) < 512:
                tail += stream.read(4096)
            tail = tail.lstrip()
            if tail.startswith("]"):
                break
            if rows:
                if not tail.startswith(","):
                    raise ValueError("Truncated prefix")
                tail = tail[1:].lstrip()
            row, pos = decoder.raw_decode(tail)
            tail = tail[pos:]
            d, s, o, _, _, c, pre, v, a, adjust, status, st = row
            if (
                s != code
                or adjust != "3"
                or not "2020-01-02" <= d <= END
                or (rows and d <= rows[-1]["session_date"])
            ):
                raise ValueError("Invalid historical prefix")
            rows.append(
                {
                    "session_date": d,
                    "open": float(o),
                    "close": float(c),
                    "preclose": float(pre),
                    "volume": int(v) if v else None,
                    "amount": float(a) if a else None,
                    "vendor_trade_status": status,
                    "vendor_is_st": st,
                    "observed_activity_blocked": status != "1"
                    or not v
                    or not a
                    or int(v) <= 0
                    or float(a) <= 0,
                }
            )
            if d == END:
                break
    if not rows or rows[0]["session_date"] != "2020-01-02":
        raise ValueError("Missing initial date")
    return rows
