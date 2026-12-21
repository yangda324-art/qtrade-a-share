"""Bounded daily reader for Phase 5; do not decode pre-warmup or holdout bars."""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

from qtrade.data.research_baostock import FIELDS
from qtrade.data.research_diagnosis_prefix import _through

START = "2021-01-04"
END = "2023-12-29"


def prices(path: Path, code: str, last: str) -> list[dict]:
    if not START <= last <= END:
        raise ValueError("Price cutoff outside development period")
    rows = []
    with gzip.open(path, "rb") as stream:
        meta = json.loads(_through(stream, b'"rows": [', 2048) + b"]}")
        if (meta["kind"], meta["code"], meta["fields"]) != ("daily", code, FIELDS.split(",")):
            raise ValueError("Unexpected daily schema")
        tail = b""
        # Vendor rows are flat arrays. Skip the leading records as bytes and
        # stop at each issuer's last allowed date, not the end of the archive.
        for _ in range(1000):
            if len(tail) < 512:
                tail += stream.read(4096)
            raw, sep, tail = tail.lstrip(b", \r\n").partition(b"]")
            if not sep or not re.match(rb'^\["202[0-3]-\d\d-\d\d",', raw):
                raise ValueError("Unexpected date or partial row")
            if raw.startswith(b'["2020-') and not rows:
                continue
            if not START.encode() <= raw[2:12] <= last.encode():
                raise ValueError("Out-of-range bar")
            d, c, o, high, low, close, prev, v, a, adj, status, st = json.loads(raw + sep)
            if c != code or adj != "3" or (rows and d <= rows[-1]["session_date"]):
                raise ValueError("Invalid raw bar")
            volume = int(v) if v else None
            amount = float(a) if a else None
            rows.append(
                dict(
                    session_date=d,
                    vendor_code=c,
                    open=float(o),
                    high=float(high),
                    low=float(low),
                    close=float(close),
                    preclose=float(prev),
                    volume=volume,
                    amount=amount,
                    adjustflag=adj,
                    vendor_trade_status=status,
                    vendor_is_st=st,
                    observed_activity_blocked=status != "1"
                    or (volume or 0) <= 0
                    or (amount or 0) <= 0,
                )
            )
            if d == last:
                break
    if not rows or rows[0]["session_date"] != START or rows[-1]["session_date"] != last:
        raise ValueError("Missing boundary dates")
    return rows
