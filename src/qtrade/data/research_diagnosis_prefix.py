"""Date-gated access to the co-archived daily study. No full-history JSON loads."""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path
from typing import BinaryIO

from qtrade.data.research_baostock import FIELDS
from qtrade.data.research_dividends import FIELDS as DIVIDEND_FIELDS
from qtrade.data.research_swing_prefix import END, SESSIONS

_DATE = rb"202[0-3]-\d\d-\d\d"


def _through(f: BinaryIO, marker: bytes, limit: int) -> bytes:
    """Read just one delimited header or object in a bounded archive layout."""
    block = bytearray()
    while len(block) < limit:
        b = f.read(1)
        if not b:
            break
        block.extend(b)
        if block.endswith(marker):
            return bytes(block)
    raise ValueError("Missing archive delimiter")


def prices(path: Path, code: str) -> list[dict]:
    """Unlike stock_prefix, retain highs, lows and identity for W036 and economic labels."""
    result = []
    with gzip.open(path, "rb") as stream:
        header = _through(stream, b'"rows": [', 2048)
        meta = json.loads(header + b"]}")
        if (meta["kind"], meta["code"], meta["fields"], meta["start"]) != (
            "daily",
            code,
            FIELDS.split(","),
            "2020-01-01",
        ):
            raise ValueError("Unexpected daily schema")
        # Vendor daily rows contain only scalar numbers/codes/dates. Check the first
        # field before decoding each row and stop on the last allowed session.
        tail = b""
        for _ in range(SESSIONS):
            if len(tail) < 512:
                tail += stream.read(4096)
            tail = tail.lstrip(b", \r\n")
            if tail.startswith(b"]"):
                break
            if not re.match(rb'\["' + _DATE + rb'"', tail):
                raise ValueError("Unexpected price date")
            raw, sep, tail = tail.partition(b"]")
            if not sep:
                raise ValueError("Truncated daily row")
            d, s, o, h, lo, c, pre, v, a, adjust, status, st = json.loads(raw + sep)
            if s != code or adjust != "3" or not "2020-01-02" <= d <= END:
                raise ValueError("Invalid row")
            result.append(
                dict(
                    session_date=d,
                    vendor_code=s,
                    open=float(o),
                    high=float(h),
                    low=float(lo),
                    close=float(c),
                    preclose=float(pre),
                    volume=int(v) if v else None,
                    amount=float(a) if a else None,
                    adjustflag=adjust,
                    vendor_trade_status=status,
                    vendor_is_st=st,
                    observed_activity_blocked=status != "1"
                    or not v
                    or not a
                    or int(v) <= 0
                    or float(a) <= 0,
                )
            )
            if d == END:
                break
    dates = [r["session_date"] for r in result]
    if not dates or dates[0] != "2020-01-02" or dates != sorted(set(dates)):
        raise ValueError("Missing or unordered price history")
    return result


def snapshots(path: Path) -> dict:
    """Read the first 72 ordered keys only, stopping at the last development tick."""
    result = {}
    decoder = json.JSONDecoder()
    with gzip.open(path, "rb") as stream:
        buf = ""
        for _ in range(72):
            buf = (buf + stream.read(64).decode("ascii")).lstrip("{, \n")
            if not re.match(r'^"202[123]-\d\d-\d\d":', buf):
                raise ValueError("Unexpected snapshot date")
            day = buf[1:11]
            buf = buf[13:].lstrip()
            while True:
                try:
                    data, pos = decoder.raw_decode(buf)
                    break
                except json.JSONDecodeError:
                    chunk = stream.read(16384)
                    if not chunk or len(buf) > 131072:
                        raise ValueError("Invalid snapshot") from None
                    buf += chunk.decode("ascii")
            if day > END or day in result or not 20 <= len(data) <= 200:
                raise ValueError("Invalid snapshot day or size")
            result[day] = data
            if day == "2023-12-07":
                break
            buf = buf[pos:]
    if list(result) != sorted(result) or len(result) != 72 or max(result) != "2023-12-07":
        raise ValueError("Changed snapshot prefix")
    return result


def initial_events(path: Path) -> list[dict]:
    """Select on ex-date before parsing the first 20 additional issuers' records."""
    events = []
    with path.open("rb") as stream:
        for line in stream:
            if line.rstrip() != b"    {":
                continue
            code, ex = next(stream), next(stream)
            if not re.fullmatch(rb'\s*"ex_date": "(' + _DATE + rb')",\s*', ex):
                continue
            parts = [line, code, ex]
            for part in stream:
                parts.append(part)
                if part.rstrip() in (b"    },", b"    }"):
                    break
            e = json.loads(b"".join(parts).rstrip().rstrip(b","))
            if e["timing_issues"] or e["ex_date"] > END:
                raise ValueError("Unverified initial event")
            events.append(e | dict(event_id=e["code"] + ":" + e["ex_date"]))
    return events


def payments(path: Path, code: str) -> dict:
    result = {}
    with gzip.open(path, "rb") as stream:
        header = _through(stream, b'"years": [', 512)
        if json.loads(header + b"]}")["code"] != code:
            raise ValueError("Wrong payments file")
        for year in range(2020, 2024):
            head = _through(stream, b'"year": ', 64) + stream.read(4)
            if not head.endswith(str(year).encode()):
                raise ValueError("Unexpected year")
            block = json.loads(head.lstrip(b", ") + _through(stream, b"}", 32768))
            if block["fields"] != DIVIDEND_FIELDS:
                raise ValueError("Dividend schema")
            for row in block["rows"]:
                p = dict(zip(DIVIDEND_FIELDS, row, strict=True))
                d = p["dividOperateDate"]
                if d in result or d[:4] != str(year) or d > END or p["code"] != code:
                    raise ValueError("Invalid payment")
                result[d] = p
    return result


def distributions(path: Path, names: list[str]) -> dict:
    """Reverse-ordered, flat vendor rows: gate on raw date bytes, not json.loads(all)."""
    result = {c: {} for c in names}
    codes = {c[3:]: c for c in names}
    with gzip.open(path, "rb") as stream:
        _through(stream, b'"data":', 1024)
        _through(stream, b"[", 32)
        while True:
            b = stream.read(1)
            if b == b"]":
                break
            if b in (b" ", b",", b"\n", b"\r"):
                continue
            if b != b"{":
                raise ValueError("Unexpected distribution layout")
            raw = b + _through(stream, b"}", 4096)
            if not re.search(rb'"EX_DIVIDEND_DATE"\s*:\s*"' + _DATE, raw):
                continue
            row = json.loads(raw)
            code = codes[row["SECURITY_CODE"]]
            day = row["EX_DIVIDEND_DATE"][:10]
            if day in result[code] or day > END:
                raise ValueError("Duplicate or late distribution")
            result[code][day] = row
    return result
