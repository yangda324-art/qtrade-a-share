"""Read the dated parts of the existing mixed-year research archives only."""

from __future__ import annotations

import json
import re
from pathlib import Path

from qtrade.data.research_swing_prefix import END, SESSIONS

# These archives are indented JSON, with one top-level array object per record.
# Select on date bytes before decoding the record, not after loading the array.
_DAY = rb"202[0-3]-[0-9]{2}-[0-9]{2}"


def actions(path: Path) -> list[dict]:
    records = []
    with path.open("rb") as f:
        for line in f:
            if line.rstrip() != b"  {":
                continue
            symbol, ex, announcement, record = (next(f) for _ in range(4))
            if not re.fullmatch(rb'\s*"record_date": "(' + _DAY + rb')",\s*', record):
                continue
            if not re.fullmatch(rb'\s*"ex_date": "(' + _DAY + rb')",\s*', ex):
                raise ValueError("Entitlement extends beyond cutoff")
            lines = [line, symbol, ex, announcement, record]
            for part in f:
                lines.append(part)
                if part.rstrip() in (b"  },", b"  }"):
                    break
            event = json.loads(b"".join(lines).rstrip().rstrip(b","))
            if any(
                (event[k] or "") > END
                for k in (
                    "record_date",
                    "ex_date",
                    "announcement_date",
                    "cash_pay_date",
                    "bonus_listing_date",
                )
            ):
                raise ValueError("Unsettled corporate action at cutoff")
            records.append(event)
    return records


def delistings(path: Path) -> dict[str, str]:
    result = {}
    with path.open("rb") as f:
        for line in f:
            if line.strip() == b'"delistings": {':
                break
        for line in f:
            if line.strip().startswith(b"}"):
                break
            match = re.fullmatch(rb'\s*"((?:sh|sz)\.\d{6})": "(' + _DAY + rb')",?\s*', line)
            if match and match[2] <= END.encode():
                result[match[1].decode()] = match[2].decode()
    return result


def market_prefix(path: Path, dates: list[str]) -> list[float]:
    if len(dates) != SESSIONS or dates != sorted(set(dates)) or dates[-1] != END:
        raise ValueError("Wrong calendar")
    closes = []
    with path.open("rb") as f:
        for line in f:
            if line.strip() == b'"sh000300": [':
                break
        for day in dates:
            left = next(f)
            stamp = next(f)
            if left.strip() != b"{" or stamp.strip() != f'"date": "{day}",'.encode():
                raise ValueError("Market series misaligned")
            lines = [left, stamp]
            for part in f:
                lines.append(part)
                if part.strip() in (b"},", b"}"):
                    break
            closes.append(float(json.loads(b"".join(lines).rstrip().rstrip(b","))["close"]))
    return closes
