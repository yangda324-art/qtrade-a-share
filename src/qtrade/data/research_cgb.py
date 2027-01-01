"""Historical MOF-China CGB curve. This offline research archive is not a quote feed."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

import requests

URL = "https://yield.chinabond.com.cn/cbweb-czb-web/czb/historyQuery"


def parameters(year: int, end: date) -> dict:
    if end.year != year or not 2020 <= year <= 2026 or end > date(2026, 9, 24):
        raise ValueError("Outside study dates")
    return dict(
        startDate=f"{year}-01-01", endDate=end.isoformat(), gjqx="0.25", locale="cn_ZH", qxmc="1"
    )


def parse_curve(raw: bytes, year: int, end: date) -> dict[date, float]:
    """Only the 3-month tenor, in decimal annual units, earliest date first."""
    payload = json.loads(raw)
    if str(payload.get("flag")) != "0" or not payload.get("heList"):
        raise ValueError("Missing historical curve")
    values = {}
    for row in payload["heList"]:
        dt = date.fromisoformat(row["workTime"])
        try:
            pct = Decimal(str(row["threeMonth"]))
        except InvalidOperation as exc:
            raise ValueError("Invalid quote") from exc
        if dt.year != year or dt > end or dt in values or not pct.is_finite() or not 0 < pct < 10:
            raise ValueError(f"Invalid or repeated CGB observation: {dt}")
        values[dt] = float(pct / 100)
    if list(values) not in (sorted(values), sorted(values, reverse=True)):
        raise ValueError("Unordered CGB history")
    return dict(sorted(values.items()))


def read_year(folder: Path, year: int, end: date) -> dict[date, float]:
    meta = json.loads((folder / f"{year}.json").read_bytes())
    raw = (folder / f"{year}.raw").read_bytes()
    if (
        meta["sha256"] != hashlib.sha256(raw).hexdigest()
        or meta["url"] != URL
        or meta["parameters"] != parameters(year, end)
        or meta["source"] != "MOF-ChinaBond"
        or meta["kind"] != "historical"
    ):
        raise ValueError("CGB archive mismatch")
    values = parse_curve(raw, year, end)
    if len(values) != meta["count"] or len(values) < end.timetuple().tm_yday * 0.56:
        raise ValueError("Sparse archive")
    return values


def archive(folder: Path, start: int, end: date) -> None:
    """At most one request per missing year; leave existing evidence untouched."""
    folder.mkdir(exist_ok=True, parents=True)
    for year in range(start, end.year + 1):
        last = min(end, date(year, 12, 31))
        params = parameters(year, last)
        src, info = folder / f"{year}.raw", folder / f"{year}.json"
        if not src.exists() and not info.exists():
            if year != start:
                time.sleep(0.6)
            response = requests.get(URL, params=params, timeout=(6, 20))
            response.raise_for_status()
            raw = response.content
            values = parse_curve(raw, year, last)
            days = list(values)
            if (
                len(days) < last.timetuple().tm_yday * 0.56
                or (days[0] - date(year, 1, 1)).days > 14
                or (last - days[-1]).days > 14
            ):
                raise ValueError(f"Check CGB coverage: {year} {len(days)} {days[0]} {days[-1]}")
            meta = dict(
                source="MOF-ChinaBond",
                kind="historical",
                url=URL,
                parameters=params,
                fetched_at=datetime.now(timezone.utc).isoformat(),
                sha256=hashlib.sha256(raw).hexdigest(),
                count=len(values),
            )
            with src.open("xb") as stream:
                stream.write(raw)
            with info.open("x") as stream:
                json.dump(meta, stream, indent=2)
        values = read_year(folder, year, last)
        print(
            year,
            len(values),
            min(values),
            max(values),
            min(values.values()),
            max(values.values()),
            flush=True,
        )
