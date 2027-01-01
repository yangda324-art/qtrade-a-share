"""Bounded ex-date supplement for the 2021 lookback; offline by default."""

from __future__ import annotations

import time
from pathlib import Path

import requests

from qtrade.data.research_elastic_market import fetch, read, save, spec

START = "2021-01-04"
LAST = "2022-01-05"
FILTERS = {"SH": "(SECURITY_CODE>=600000)(SECURITY_CODE<700000)", "SZ": "(SECURITY_CODE<400000)"}


def supplement(folder: Path, *, download: bool = False) -> list[dict]:
    if download:
        folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for exchange, codes in FILTERS.items():
        url, params, field = spec("actions")
        params["filter"] = f"({field}>='{START}')({field}<='{LAST}')" + codes
        count = None
        batch = []
        for page in range(1, 9):
            params["pageNumber"] = str(page)
            path = folder / f"{exchange}_{page:02d}.json.gz"
            new = download and not path.exists()
            if new:
                time.sleep(0.6)
                try:
                    data = fetch(url, params)
                except requests.RequestException:
                    time.sleep(2)
                    data = fetch(url, params)
            else:
                data = read(path)
            result = data["response"]["result"]
            block = result["data"]
            if count is None:
                count = result["count"]
            if (
                data["url"] != url
                or data["params"] != params
                or result["count"] != count
                or result["pages"] != (count + 499) // 500
                or result["pages"] > 8
                or not block
                or len(block) > 500
                or any(
                    not START <= r[field][:10] <= LAST
                    or r["SECUCODE"] != r["SECURITY_CODE"] + "." + exchange
                    for r in block
                )
            ):
                raise ValueError(f"Unexpected supplement: {exchange} {page}")
            if new:
                save(path, data)
            batch.extend(block)
            if page == result["pages"]:
                break
        if len(batch) != count or len(set(tuple(sorted(r.items())) for r in batch)) != count:
            raise ValueError(f"Incomplete or duplicate {exchange} supplement")
        rows.extend(batch)
    return rows
