"""Bounded append-only supplement for the 2026 YTD account; no prices or paid APIs."""

from __future__ import annotations

import json
import sys
import time

import requests

from qtrade.data import research_elastic_market as market
from scripts.score_fixed_holdout import OUT, f, save

SOURCE = OUT / "supplement"
END = "2026-09-24"
FILTERS = {
    "actions": "(EX_DIVIDEND_DATE>='2026-01-01')(EX_DIVIDEND_DATE<='2026-09-24')",
    "equity": "(END_DATE>='2025-12-02')(END_DATE<='2026-09-24')(NOTICE_DATE<='2026-09-24')",
    "late": "(END_DATE>='2018-01-01')(END_DATE<='2025-12-01')(NOTICE_DATE>='2025-12-01')(NOTICE_DATE<='2026-09-24')",
}


def valid(kind: str, r: dict) -> bool:
    if kind == "actions":
        return "2026-01-01" <= r["EX_DIVIDEND_DATE"][:10] <= END
    day, notice = r["END_DATE"][:10], r["NOTICE_DATE"][:10]
    if kind == "late":
        return "2018-01-01" <= day <= "2025-12-01" <= notice <= END
    return "2025-12-02" <= day <= END and notice <= END


def records(kind: str, download: bool = False) -> list[dict]:
    url, params, field = market.spec("actions" if kind == "actions" else "equity")
    params["filter"] = FILTERS[kind]
    if download:
        (SOURCE / kind).mkdir(parents=True, exist_ok=True)
    rows = []
    count = None
    for i in range(1, 21):
        params["pageNumber"] = str(i)
        file = SOURCE / kind / f"{i:03}.json.gz"
        if download and not file.exists():
            for attempt in range(2):
                time.sleep(0.8 + attempt)
                try:
                    result = market.fetch(url, params)
                    break
                except (requests.RequestException, ValueError):
                    if attempt:
                        raise
            market.save(file, result)
        blob = market.read(file)
        res = blob["response"]["result"]
        if count is None:
            count = res["count"]
        if (
            blob["url"] != url
            or blob["params"] != params
            or not res["data"]
            or res["count"] != count
            or res["pages"] > 20
            or len(res["data"]) > int(params["pageSize"])
        ):
            raise ValueError("Page coverage drift")
        rows.extend(res["data"])
        if i == res["pages"]:
            break
    if len(rows) != count or not all(valid(kind, r) for r in rows):
        raise ValueError(f"{kind} coverage or cutoff")
    keys = [r[field] for r in rows]
    if sorted(keys, reverse=True) != keys:
        raise ValueError("Disordered pages")
    if len({json.dumps(r, sort_keys=True) for r in rows}) != count:
        raise ValueError(f"{kind} duplicate records")
    return rows


def collect() -> None:
    counts = {}
    for k in FILTERS:
        rows = records(k, True)
        counts[k] = len(rows)
        print(k, len(rows), flush=True)
    files = {
        str(p.relative_to(SOURCE)): f.raw.fingerprint(p) for p in sorted(SOURCE.glob("*/*.json.gz"))
    }
    print(save(SOURCE / "audit.json", dict(counts=counts, files=files, filters=FILTERS)))


if __name__ == "__main__" and sys.argv[1:] == ["collect"]:
    collect()
