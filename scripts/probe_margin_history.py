"""Bounded official exchange pilot. One requested date and venue at a time."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

OUT = Path(__file__).resolve().parents[1] / "data/research/ashare_margin_pilot_v1"
DATES = (
    "2021-05-27",
    "2021-06-03",
    "2022-11-04",
    "2022-11-11",
    "2023-06-02",
    "2023-06-09",
    "2024-09-04",
    "2024-09-11",
)
KINDS = ("sh", "sz", "sz_meta")


def endpoint(kind: str, day: str) -> tuple[str, dict, str]:
    if day not in DATES or kind not in KINDS:
        raise ValueError("Outside approved pilot")
    if kind == "sh":
        return (
            "https://query.sse.com.cn/marketdata/tradedata/queryMargin.do",
            {
                "isPagination": "true",
                "tabType": "mxtype",
                "detailsDate": day.replace("-", ""),
                "stockCode": "",
                "beginDate": "",
                "endDate": "",
                "pageHelp.pageSize": "5000",
                "pageHelp.pageNo": "1",
                "pageHelp.beginPage": "1",
                "pageHelp.cacheSize": "1",
                "pageHelp.endPage": "1",
            },
            "https://www.sse.com.cn/market/othersdata/margin/detail/",
        )
    base = "https://www.szse.cn/api/report/ShowReport"
    meta = kind == "sz_meta"
    return (
        base + "/data" if meta else base,
        {
            "SHOWTYPE": "JSON" if meta else "xlsx",
            "CATALOGID": "1837_xxpl",
            "txtDate": day,
            "tab2PAGENO": "1",
            "TABKEY": "tab2",
        },
        "https://www.szse.cn/disclosure/margin/margin/index.html",
    )


def fetch(kind: str, day: str, out: Path) -> dict:
    url, params, referer = endpoint(kind, day)
    out.mkdir(exist_ok=True, parents=True)
    starts = sorted(out.glob("*.start.json"))
    results = [json.loads(f.read_bytes()) for f in sorted(out.glob("*.result.json"))]
    used = sum(r["budget_bytes"] for r in results)
    limit = min(3_000_000, 32_000_000 - used)
    if (
        len(starts) != len(results)
        or len(starts) >= 32
        or limit <= 0
        or any(r["status"] in (401, 402, 403, 429, 451) for r in results)
    ):
        raise ValueError("Stopped: incomplete history, access restriction or budget exhausted")
    previous = [r for r in results if (r["kind"], r["day"]) == (kind, day)]
    if len(previous) >= 2 or any(r["status"] == 200 for r in previous):
        raise ValueError("Duplicate response or retry limit")
    if results:
        time.sleep(max(0, 2 - (time.time() - results[-1]["finished"])))
    stem = out / f"{len(starts) + 1:02d}-{kind}-{day}"
    info = dict(
        kind=kind,
        day=day,
        url=url,
        params=params,
        started=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
    )
    with stem.with_suffix(".start.json").open("x") as f:
        json.dump(info, f, indent=2)
    status = None
    body = bytearray()
    error = None
    headers = {}
    start = time.monotonic()
    try:
        with requests.get(
            url,
            params=params,
            headers={"Referer": referer, "Accept-Encoding": "identity"},
            timeout=(6, 12),
            stream=True,
            allow_redirects=False,
        ) as resp:
            status = resp.status_code
            headers = {
                k: resp.headers.get(k)
                for k in (
                    "Content-Type",
                    "Content-Disposition",
                    "Date",
                    "Last-Modified",
                    "Content-Length",
                )
            }
            for chunk in resp.iter_content(chunk_size=16384):
                if len(chunk) + len(body) > limit or time.monotonic() - start > 25:
                    raise ValueError("Response budget")
                body.extend(chunk)
    except (requests.RequestException, ValueError) as exc:
        error = type(exc).__name__ + ": " + str(exc)[:240]
    if status == 200 and not error and body:
        with stem.with_suffix(".raw").open("xb") as f:
            f.write(body)
    info.update(
        status=status,
        headers=headers,
        error=error,
        bytes=len(body),
        sha256=sha256(body).hexdigest(),
        budget_bytes=limit if error else len(body),
        finished=time.time(),
    )
    with stem.with_suffix(".result.json").open("x") as f:
        json.dump(info, f, indent=2)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=KINDS)
    parser.add_argument("date", choices=DATES)
    args = parser.parse_args()
    print(fetch(args.kind, args.date, OUT))
