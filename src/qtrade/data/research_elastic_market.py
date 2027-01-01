"""Append-only remote source snapshots for a historical Shanghai/Shenzhen study."""

from __future__ import annotations

import gzip
import json
import time
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import requests

from qtrade.data.research_elastic_holdout import em_request


def save(path: Path, payload: dict) -> None:
    raw = json.dumps(
        dict(at=datetime.now(timezone.utc).isoformat(), **payload), ensure_ascii=False
    ).encode()
    with path.open("xb") as stream:
        stream.write(gzip.compress(raw, compresslevel=4, mtime=0))


def read(path: Path) -> dict:
    return json.loads(gzip.decompress(path.read_bytes()))


def spec(which: str) -> tuple:
    size, field, filters = {
        "equity": (
            5000,
            "END_DATE",
            "(END_DATE>='2018-01-01')(END_DATE<='2025-12-01')(NOTICE_DATE<'2025-12-01')",
        ),
        "actions": (
            500,
            "EX_DIVIDEND_DATE",
            "(EX_DIVIDEND_DATE>='2022-01-06')(EX_DIVIDEND_DATE<='2025-12-31')",
        ),
    }[which]
    url, params = em_request(["sh.600000"], which)
    params.update(
        pageSize=str(size),
        filter=filters,
        sortColumns=field + ",SECURITY_CODE,NOTICE_DATE",
        sortTypes="-1,1,1",
    )
    return url, params, field


def fetch(url: str, params: dict) -> dict:
    with requests.get(
        url, params=params, timeout=(6, 20), stream=True, allow_redirects=False
    ) as resp:
        resp.raise_for_status()
        raw = resp.raw.read(3 * 1024**2 + 1, decode_content=True)
    if len(raw) > 3 * 1024**2:
        raise ValueError("Page budget exceeded")
    payload = json.loads(raw)
    if not payload.get("success") or not payload.get("result"):
        raise ValueError("No records")
    return dict(url=url, params=params, source_sha256=sha256(raw).hexdigest(), response=payload)


def reports(out: Path, which: str, download: bool = False) -> list[dict]:
    url, params, field = spec(which)
    folder = out / which
    if download:
        folder.mkdir(exist_ok=True)
    rows = []
    total = None
    for page in range(1, 81):
        params["pageNumber"] = str(page)
        path = folder / f"{page:03}.json.gz"
        if not path.exists() and download:
            for attempt in range(2):
                try:
                    blob = fetch(url, params)
                    break
                except (requests.RequestException, ValueError):
                    if attempt:
                        raise
                    time.sleep(4)
            save(path, blob)
            time.sleep(0.65)
        data = read(path)
        r = data["response"]["result"]
        if total is None:
            total = r["count"]
        block = r["data"]
        if (
            data["url"] != url
            or data["params"] != params
            or total != r["count"]
            or not block
            or len(block) > int(params["pageSize"])
            or r["pages"] > 80
            or (rows and block[0][field] > rows[-1][field])
        ):
            raise ValueError(f"Page discontinuity {which} {page}")
        rows.extend(block)
        if download and (page % 5 == 0 or page == 1):
            print(which, page, r["pages"], len(rows), flush=True)
        if page == r["pages"]:
            break
    if len(rows) != total:
        raise ValueError("Incomplete history")
    return rows


def payments(out: Path, sdk: Path, jobs: list[tuple[str, str]]) -> None:
    import signal
    import socket
    import sys

    from qtrade.data.research_baostock import check_sdk
    from qtrade.data.research_dividends import FIELDS

    check_sdk(sdk)
    sys.path.insert(0, str(sdk.resolve()))
    socket.setdefaulttimeout(12)
    import baostock as bs
    from baostock.common import context

    root = out / "payments"
    root.mkdir(exist_ok=True)
    todo = [(c, y) for c, y in sorted(set(jobs)) if not (root / f"{c}_{y}.json.gz").exists()]
    print("Pending issuer/years", len(todo), flush=True)
    if not todo:
        return
    if len(todo) > 650:
        raise ValueError("Cash supplement budget")

    def deadline(*args):
        raise TimeoutError("SDK response timeout")

    signal.signal(signal.SIGALRM, deadline)
    try:
        signal.alarm(25)
        if bs.login().error_code != "0":
            raise ValueError("SDK login failed")
        for i, (code, y) in enumerate(todo):
            signal.alarm(20)
            rs = bs.query_dividend_data(code, y, "operate")
            rows = []
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())
                if len(rows) > 20:
                    raise ValueError("Payment limit")
            signal.alarm(0)
            if rs.error_code != "0" or rs.fields != FIELDS:
                raise ValueError(f"Dividend provider response {code}:{y} {rs.error_code}")
            save(
                root / f"{code}_{y}.json.gz",
                dict(source="baostock-0.9.4", code=code, year=y, fields=FIELDS, rows=rows),
            )
            if (i + 1) % 50 == 0:
                print("Verified", i + 1, flush=True)
            time.sleep(0.25)
    finally:
        signal.alarm(0)
        connection = getattr(context, "default_socket", None)
        if connection:
            connection.close()
