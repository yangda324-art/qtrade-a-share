"""Single-process exchange evidence collector for 48 fixed formation dates."""

from __future__ import annotations

import gzip
import json
import time
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

from qtrade.data.research_smc_probe import sessions
from scripts.audit_margin_pilot import source
from scripts.probe_margin_history import DATES, endpoint
from scripts.run_size_portfolios import ROOT, _write_new, checked

OUT = ROOT / "data/research/ashare_margin_dev_v1"
CAL = "87ec46ead1d272bdef510aa9117ef7a37d42eb714952fc295253edee3b576e9b"
CAP = "2a32ef95720fdc454c4e0a593b616b70a6b0500353354db203b0844e04484d2c"
REUSE = set(DATES[:4])


def schedule() -> tuple[list[str], dict, dict]:
    calendar = sessions(
        json.loads(checked(ROOT / "research/short_term_reversal_v2/exchange_calendar.json", CAL))
    )
    caps = json.loads(
        gzip.decompress(
            checked(ROOT / "data/research/size_transfer_v1/study/snapshots.json.gz", CAP)
        )
    )
    caps = {d: caps[d] for d in sorted(caps) if "2021" <= d < "2023" and d != "2022-12-26"}
    days = [d for d in calendar if d < "2023"]
    windows = {t: days[days.index(t) - 6 : days.index(t)] for t in caps}
    if (
        len(caps) != 48
        or sum(map(len, caps.values())) != 8383
        or len({d for w in windows.values() for d in w}) != 288
    ):
        raise ValueError("Unexpected development calendar")
    return days, caps, windows


def request_spec(kind: str, d: str) -> tuple[str, dict, str]:
    if kind in ("sh", "sz", "sz_meta"):
        url, params, ref = endpoint(kind, DATES[0])
        if kind == "sh":
            params["detailsDate"] = d.replace("-", "")
        else:
            params["txtDate"] = d
        return url, params, ref
    if kind not in ("roster", "roster_meta"):
        raise ValueError("Unsupported exchange source")
    meta = kind == "roster_meta"
    return (
        "https://www.szse.cn/api/report/ShowReport" + ("/data" if meta else ""),
        dict(
            SHOWTYPE="JSON" if meta else "xlsx",
            CATALOGID="1834_xxpl",
            txtDate=d,
            tab1PAGENO="1",
            TABKEY="tab1",
        ),
        "https://www.szse.cn/disclosure/margin/object/index.html",
    )


class Evidence:
    def __init__(self, online: bool = False, root: Path = OUT):
        self.root = root
        self.online = online
        _, _, self.windows = schedule()
        self.all_days = {d for days in self.windows.values() for d in days}
        self.ends = {d for days in self.windows.values() for d in (days[0], days[-1])}
        self.http = requests.Session() if online else None
        self.index = {}
        self.cost = self.count = 0
        self.last = {}
        self.failures = 0
        self.restricted = False
        for f in sorted(root.glob("*.json")):
            if f.name.endswith(".request.json"):
                record = json.loads(f.read_bytes())
                self._register(record)
        self.used = {}

    def _register(self, r: dict) -> None:
        # SSE can return an HTTP 200 with a transient JSONP error instead of a table.
        if r["ok"] and r["kind"] == "sh" and r["size"] < 1024:
            body = checked(self._path(r), r["sha256"]).strip()
            msg = json.loads(body.removeprefix(b"(").removesuffix(b")"))
            if str(msg.get("success")).lower() == "false" and msg.get("error", "").startswith(
                "系统繁忙"
            ):
                r.update(ok=False, error="ExchangeBusy")
        self.index.setdefault((r["kind"], r["day"]), []).append(r)
        self.last[r["host"]] = r["start"]
        self.count += 1
        self.cost += r["charged"]
        self.failures = 0 if r["ok"] else self.failures + 1
        if r["status"] in (401, 402, 403, 429, 451):
            self.restricted = True

    def _path(self, r: dict) -> Path:
        suffix = ".retry" if r.get("retry_file") else ""
        return self.root / f"{r['kind']}_{r['day']}{suffix}.raw"

    def read(self, kind: str, d: str) -> bytes:
        if d not in (self.ends if kind in ("sz", "sz_meta") else self.all_days):
            raise ValueError("Outside development dates")
        key = (kind, d)
        if d in REUSE and kind in ("sh", "sz", "sz_meta"):
            body, proof = source(kind, d)
            self.used[f"{kind}_{d}"] = {"pilot": True, **proof}
            return body
        url, params, ref = request_spec(kind, d)
        previous = self.index.get(key, [])
        if not previous or not previous[-1]["ok"]:
            if not self.online:
                raise FileNotFoundError(key)
            self._fetch(kind, d, url, params, ref)
        r = self.index[key][-1]
        if not r["ok"] or r["url"] != url or r["params"] != params:
            raise ValueError(f"No authenticated date match: {key}")
        body = checked(self._path(r), r["sha256"])
        self.used[f"{kind}_{d}"] = r
        return body

    def _fetch(self, kind: str, d: str, url: str, params: dict, ref: str) -> None:
        host = url.split("/")[2]
        while True:
            attempts = len(self.index.get((kind, d), []))
            if (
                self.http is None
                or attempts >= 2
                or self.restricted
                or self.failures >= 3
                or self.count >= 1150
                or self.cost + 2_000_000 > 320_000_000
            ):
                raise RuntimeError(
                    f"Request stopped at {kind} {d}: {self.count} requests, {self.cost} bytes"
                )
            time.sleep(max(0, self.last.get(host, 0) + (4 if attempts else 1.05) - time.time()))
            self.root.mkdir(parents=True, exist_ok=True)
            start = time.time()
            info = dict(
                kind=kind,
                day=d,
                host=host,
                url=url,
                params=params,
                start=start,
                requested=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            )
            status = None
            error = None
            body = bytearray()
            try:
                with self.http.get(
                    url,
                    params=params,
                    headers={"Referer": ref, "Accept-Encoding": "identity"},
                    stream=True,
                    timeout=(6, 12),
                    allow_redirects=False,
                ) as response:
                    status = response.status_code
                    info["headers"] = {
                        k: response.headers.get(k)
                        for k in ("Date", "Content-Type", "Content-Length", "Last-Modified")
                    }
                    for chunk in response.iter_content(chunk_size=32768):
                        if len(body) + len(chunk) > 2_000_000 or time.time() - start > 28:
                            raise ValueError("Response budget exceeded")
                        body.extend(chunk)
            except (requests.RequestException, ValueError) as exc:
                error = type(exc).__name__
            ok = status == 200 and not error and bool(body)
            info.update(
                finished=time.time(),
                status=status,
                error=error,
                ok=ok,
                size=len(body),
                charged=2_000_000 if error else len(body),
                sha256=sha256(body).hexdigest(),
            )
            if ok:
                if attempts and self._path(info).exists():
                    info["retry_file"] = True
                with self._path(info).open("xb") as f:
                    f.write(body)
            _write_new(self.root / f"{self.count + 1:04d}_{kind}_{d}.request.json", info)
            self._register(info)
            if info["ok"]:
                return
            error = info["error"]
            print("Failed", kind, d, status, error, flush=True)
            if error == "ExchangeBusy":
                continue
            if status not in (None, 408, 500, 502, 503, 504) and error not in (
                "ConnectionError",
                "ReadTimeout",
                "ChunkedEncodingError",
            ):
                raise RuntimeError("Unexpected response; no retry")


def reports(store: Evidence, day: str) -> tuple[dict, dict, dict, dict]:
    from qtrade.data.research_margin_dev import roster
    from qtrade.data.research_margin_pilot import shanghai, shenzhen

    listing = store.read("roster", day)
    sh, _ = shanghai(day, store.read("sh", day))
    sz_status = roster(day, listing, store.read("roster_meta", day))
    sz, amounts = {}, {}
    if day in store.ends:
        sz, _ = shenzhen(day, store.read("sz", day), store.read("sz_meta", day), amounts=amounts)
    return sh, sz_status, sz, amounts


def collect() -> None:
    evidence = Evidence(online=True)
    started = time.monotonic()
    for i, (signal, window) in enumerate(evidence.windows.items(), 1):
        for day in window:
            reports(evidence, day)
        print(
            i,
            signal,
            evidence.count,
            evidence.cost,
            round(time.monotonic() - started, 1),
            flush=True,
        )


if __name__ == "__main__":
    collect()
