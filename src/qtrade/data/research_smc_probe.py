"""Small, standalone public-data probe with bounded requests and preserved evidence.

Loaded by file path to avoid application logging/settings initialization.
Endpoint parameters follow the installed AkShare 1.18.59 implementations.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
import signal
import time
from datetime import date, datetime, timedelta, timezone
from importlib.metadata import distribution
from pathlib import Path

import requests


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sessions(calendar: dict) -> list[str]:
    if calendar["timezone"] != "Asia/Shanghai" or set(calendar["years"]) != {str(y) for y in range(2020, 2025)}:
        raise ValueError("Unexpected study calendar")
    result = []
    for year, info in sorted(calendar["years"].items()):
        current, end = date(int(year), 1, 1), date(int(year), 12, 31)
        days = []
        while current <= end:
            label = current.isoformat()
            if current.weekday() < 5 and not any(a <= label <= b for a, b in info["closures"]):
                days.append(label)
            current += timedelta(days=1)
        if len(days) != info["session_count"]:
            raise ValueError("Calendar count mismatch")
        result.extend(days)
    return result


def validate_index_rows(rows: list[list], expected_dates: list[str]) -> list[dict]:
    """Validate index points, without inferring volume/amount units or fillability."""
    if len(rows) > 10000:
        raise ValueError("Index row budget exceeded")
    output = []
    for row in rows:
        if len(row) < 5:
            raise ValueError("Short OHLC row")
        day = date.fromisoformat(row[0]).isoformat()
        o, c, h, low = [float(v) for v in row[1:5]]
        if not all(math.isfinite(v) and v > 0 for v in (o, c, h, low)):
            raise ValueError("Invalid index price")
        if not low <= min(o, c) <= max(o, c) <= h:
            raise ValueError("Invalid OHLC bounds")
        output.append({"date": day, "open": o, "close": c, "high": h, "low": low})
    if [r["date"] for r in output] != expected_dates:
        raise ValueError("Index dates differ from exact calendar (gap, duplicate, order or extra date)")
    return output


def financial_sample(payload: dict, target: str = "20231231") -> dict:
    """Keep a single report vintage candidate, never substitute the latest period."""
    data = payload["result"]["data"]
    record = data["report_list"][target]
    published = str(record.get("publish_date", ""))
    if len(published) == 8 and published.isdigit():
        pub = datetime.strptime(published, "%Y%m%d").date()
    elif len(published) == 10:
        pub = date.fromisoformat(published)
    else:
        raise ValueError("Missing/ambiguous financial publication date")
    period = datetime.strptime(target, "%Y%m%d").date()
    if pub <= period:
        raise ValueError("Publication date does not follow report end")
    return {"period_end": period.isoformat(), "vendor_publish_date": pub.isoformat(),
            "vendor_publish_date_raw": published,
            "vendor_update_time_raw": record.get("update_time"),
            "vendor_data_source": record.get("data_source"), "report_type": record.get("rType"),
            "currency": record.get("rCurrency"), "items": record["data"],
            "excluded_other_periods": len(data["report_list"]) - 1,
            "original_vintage_verified": False, "ready_for_historical_features": False}


def industry_sample(payload: dict, code: str) -> dict:
    rows = payload["records"]
    if not isinstance(rows, list) or len(rows) > 500:
        raise ValueError("Invalid industry record budget")
    anomalies = []
    for row in rows:
        changed = date.fromisoformat(str(row["VARYDATE"]))
        if row["SECCODE"] != code or not date(1990, 1, 1) <= changed <= date(2024, 12, 31):
            raise ValueError("Industry identity/date mismatch")
        years = re.findall(r"(?:19|20)\d{2}", row.get("F002V", ""))
        if years and changed.year < int(years[0]):
            anomalies.append({"taxonomy": row.get("F001V"), "change_date": changed.isoformat(),
                              "reason": "change_date_precedes_taxonomy_version_year"})
    return {"records": rows, "publication_time_verified": False,
            "taxonomy_date_anomalies": anomalies,
            "empty_means": "unknown_not_no_industry", "ready_for_historical_features": False,
            "note": "VARYDATE is not independently verified known_at; taxonomy mapping to industry index also required"}


def index_window(rows: list[list], expected_dates: list[str]) -> tuple[list[dict], int]:
    """Tencent may backfill to its row count before start; exclude only that prefix."""
    if not expected_dates or len(rows) > 640:
        raise ValueError("Unexpected bounded index window")
    dates = [date.fromisoformat(row[0]).isoformat() for row in rows]
    if dates != sorted(set(dates)) or any(d > expected_dates[-1] for d in dates):
        raise ValueError("Index window has duplicate, unsorted or future dates")
    selected = [row for row, day in zip(rows, dates, strict=True) if day >= expected_dates[0]]
    return validate_index_rows(selected, expected_dates), len(rows) - len(selected)


def cninfo_headers() -> dict:
    import py_mini_racer

    source = distribution("akshare").locate_file("akshare/data/cninfo.js")
    ctx = py_mini_racer.MiniRacer()
    try:
        ctx.eval(Path(source).read_text())
        code = ctx.call("getResCode1")
    finally:
        ctx.close()
    return {"Accept-Enckey": code, "Origin": "https://webapi.cninfo.com.cn",
            "Referer": "https://webapi.cninfo.com.cn/", "X-Requested-With": "XMLHttpRequest"}


class Probe:
    """Single-process collection with exclusive outputs; zero implicit retries."""

    def __init__(self, directory: Path, limits: dict) -> None:
        self.directory = directory
        self.limits = limits
        self.started = time.monotonic()
        self.records: list[dict] = []
        self.bytes = 0
        self.failures = 0

    def request(self, label: str, url: str, params: dict | None = None, *, method: str = "GET", headers: dict | None = None) -> bytes | None:
        if (len(self.records) >= self.limits["http_requests"]
                or time.monotonic() - self.started >= self.limits["batch_wall_seconds"]
                or self.failures >= self.limits["stop_after_consecutive_failures"]):
            raise RuntimeError("Probe request budget/deadline/circuit breaker reached")
        record = {"label": label, "url": url, "params": params, "method": method,
                  "fetched_at": datetime.now(timezone.utc).isoformat(), "status": "started"}
        self.records.append(record)
        begin = time.monotonic()
        def timeout(signum, frame):
            raise TimeoutError("Probe hard request deadline")
        previous = signal.signal(signal.SIGALRM, timeout)
        remaining = self.limits["batch_wall_seconds"] - (time.monotonic() - self.started)
        signal.setitimer(signal.ITIMER_REAL, min(self.limits["request_wall_seconds"], remaining))
        try:
            with requests.Session() as client:
                client.trust_env = False
                with client.request(method, url, params=params, headers={"User-Agent": "Mozilla/5.0", **(headers or {})},
                                    timeout=(5, 12), stream=True, allow_redirects=False) as response:
                    record["http_status"] = response.status_code
                    chunks, size = [], 0
                    for chunk in response.iter_content(65536):
                        size += len(chunk)
                        self.bytes += len(chunk)
                        if size > self.limits["response_bytes"] or self.bytes > self.limits["batch_bytes"]:
                            raise ValueError("Probe response/batch byte limit reached")
                        chunks.append(chunk)
                    raw = b"".join(chunks)
                    target = self.directory / f"{label}.raw.gz"
                    with target.open("xb") as stream:
                        stream.write(gzip.compress(raw, mtime=0))
                    record.update(file=target.name, sha256=sha256(raw), bytes=len(raw),
                                  content_type=response.headers.get("Content-Type", ""))
                    if response.status_code != 200:
                        raise ValueError(f"Unexpected HTTP status {response.status_code}")
            self.failures = 0
            record["status"] = "downloaded_not_validated"
            return raw
        except Exception as exc:
            self.failures += 1
            record.update(status="failed", error_type=type(exc).__name__, error=str(exc)[:500])
            return None
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
            record["seconds"] = round(time.monotonic() - begin, 3)
            with (self.directory / f"{label}.record.json").open("x") as stream:
                json.dump(record, stream, indent=2, ensure_ascii=True)


def collect(probe: Probe, protocol: dict, expected_dates: list[str]) -> dict:
    result: dict = {"benchmarks": {}, "financial": {}, "industry": {}, "issuer_copies": {}, "errors": []}
    def fetch_json(label, url, params, **kwargs):
        raw = probe.request(label, url, params, **kwargs)
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except ValueError as exc:
            result["errors"].append({"label": label, "error": str(exc)})
            return None
    try:
        for symbol in protocol["benchmarks"]:
            entry = result["benchmarks"][symbol] = {"sources": {}, "usable_for_price_regime": False}
            raw = fetch_json(f"{symbol}-eastmoney", "https://push2his.eastmoney.com/api/qt/stock/kline/get",
                             {"secid": f"1.{symbol[2:]}", "fields1": "f1,f2,f3,f4,f5", "fields2": "f51,f52,f53,f54,f55,f56,f57,f58",
                              "klt": "101", "fqt": "0", "beg": "20200101", "end": "20241231"})
            try:
                if raw is None or raw["data"]["code"] != symbol[2:]:
                    raise ValueError("Missing/wrong index identity")
                entry["sources"]["eastmoney"] = validate_index_rows([v.split(",") for v in raw["data"]["klines"]], expected_dates)
            except (ValueError, KeyError, TypeError) as exc:
                entry["eastmoney_error"] = str(exc)
            combined = []
            for start, end in (("2020-01-01", "2021-12-31"), ("2022-01-01", "2023-12-31"), ("2024-01-01", "2024-12-31")):
                raw = fetch_json(f"{symbol}-tencent-{start[:4]}", "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get",
                                 {"param": f"{symbol},day,{start},{end},640,"})
                try:
                    if raw is None:
                        raise ValueError("No response")
                    rows = raw["data"][symbol]["day"]
                    wanted = [d for d in expected_dates if start <= d <= end]
                    normalized, excluded = index_window(rows, wanted)
                    entry.setdefault("tencent_excluded_prefix_rows", {})[start] = excluded
                    combined.extend([[r[k] for k in ("date", "open", "close", "high", "low")] for r in normalized])
                except (ValueError, KeyError, TypeError) as exc:
                    entry.setdefault("tencent_errors", []).append({"start": start, "error": str(exc)})
            try:
                entry["sources"]["tencent"] = validate_index_rows(combined, expected_dates)
            except ValueError as exc:
                entry["tencent_complete_error"] = str(exc)
            if len(entry["sources"]) == 2:
                a, b = entry["sources"].values()
                differences = [max(abs(x[k] - y[k]) for k in ("open", "close", "high", "low")) for x, y in zip(a, b, strict=True)]
                entry["max_ohlc_source_difference"] = max(differences)
                entry["sources_agree_within_0_02_points"] = max(differences) <= 0.02
                entry["usable_for_price_regime"] = entry["sources_agree_within_0_02_points"]
            else:
                entry["usable_for_price_regime"] = bool(entry["sources"])
            entry["limitations"] = ["index_points_not_investable_total_return", "activity_units_not_verified", "not_point_in_time_certified"]
        for code in protocol["sample_codes"]:
            raw = fetch_json(f"{code}-financial", "https://quotes.sina.cn/cn/api/openapi.php/CompanyFinanceService.getFinanceReport2022",
                             {"paperCode": code, "source": "lrb", "type": "0", "page": "1", "num": "40"})
            try:
                result["financial"][code] = financial_sample(raw) if raw is not None else {"error": "no_response"}
            except (ValueError, KeyError, TypeError) as exc:
                result["financial"][code] = {"error": str(exc)}
        for code, url in protocol["sources"]["issuer_report_copies"].items():
            raw = probe.request(f"{code}-issuer", url)
            result["issuer_copies"][code] = {"downloaded": raw is not None, "content_manually_verified": False}
        for code in protocol["sample_codes"]:
            raw = fetch_json(f"{code}-industry", "https://webapi.cninfo.com.cn/api/stock/p_stock2110",
                             {"scode": code[2:], "sdate": "1990-01-01", "edate": "2024-12-31"},
                             method="POST", headers=cninfo_headers())
            try:
                result["industry"][code] = industry_sample(raw, code[2:]) if raw is not None else {"error": "no_response"}
            except (ValueError, KeyError, TypeError) as exc:
                result["industry"][code] = {"error": str(exc)}
    except Exception as exc:
        result["errors"].append({"stopped": True, "error_type": type(exc).__name__, "error": str(exc)[:500]})
    result["all_planned_requests_attempted"] = len(probe.records) == 17
    return result
