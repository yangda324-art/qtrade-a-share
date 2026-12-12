"""Offline review of the frozen small SMC probe; writes only a new review directory."""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import re
import resource
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import ModuleType

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[2]


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Review output must be new; original batch is immutable")
    started = time.monotonic()
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
    probe = load_module("probe", ROOT / "src/qtrade/data/research_smc_probe.py")
    audit = load_module("audit", ROOT / "research/smc_data_readiness_v1/audit_inputs.py")
    protected = audit.protected_files()
    summary = json.loads((args.batch / "summary.json").read_text())
    request = json.loads((args.batch / "request.json").read_text())
    protocol = request["protocol"]
    calendar = ROOT / protocol["calendar"]
    if probe.sha256(calendar.read_bytes()) != request["calendar_sha256"]:
        raise ValueError("Calendar changed since collection")
    dates = probe.sessions(json.loads(calendar.read_text()))
    inputs_path = Path(__file__).with_name("review_inputs.json")
    evidence = json.loads(inputs_path.read_text())
    records = {r["label"]: r for r in summary["requests"]}

    def read_raw(label):
        record = records[label]
        if record["file"] != f"{label}.raw.gz":
            raise ValueError("Unexpected archive name")
        if json.loads((args.batch / f"{label}.record.json").read_text()) != record:
            raise ValueError("Request record mismatch")
        raw = gzip.decompress((args.batch / record["file"]).read_bytes())
        if len(raw) != record["bytes"] or probe.sha256(raw) != record["sha256"]:
            raise ValueError("Raw response integrity mismatch")
        return raw

    result = {"schema": "smc_probe_offline_review_v1", "benchmarks": {}, "financial": {}, "industry": {},
              "network_requests": 0, "llm_calls": 0, "strategy_runs": 0, "orders": 0,
              "raw_batch": str(args.batch),
              "original_batch_rewritten": False,
              "hashes": {"collection_request": probe.sha256((args.batch / "request.json").read_bytes()),
                         "collection_summary": probe.sha256((args.batch / "summary.json").read_bytes()),
                         "reviewer": probe.sha256(Path(__file__).read_bytes()),
                         "review_inputs": probe.sha256(inputs_path.read_bytes()),
                         "parser": probe.sha256(Path(probe.__file__).read_bytes())}}
    accepted = {}
    for symbol in protocol["benchmarks"]:
        em = json.loads(read_raw(f"{symbol}-eastmoney"))
        if em["data"]["code"] != symbol[2:]:
            raise ValueError("Index identity mismatch")
        primary = probe.validate_index_rows([r.split(",") for r in em["data"]["klines"]], dates)
        other, excluded = [], {}
        for start, end in (("2020-01-01", "2021-12-31"), ("2022-01-01", "2023-12-31"), ("2024-01-01", "2024-12-31")):
            raw = json.loads(read_raw(f"{symbol}-tencent-{start[:4]}"))
            rows, prefix = probe.index_window(raw["data"][symbol]["day"], [d for d in dates if start <= d <= end])
            other.extend(rows)
            excluded[start] = prefix
        if [r["date"] for r in other] != dates:
            raise ValueError("Cross-check calendar mismatch")
        difference = max(abs(x[k] - y[k]) for x, y in zip(primary, other, strict=True)
                         for k in ("open", "close", "high", "low"))
        passed = difference <= 0.02
        result["benchmarks"][symbol] = {"accepted_for_historical_price_regime": passed,
                                         "rows_per_source": len(primary), "dates": [dates[0], dates[-1]],
                                         "max_ohlc_difference_points": round(difference, 8),
                                         "tencent_excluded_prefix_rows": excluded,
                                         "raw_sources": [r for r in records if r.startswith(symbol)]}
        if passed:
            accepted[symbol] = primary

    for code in protocol["sample_codes"]:
        vendor = probe.financial_sample(json.loads(read_raw(f"{code}-financial")))
        reviewed = evidence["reports"][code]
        soup = BeautifulSoup(read_raw(f"{code}-issuer"), "html.parser")
        text = soup.get_text(" ", strip=True)
        announced = re.search(r"公告日期\s*:\s*(\d{4}-\d{2}-\d{2})", text)
        if not announced or announced.group(1) != reviewed["publication_date"] or reviewed["business_keyword"] not in text:
            raise ValueError("Issuer date/business evidence mismatch")
        rows = [[td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"], recursive=False)]
                for tr in soup.find_all("tr")]
        # Use the first annual financial-summary row, not later quarter/subsidiary tables.
        checks = {}
        for field, vendor_field, labels in (
            ("revenue_cny", "BIZINCO", ("营业收入", "营业收入（元）")),
            ("parent_net_income_cny", "PARENETP", ("归属于上市公司股东的净利润", "归属于上市公司股东的净利润（元）")),
        ):
            row = next(r for r in rows if len(r) >= 2 and r[0] in labels)
            issuer_value = Decimal(row[1].replace(",", ""))
            expected = Decimal(reviewed[field])
            values = [Decimal(i["item_value"]) for i in vendor["items"] if i["item_field"] == vendor_field]
            checks[field] = {"issuer": str(issuer_value), "vendor": str(values[0]) if len(values) == 1 else None,
                             "match": len(values) == 1 and values[0] == issuer_value == expected}
        result["financial"][code] = {"period_end": vendor["period_end"],
                                     "issuer_publication_date": reviewed["publication_date"],
                                     "date_precision": evidence["date_precision"],
                                     "vendor_publish_date": vendor["vendor_publish_date"],
                                     "vendor_publish_date_raw": vendor["vendor_publish_date_raw"],
                                     "publication_dates_match": vendor["vendor_publish_date"] == reviewed["publication_date"],
                                     "vendor_update_time_utc": datetime.fromtimestamp(vendor["vendor_update_time_raw"], timezone.utc).isoformat(),
                                     "earliest_conservative_session_for_verified_fields": next(d for d in dates if d > reviewed["publication_date"]),
                                     "verified_fields": checks, "other_periods_quarantined": vendor["excluded_other_periods"],
                                     "issuer_url": protocol["sources"]["issuer_report_copies"][code],
                                     "full_fundamentals_ready": False, "raw_vendor_metadata_ready": False,
                                     "whole_statement_original_vintage_verified": False}
        result["industry"][code] = probe.industry_sample(json.loads(read_raw(f"{code}-industry")), code[2:])
        result["industry"][code]["business_crosscheck_scope"] = reviewed["business_assessment"]
    changed = [p for p, digest in protected.items() if not (ROOT / p).exists() or audit.digest(ROOT / p) != digest]
    if changed:
        raise RuntimeError(f"Protected files changed: {changed}")
    result["protection"] = {"checked": len(protected), "changed": changed}
    result["measurement"] = {"workers": 1, "seconds": round(time.monotonic() - started, 3),
                             "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024), 3)}
    result["decision"] = {"benchmark_scope": "2020-2024 daily price-only market regime research; not investable total returns or live prices",
                          "expand_collection_now": False, "fundamentals_blocked": True, "historical_industry_blocked": True,
                          "next": "Resolve original publication and revision vintages and taxonomy membership intervals in the same three-name sample first"}
    args.output.mkdir(parents=True)
    with (args.output / "review.json").open("x") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=True)
    with (args.output / "benchmarks.json").open("x") as stream:
        json.dump({"scope": result["decision"]["benchmark_scope"], "source": "eastmoney", "crosscheck": "tencent",
                   "review_sha256": probe.sha256((args.output / "review.json").read_bytes()), "series": accepted}, stream, indent=2)
    print(json.dumps({"output": str(args.output), "accepted_benchmarks": len(accepted),
                      "financial_date_mismatches": sum(not r["publication_dates_match"] for r in result["financial"].values()),
                      "industry_date_anomalies": sum(len(r["taxonomy_date_anomalies"]) for r in result["industry"].values()),
                      **result["measurement"], "protected_changes": len(changed)}))


if __name__ == "__main__":
    main()
