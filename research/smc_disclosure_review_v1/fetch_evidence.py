"""Bounded two-stage disclosure audit. Does not initialize the trading app."""
from __future__ import annotations

import argparse
import importlib.util
import json
import resource
import sys
import time
from pathlib import Path
from types import ModuleType
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]


def load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["metadata", "documents"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--allow-network", action="store_true")
    args = parser.parse_args()
    if not args.allow_network or args.output.exists():
        parser.error("Explicit network flag and new output directory required")
    if args.stage == "documents" and args.metadata is None:
        parser.error("Document stage requires existing metadata directory")
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024**2, 10 * 1024**2))
    probe_module = load("probe", ROOT / "src/qtrade/data/research_smc_probe.py")
    audit = load("audit", ROOT / "research/smc_data_readiness_v1/audit_inputs.py")
    before = audit.protected_files()
    protocol_path = Path(__file__).with_name("protocol.json")
    protocol = json.loads(protocol_path.read_text())
    limits = dict(protocol["limits"])
    prior = None
    if args.metadata:
        prior = json.loads((args.metadata / "summary.json").read_text())
        limits["http_requests"] -= prior["measurement"]["requests"]
        limits["batch_wall_seconds"] -= prior["measurement"]["seconds"]
        limits["batch_bytes"] -= prior["measurement"]["response_bytes"]
        if min(limits["http_requests"], limits["batch_wall_seconds"], limits["batch_bytes"]) <= 0:
            raise ValueError("Shared collection budget exhausted")
    args.output.mkdir(parents=True)
    request = {"stage": args.stage, "protocol": protocol, "remaining_limits": limits,
               "protocol_sha256": probe_module.sha256(protocol_path.read_bytes()),
               "script_sha256": probe_module.sha256(Path(__file__).read_bytes()),
               "probe_sha256": probe_module.sha256(Path(probe_module.__file__).read_bytes()),
               "prior_summary_sha256": probe_module.sha256((args.metadata / "summary.json").read_bytes()) if args.metadata else None}
    with (args.output / "request.json").open("x") as stream:
        json.dump(request, stream, indent=2)
    probe = probe_module.Probe(args.output, limits)
    result = {"errors": [], "pages": {}, "documents": {}}

    def fetch_json(label, url, params=None, **kwargs):
        raw = probe.request(label, url, params, **kwargs)
        if raw is None:
            raise ValueError(f"No response: {label}")
        return json.loads(raw)

    try:
        if args.stage == "metadata":
            stocks = fetch_json("stock-identities", "https://www.cninfo.com.cn/new/data/szse_stock.json")
            for code in protocol["symbols"]:
                matches = [r for r in stocks["stockList"] if r["code"] == code]
                if len(matches) != 1:
                    raise ValueError(f"Ambiguous identity: {code}")
                for category, label in (("category_ndbg_szsh", "annual"), ("category_bcgz_szsh", "corrections")):
                    params = {"pageNum": "1", "pageSize": "30", "column": "szse", "tabName": "fulltext",
                              "plate": "", "stock": f"{code},{matches[0]['orgId']}", "searchkey": "",
                              "secid": "", "category": category, "trade": "",
                              "seDate": "~".join(protocol["notice_search_period"]), "sortName": "time", "sortType": "desc", "isHLtitle": "false"}
                    payload = fetch_json(f"{code}-{label}", "https://www.cninfo.com.cn/new/hisAnnouncement/query",
                                         params, method="POST")
                    announcements = payload.get("announcements") or []
                    if any(r["secCode"] != code for r in announcements):
                        raise ValueError(f"Wrong security in announcement page: {code}")
                    result["pages"][f"{code}-{label}"] = {"total": payload.get("totalAnnouncement"),
                                                          "returned": len(announcements),
                                                          "complete": payload.get("totalAnnouncement") == len(announcements),
                                                          "announcements": announcements}
        else:
            urls = {f"{code}-annual2023": url for code, url in protocol["original_reports"].items()}
            for code in protocol["symbols"]:
                page = prior["results"]["pages"].get(f"{code}-annual", {})
                matches = [r for r in page.get("announcements", [])
                           if r["announcementTitle"].replace(" ", "").endswith("2024年年度报告")]
                if len(matches) == 1:
                    urls[f"{code}-annual2024"] = "https://static.cninfo.com.cn/" + matches[0]["adjunctUrl"]
                else:
                    result["errors"].append(f"No unique original annual2024 notice: {code}")
                candidates = [r for r in prior["results"]["pages"].get(f"{code}-corrections", {}).get("announcements", [])
                              if "2023" in r["announcementTitle"] and any(w in r["announcementTitle"] for w in ("报告", "财务", "差错"))]
                for index, row in enumerate(candidates[:1]):
                    urls[f"{code}-correction{index}"] = "https://static.cninfo.com.cn/" + row["adjunctUrl"]
                if len(candidates) > 1:
                    result["errors"].append(f"Correction document budget truncated: {code}")
            urls.update(protocol["industry_sources"])
            for label, url in urls.items():
                parsed = urlparse(url)
                if parsed.scheme != "https" or parsed.hostname not in {"static.cninfo.com.cn", "wxweb.swsresearch.com", "www.swsresearch.com"}:
                    raise ValueError("Document host outside frozen public-source scope")
                raw = probe.request(label, url)
                result["documents"][label] = {"url": url, "downloaded": raw is not None,
                                               "pdf_signature": bool(raw and raw.startswith(b"%PDF-"))}
                if raw is not None and label != "sw_history" and not raw.startswith(b"%PDF-"):
                    result["errors"].append(f"Not a PDF: {label}")
    except Exception as exc:
        result["errors"].append(f"{type(exc).__name__}: {exc}")
    changed = [p for p, digest in before.items() if not (ROOT / p).exists() or audit.digest(ROOT / p) != digest]
    summary = {"results": result, "requests": probe.records,
               "measurement": {"requests": len(probe.records), "seconds": round(time.monotonic() - probe.started, 3),
                               "response_bytes": probe.bytes, "workers": 1,
                               "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024), 3)},
               "protection": {"checked": len(before), "changed": changed}, "llm_calls": 0, "orders": 0}
    with (args.output / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=True)
    print(json.dumps({"output": str(args.output), **summary["measurement"], "errors": result["errors"], "protected_changes": changed}))
    if result["errors"] or changed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
