"""Three bounded follow-up requests: original H1 notice/PDF and system-TLS industry fetch."""
from __future__ import annotations

import gzip
import importlib.util
import json
import resource
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = Path(__file__).resolve().parent


def main() -> None:
    spec = importlib.util.spec_from_file_location("probe", ROOT / "src/qtrade/data/research_smc_probe.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    protocol = json.loads((BASE / "protocol.json").read_text())
    prior = [json.loads((BASE / folder / "summary.json").read_text()) for folder in ("metadata_01", "documents_01")]
    requests_used = sum(s["measurement"]["requests"] for s in prior)
    bytes_used = sum(s["measurement"]["response_bytes"] for s in prior)
    limits = dict(protocol["limits"])
    limits["http_requests"] -= requests_used
    limits["batch_bytes"] -= bytes_used
    limits["batch_wall_seconds"] -= sum(s["measurement"]["seconds"] for s in prior)
    if limits["http_requests"] < 3 or limits["batch_bytes"] < 3 * 1024**2:
        raise ValueError("Insufficient remaining budget")
    output = BASE / "followup_01"
    output.mkdir()
    with (output / "request.json").open("x") as stream:
        json.dump({"reason": "Verify pre-correction H1 document; retry certificate failure with verified system TLS, never disable certificate checks",
                   "planned_requests": 3, "prior_requests": requests_used, "remaining_limits": limits,
                   "script_sha256": module.sha256(Path(__file__).read_bytes())}, stream, indent=2)
    started = time.monotonic()
    probe = module.Probe(output, limits)
    errors = []
    try:
        stocks = json.loads(gzip.decompress((BASE / "metadata_01/stock-identities.raw.gz").read_bytes()))
        org = next(r["orgId"] for r in stocks["stockList"] if r["code"] == "300027")
        params = {"pageNum": "1", "pageSize": "30", "column": "szse", "tabName": "fulltext", "plate": "",
                  "stock": f"300027,{org}", "searchkey": "", "category": "category_bndbg_szsh",
                  "seDate": "2023-08-01~2023-10-31", "sortName": "time", "sortType": "asc", "isHLtitle": "false"}
        raw = probe.request("300027-halfyear-notices", "https://www.cninfo.com.cn/new/hisAnnouncement/query", params, method="POST")
        data = json.loads(raw) if raw else {}
        rows = data.get("announcements", [])
        if len(rows) != data.get("totalAnnouncement") or any(r["secCode"] != "300027" for r in rows):
            raise ValueError("Incomplete or mismatched H1 notice page")
        matches = [r for r in rows if r["announcementTitle"].replace(" ", "") == "2023年半年度报告"]
        if len(matches) != 1:
            raise ValueError("No unique original H1 report")
        adjunct = matches[0]["adjunctUrl"]
        if not adjunct.startswith("finalpage/2023-08-30/") or not adjunct.endswith(".PDF"):
            raise ValueError("Unexpected original H1 document date/path")
        probe.request("300027-halfyear2023-original", "https://static.cninfo.com.cn/" + adjunct)
        url = protocol["industry_sources"]["sw_history"]
        record = {"label": "sw_history_system_tls", "url": url, "method": "GET", "params": None,
                  "fetched_at": datetime.now(timezone.utc).isoformat(), "tls_verification": "system curl defaults; no insecure flag"}
        begin = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="qtrade-sw-source-") as temp:
            target = Path(temp) / "source.xls"
            response = subprocess.run(["/usr/bin/curl", "--silent", "--show-error", "--fail", "--noproxy", "*", "--proto", "=https",
                                       "--connect-timeout", "5", "--max-time", "20", "--max-filesize", "2097152",
                                       "--output", str(target), "--write-out", "%{http_code}", url], capture_output=True, timeout=25)
            raw = target.read_bytes() if target.exists() else b""
            record.update(http_status=response.stdout.decode(errors="replace"), returncode=response.returncode,
                          bytes=len(raw), seconds=round(time.monotonic() - begin, 3))
            if response.returncode == 0 and len(raw) <= min(2097152, limits["batch_bytes"] - probe.bytes):
                record.update(status="downloaded_not_validated", file="sw_history_system_tls.raw.gz", sha256=module.sha256(raw))
                with (output / record["file"]).open("xb") as stream:
                    stream.write(gzip.compress(raw, mtime=0))
            else:
                record.update(status="failed", error=response.stderr.decode(errors="replace")[:500])
            probe.bytes += len(raw)
            probe.records.append(record)
            with (output / "sw_history_system_tls.record.json").open("x") as stream:
                json.dump(record, stream, indent=2)
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    result = {"requests": probe.records, "errors": errors,
              "measurement": {"requests": len(probe.records), "response_bytes": probe.bytes, "seconds": round(time.monotonic() - started, 3),
                              "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024), 3)}}
    with (output / "summary.json").open("x") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({**result["measurement"], "errors": errors, "outcomes": [(r["label"], r["status"]) for r in probe.records]}))


if __name__ == "__main__":
    main()
