"""Use the final shared request for one official, dated industry snapshot."""
from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

from fetch_evidence import ROOT, load


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-network", action="store_true")
    args = parser.parse_args()
    if not args.allow_network:
        parser.error("Explicit network flag required")
    base = Path(__file__).resolve().parent
    output = base / "industry_snapshot_01"
    if output.exists():
        parser.error("Output already exists")
    protocol = json.loads((base / "protocol.json").read_text())
    limits = dict(protocol["limits"])
    prior = [json.loads((base / name / "summary.json").read_text())
             for name in ("metadata_01", "documents_01", "followup_01")]
    for summary in prior:
        limits["http_requests"] -= summary["measurement"]["requests"]
        limits["batch_bytes"] -= summary["measurement"]["response_bytes"]
        limits["batch_wall_seconds"] -= summary["measurement"]["seconds"]
    if limits["http_requests"] != 1 or limits["batch_bytes"] <= 0:
        raise ValueError("Expected exactly one remaining shared request")
    limits["response_bytes"] = min(limits["response_bytes"], limits["batch_bytes"])
    probe_module = load("snapshot_probe", ROOT / "src/qtrade/data/research_smc_probe.py")
    audit = load("snapshot_audit", ROOT / "research/smc_data_readiness_v1/audit_inputs.py")
    before = audit.protected_files()
    output.mkdir()
    source = "https://www.csrc.gov.cn/csrc/c100103/c1451996/content.shtml"
    url = "https://www.csrc.gov.cn/csrc/c100103/c1451996/1451996/files/1616066676808_31329.pdf"
    request = {"parent_page": source, "parent_page_publication_date": "2020-01-10",
               "date_evidence": "Official parent page inspected via web tool; day precision only",
               "snapshot_period": "2019Q4", "remaining_limits": limits,
               "scope_addendum": "One official shared snapshot, only three symbols reviewed; no universe expansion",
               "script_sha256": probe_module.sha256(Path(__file__).read_bytes())}
    with (output / "request.json").open("x") as stream:
        json.dump(request, stream, indent=2)
    probe = probe_module.Probe(output, limits)
    raw = probe.request("csrc-2019q4", url)
    valid_pdf = bool(raw and raw.startswith(b"%PDF-"))
    changed = [p for p, digest in before.items()
               if not (ROOT / p).exists() or audit.digest(ROOT / p) != digest]
    summary = {"requests": probe.records, "pdf_signature": valid_pdf,
               "protection": {"checked": len(before), "changed": changed},
               "measurement": {"requests": len(probe.records), "response_bytes": probe.bytes,
                               "seconds": round(time.monotonic() - probe.started, 3),
                               "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                                     / (1024**2 if sys.platform == "darwin" else 1024), 3)}}
    with (output / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps(summary))
    if not valid_pdf or changed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
