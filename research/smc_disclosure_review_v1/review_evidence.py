"""Offline, sample-only disclosure ledger. Never feeds the trading application."""
from __future__ import annotations

import argparse
import gzip
import json
import resource
import sys
import time
from bisect import bisect_right
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

from fetch_evidence import ROOT, load


def first_session_after(published: str, sessions: list[str]) -> str:
    """Day-precision disclosure is usable no earlier than the next known session."""
    date.fromisoformat(published)
    if not sessions or sessions != sorted(set(sessions)) or published < sessions[0]:
        raise ValueError("Invalid or insufficient calendar")
    index = bisect_right(sessions, published)
    if index == len(sessions):
        raise ValueError("Calendar does not cover next session")
    return sessions[index]


def select_financial_version(rows: list[dict], symbol: str, period: str, metric: str,
                             as_of_session: str, sessions: list[str]) -> dict | None:
    """Select a reviewed metric vintage only, not an arbitrary latest vendor value."""
    if as_of_session not in sessions:
        raise ValueError("As-of date is not a covered session")
    candidates = []
    seen = set()
    for row in rows:
        if row.get("kind") != "financial" or (row["symbol"], row["period_end"], row["metric"]) != (symbol, period, metric):
            continue
        available = first_session_after(row["publication_date"], sessions)
        if available != row["available_from_session"] or row["publication_date"] <= row["period_end"]:
            raise ValueError("Invalid disclosure availability")
        if not Decimal(row["value_cny"]).is_finite():
            raise ValueError("Invalid metric value")
        if available in seen:
            raise ValueError("Ambiguous same-session versions")
        seen.add(available)
        if available <= as_of_session:
            candidates.append(row)
    return max(candidates, key=lambda r: r["available_from_session"]) if candidates else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output must be new; prior artifacts are immutable")
    base = Path(__file__).resolve().parent
    probe = load("ledger_probe", ROOT / "src/qtrade/data/research_smc_probe.py")
    audit = load("ledger_audit", ROOT / "research/smc_data_readiness_v1/audit_inputs.py")
    before = audit.protected_files()
    sys.addaudithook(audit.no_network)
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
    started = time.monotonic()
    inputs = json.loads((base / "review_inputs.json").read_text())
    prior_request = json.loads((ROOT / "research/smc_data_probe_v1/batch_01/request.json").read_text())
    calendar = ROOT / prior_request["protocol"]["calendar"]
    if probe.sha256(calendar.read_bytes()) != prior_request["calendar_sha256"]:
        raise ValueError("Calendar changed since original probe")
    sessions = probe.sessions(json.loads(calendar.read_text()))
    stages = ("metadata_01", "documents_01", "followup_01", "industry_snapshot_01")
    summaries = {name: json.loads((base / name / "summary.json").read_text()) for name in stages}
    archives, errors = {}, []
    for stage, summary in summaries.items():
        for row in summary["requests"]:
            if json.loads((base / stage / f"{row['label']}.record.json").read_text()) != row:
                raise ValueError("Request record mismatch")
            if "file" in row:
                raw = gzip.decompress((base / stage / row["file"]).read_bytes())
                if len(raw) != row["bytes"] or probe.sha256(raw) != row["sha256"]:
                    raise ValueError("Raw evidence integrity mismatch")
                archives[row["label"]] = row
            if row["status"] == "failed":
                errors.append({"label": row["label"], "error": row["error"]})
    metadata = summaries["metadata_01"]["results"]["pages"]
    notices = [r for page in metadata.values() for r in page["announcements"]]
    halfyear = json.loads(gzip.decompress((base / "followup_01/300027-halfyear-notices.raw.gz").read_bytes()))
    notices.extend(halfyear["announcements"])
    checked_pages = []

    def source(label: str, page: int, expected: str | None = None) -> dict:
        folder = "extract_halfyear_01" if "halfyear2023" in label else "extract_01"
        extracted = json.loads((base / folder / f"{label}.json").read_text())
        record = archives[label]
        if extracted["source_sha256"] != record["sha256"] or extracted["source_url"] != record["url"]:
            raise ValueError("Extract source mismatch")
        text = next(r["text"] for r in extracted["extracted_pages"] if r["pdf_page"] == page)
        # Numeric presence is a guard; column meanings were separately checked on PNGs.
        if expected is not None:
            formatted = format(Decimal(expected), ",.2f")
            if formatted not in "".join(text.split()):
                raise ValueError(f"Reviewed cell missing: {label} p{page} {formatted}")
        matches = [r for r in notices if record["url"] == "https://static.cninfo.com.cn/" + r["adjunctUrl"]]
        if len(matches) != 1:
            raise ValueError("No unique publication notice")
        timestamp = datetime.fromtimestamp(matches[0]["announcementTime"] / 1000, ZoneInfo("Asia/Shanghai"))
        checked_pages.append((label, page))
        return {"url": record["url"], "sha256": record["sha256"], "pdf_page": page,
                "fetched_at": record["fetched_at"], "notice_timestamp_raw": timestamp.isoformat(),
                "publication_date": timestamp.date().isoformat(),
                "date_precision": "day" if timestamp.hour == timestamp.minute == timestamp.second == 0 else "second"}

    financial, comparisons = [], []
    for code, reviewed in inputs["annual_reports"].items():
        for metric, value in zip(inputs["annual_fields"], reviewed["values"], strict=True):
            original = source(f"{code}-annual2023", reviewed["original_page"], value)
            later = source(f"{code}-annual2024", reviewed["comparison_page"], value)
            if original["publication_date"] != reviewed["publication_date"]:
                raise ValueError("Reviewed publication date mismatch")
            financial.append({"kind": "financial", "symbol": code, "period_end": "2023-12-31",
                              "metric": metric, "value_cny": value, "version": "original_notice",
                              "publication_date": original["publication_date"],
                              "available_from_session": first_session_after(original["publication_date"], sessions),
                              "source": original, "use_scope": "reviewed_sample_only"})
            comparisons.append({"symbol": code, "metric": metric, "equal": True,
                                "source": later, "later_comparative_is_first_vintage": False})
    correction = inputs["correction"]
    original = source(correction["original_label"], correction["original_page"], correction["before"])
    source(correction["correction_label"], correction["correction_page_before"], correction["before"])
    amended = source(correction["correction_label"], correction["correction_page_after"], correction["after"])
    if original["publication_date"] != correction["original_publication_date"] or amended["notice_timestamp_raw"] != correction["correction_published_at"]:
        raise ValueError("Correction timeline mismatch")
    for version, value, evidence in (("original_notice", correction["before"], original),
                                     ("correction_2023_085", correction["after"], amended)):
        financial.append({"kind": "financial", "symbol": correction["symbol"], "period_end": correction["period_end"],
                          "metric": correction["metric"], "value_cny": value, "version": version,
                          "publication_date": evidence["publication_date"],
                          "available_from_session": first_session_after(evidence["publication_date"], sessions),
                          "source": evidence, "use_scope": "reviewed_sample_only"})
    erratum = dict(inputs["erratum"])
    for key in ("correct_before_adjustment", "correct_after_adjustment"):
        erratum["source"] = source(erratum["source_label"], erratum["source_page"], erratum[key])
    erratum["prior_file_hashes"] = {key: probe.sha256((ROOT / erratum[key]).read_bytes()) for key in ("prior_inputs", "prior_report")}
    industry = inputs["industry"]
    industry_extract = json.loads((base / "extract_industry_01/review_pages.json").read_text())
    industry_record = archives["csrc-2019q4"]
    if industry_extract["source_sha256"] != industry_record["sha256"]:
        raise ValueError("Industry source mismatch")
    industry_facts = []
    for code, row in industry["records"].items():
        evidence = industry_extract["selected"][code]
        if evidence["pdf_page"] != row["pdf_page"] or code not in evidence["text"].split():
            raise ValueError("Industry reviewed page mismatch")
        industry_facts.append({"kind": "industry_snapshot", "symbol": code, **row,
                               "taxonomy": industry["taxonomy"], "snapshot_period": industry["snapshot_period"],
                               "publication_date": industry["publication_date"],
                               "available_from_session": first_session_after(industry["publication_date"], sessions),
                               "effective_from": None, "effective_to": None,
                               "continuous_membership_verified": False,
                               "source_url": industry_record["url"], "source_sha256": industry_record["sha256"],
                               "fetched_at": industry_record["fetched_at"],
                               "publication_evidence": json.loads((base / "industry_snapshot_01/request.json").read_text())})
    for row in financial:
        select_financial_version(financial, row["symbol"], row["period_end"], row["metric"], row["available_from_session"], sessions)
    changed = [p for p, digest in before.items() if not (ROOT / p).exists() or audit.digest(ROOT / p) != digest]
    if changed:
        raise RuntimeError(f"Protected files changed: {changed}")
    result = {"schema": "disclosure_sample_ledger_v1", "financial_versions": financial,
              "annual_comparisons": comparisons, "industry_snapshots": industry_facts, "erratum": erratum,
              "notice_scope": {k: {f: v[f] for f in ("total", "returned", "complete")} for k, v in metadata.items()},
              "known_source_failures": errors, "llm_calls": 0, "orders": 0, "strategy_runs": 0,
              "offline_review_network_calls": 0, "protection": {"checked": len(before), "changed": changed},
              "hashes": {"review_inputs": probe.sha256((base / "review_inputs.json").read_bytes()),
                         "reviewer": probe.sha256(Path(__file__).read_bytes()), "calendar": prior_request["calendar_sha256"]},
              "collection_measurement": {"http_requests": sum(s["measurement"]["requests"] for s in summaries.values()),
                                         "response_bytes": sum(s["measurement"]["response_bytes"] for s in summaries.values()),
                                         "seconds": round(sum(s["measurement"]["seconds"] for s in summaries.values()), 3), "workers": 1},
              "review_measurement": {"seconds": round(time.monotonic() - started, 3),
                                     "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                                           / (1024**2 if sys.platform == "darwin" else 1024), 3)},
              "gates": {"expand_collection": False, "full_fundamental_history_ready": False,
                        "continuous_industry_history_ready": False, "automatic_strategy_integration": False},
              "limitations": ["Notice category search is not proof of absence of other corrections",
                              "Currently downloaded original-notice URL is not a contemporaneous historical byte archive",
                              "Selected PDF tables were visually checked, not entire financial statements",
                              "Industry publication date does not establish individual membership effective date",
                              "Dates and values are for historical research, never executable real-time quotes"]}
    args.output.mkdir(parents=True)
    with (args.output / "ledger.json").open("x") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps({"annual_cells_compared": len(comparisons), "financial_versions": len(financial),
                      "industry_snapshots": len(industry_facts), "pages_checked": len(set(checked_pages)),
                      "source_failures": len(errors), "protected_changes": changed,
                      "collection": result["collection_measurement"], "review": result["review_measurement"]}))


if __name__ == "__main__":
    main()
