#!/usr/bin/env python3
"""Offline first-batch consistency audit; not permission to run a new backtest."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

from qtrade.data.research_cohort import sha256  # noqa: E402
from qtrade.data.research_expansion_review import review_halted_rows, verify_notice  # noqa: E402


def module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def review(base: Path, output: Path) -> dict:
    if output.exists() or output.is_symlink():
        raise FileExistsError("output must be new")
    import pandas as pd
    import pyarrow as pa

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    raw_runner = module("raw_review", "scripts/collect_smc_expansion.py")
    raw_runner.audit_batch(base / "cohort.json", base / "batch_01")
    normalized = base / "normalization_01"
    manifest = json.loads((normalized / "manifest.json").read_bytes())
    raw_manifest = (base / "batch_01/manifest.json").read_bytes()
    raw_codes = [r["code"] for r in json.loads(raw_manifest)["records"]]
    if (manifest["source_manifest_sha256"] != sha256(raw_manifest)
            or manifest["cohort_sha256"] != sha256((base / "cohort.json").read_bytes())
            or [r["code"] for r in manifest["records"]] != raw_codes):
        raise ValueError("normalization/raw batch identity mismatch")
    for path, fingerprint in manifest["code_sha256"].items():
        if path not in {"scripts/normalize_smc_expansion.py", "src/qtrade/data/research_normalization.py"}:
            raise ValueError("unexpected normalization source path")
        if sha256((ROOT / path).read_bytes()) != fingerprint:
            raise ValueError("normalization source changed")
    notices_path = base / "reviewed_notices_01.json"
    notices = json.loads(notices_path.read_bytes())
    for item in notices["halt_notices"] + notices["timing_spot_checks"]:
        verify_notice(base / "notices_01", item)
        if item["code"] not in raw_codes:
            raise ValueError("notice code outside frozen batch")
    runner = module("events_review", "scripts/review_research_events.py")
    audit = runner.review(normalized, base / "actions_01", base / "dividends_01", notices_path)
    halts, events, timing = [], [], []
    action_records = json.loads((base / "actions_01/manifest.json").read_bytes())["records"]
    for record, checked, source in zip(manifest["records"], audit["records"], action_records, strict=True):
        frame = pd.read_parquet(normalized / record["file"])
        halt = review_halted_rows(frame, code=record["code"], notices=notices["halt_notices"])
        halts.extend(halt["details"])
        audit["blockers"].extend(halt["blockers"])
        if "crosscheck" not in checked:
            continue
        actions = runner.parse_actions(runner.read_response(base / "actions_01", source, ".html.gz"),
                                       code=record["code"], start="2020-01-01", end="2024-12-31")
        first = {e["ex_date"]: e for e in actions["dividends"]}
        for item in checked["crosscheck"]["events"]:
            day = item["date"]
            if item["issues"] or day not in first:
                continue
            event = {**first[day], "cash_pay_date": item["cash_pay_date"],
                     "bonus_listing_date": item["bonus_listing_date"],
                     "evidence": "entitlements_crosschecked_timing_from_baostock",
                     "timing_issues": [], "certified_point_in_time": False,
                     "primary_notice_verified": False, "crosscheck_warnings": item["warnings"]}
            events.append(event)
    for check in notices["timing_spot_checks"]:
        matching = [e for e in events if (e["code"], e["ex_date"]) == (check["code"], check["ex_date"])]
        ok = len(matching) == 1 and all(matching[0][k] == check[k]
            for k in ("record_date", "cash_pay_date", "bonus_listing_date", "cash_per_share_before_tax", "share_multiplier"))
        timing.append({"code": check["code"], "ex_date": check["ex_date"], "matched": ok, "file": check["file"]})
        if not ok:
            audit["blockers"].append({"code": check["code"], "reason": "primary_timing_check_failed"})
        else:
            matching[0]["primary_notice_verified"] = True
    if not timing:
        audit["blockers"].append({"reason": "no_primary_timing_spot_check"})
    gate = not audit["blockers"]
    report = {"schema": "smc_expansion_pilot_review_v1", "securities": audit["securities"], "rows": audit["rows"],
              "halt_review": halts, "timing_spot_checks": timing, "event_count": len(events),
              "bonus_events": sum(e["share_multiplier"] > 1 for e in events),
              "blockers": audit["blockers"], "data_consistency_gate_passed": gate,
              "collection_may_continue": gate, "ready_for_strategy_run": False,
              "primary_verified_all_events": False, "certified_point_in_time": False,
              "remaining": ["dataset_and_historical_ledger_integration", "unverified_primary_event_timing",
                            "review_remaining_fixed_cohort"],
              "llm_calls": 0, "network_calls": 0, "strategy_executed": False,
              "input_sha256": audit["input_sha256"],
              "code_sha256": {p: sha256((ROOT / p).read_bytes()) for p in
                ("scripts/review_smc_expansion.py", "src/qtrade/data/research_expansion_review.py")}}
    output.mkdir(exist_ok=False)
    for filename, value in (("audit.json", audit), ("gate.json", report),
                            ("candidate_events.json", {"ready_for_strategy_run": False, "events": events})):
        with (output / filename).open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protection = module("protection", "research/smc_data_readiness_v1/audit_inputs.py")
    sys.addaudithook(protection.no_network)
    before = protection.protected_files()
    result = review(args.base, args.output)
    changed = [p for p, h in before.items() if not (ROOT / p).exists() or protection.digest(ROOT / p) != h]
    with (args.output / "protection.json").open("x") as stream:
        json.dump({"checked": len(before), "changed": changed}, stream)
    if changed:
        raise RuntimeError(f"protected files changed: {changed}")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["data_consistency_gate_passed"] else 1)


if __name__ == "__main__":
    main()
