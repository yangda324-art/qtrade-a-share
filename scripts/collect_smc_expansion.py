#!/usr/bin/env python3
"""Freeze a disjoint 100-name extension, fetch 20 at a time, audit raw evidence only."""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import os
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

from qtrade.data import research_baostock as provider  # noqa: E402
from qtrade.data.research_cohort import audit_daily, read_archive, sha256  # noqa: E402
from qtrade.data.research_expansion import (  # noqa: E402
    INPUT_PATHS,
    prepare_expansion,
    validate_expansion,
)
from qtrade.data.research_smc_probe import sessions as calendar_sessions  # noqa: E402


def write_new(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def code_hashes() -> dict:
    paths = ["scripts/collect_smc_expansion.py", "src/qtrade/data/research_expansion.py",
             "src/qtrade/data/research_baostock.py", "src/qtrade/data/research_cohort.py",
             "src/qtrade/data/research_smc_probe.py"]
    return {p: sha256((ROOT / p).read_bytes()) for p in paths}


def fetch(lock_path: Path, output: Path, sdk: Path, batch: int) -> dict:
    lock = json.loads(lock_path.read_text())
    validate_expansion(ROOT, lock)
    provider.check_sdk(sdk)
    if type(batch) is not int or not 1 <= batch <= 5:
        raise ValueError("batch must be 1..5, exactly 20 frozen names each")
    budget = lock["budget"]
    selected = lock["collection_order"][(batch - 1) * 20:batch * 20]
    dates = set(calendar_sessions(json.loads((ROOT / INPUT_PATHS["calendar"]).read_text())))
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "request.json", {"lock_sha256": sha256(lock_path.read_bytes()), "batch": batch,
        "selected": selected, "code_sha256": code_hashes(), "budget": budget,
        "started_at": datetime.now(timezone.utc).isoformat()})
    records, failed_streak, total_rows = [], 0, 0
    started = time.monotonic()
    for code in selected:
        record = {"code": code, "attempts": []}
        for attempt in range(1, budget["attempts_per_symbol"] + 1):
            if failed_streak >= budget["stop_after_failed_symbols"] or time.monotonic() - started > budget["batch_seconds"] - 36:
                record["not_attempted_reason"] = "failure_or_wall_time_budget"
                break
            item = {"number": attempt}
            try:
                raw = provider.query(sdk, kind="daily", start=lock["data_protocol"]["start"],
                                     end=lock["data_protocol"]["end"], code=code)
                if len(raw) > provider.MAX_BYTES:
                    raise ValueError("response byte budget")
                filename = f"{code}.{attempt}.json.gz"
                with (output / filename).open("xb") as stream:
                    stream.write(gzip.compress(raw, mtime=0))
                item.update(file=filename, sha256=sha256(raw))
                payload = json.loads(raw)
                if not isinstance(payload.get("rows"), list) or len(payload["rows"]) > 1500:
                    raise ValueError("daily row shape/budget")
                item["rows_received"] = len(payload["rows"])
                item["audit"] = audit_daily(payload, code=code, plan=lock["data_protocol"], sessions=dates)
            except (ValueError, OSError, KeyError, TypeError) as exc:
                item["error"] = f"{type(exc).__name__}: {str(exc)[-700:]}"
            record["attempts"].append(item)
            write_new(output / f"{code}.{attempt}.meta.json", item)
            time.sleep(budget["pause_seconds"])
            if "audit" in item:
                record["accepted_attempt"] = attempt
                total_rows += item["audit"]["rows"]
                if total_rows > budget["batch_rows"]:
                    raise ValueError("batch row budget exceeded")
                break
            # A structural problem is evidence, not an excuse to try another stock/response.
            if "file" in item:
                break
        failed_streak = 0 if "accepted_attempt" in record else failed_streak + 1
        write_new(output / f"{code}.record.json", record)
        records.append(record)
        print(f"{len(records)}/20 {code}: " + ("raw_checked" if "accepted_attempt" in record else "needs_review_or_unavailable"), flush=True)
    divisor = 1024**2 if sys.platform == "darwin" else 1024
    manifest = {"schema": "smc_expansion_collection_v1", "lock_sha256": sha256(lock_path.read_bytes()),
                "batch": batch, "records": records, "rows": total_rows,
                "query_attempts": sum(len(r["attempts"]) for r in records),
                "ready_for_returns_or_trading": False, "llm_calls": 0,
                "measurement": {"seconds": round(time.monotonic() - started, 3), "workers": 1,
                    "numeric_threads": 1, "parent_peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor, 3),
                    "child_peak_rss_mib": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / divisor, 3)}}
    write_new(output / "manifest.json", manifest)
    return audit_batch(lock_path, output)


def audit_batch(lock_path: Path, output: Path) -> dict:
    """Re-read archives offline; structural acceptance does not approve backtest returns."""
    lock = json.loads(lock_path.read_text())
    validate_expansion(ROOT, lock)
    manifest = json.loads((output / "manifest.json").read_text())
    request = json.loads((output / "request.json").read_text())
    if (manifest.get("schema") != "smc_expansion_collection_v1" or request["code_sha256"] != code_hashes()
            or manifest["lock_sha256"] != sha256(lock_path.read_bytes())
            or request["lock_sha256"] != manifest["lock_sha256"]):
        raise ValueError("collection fingerprint mismatch")
    batch = manifest["batch"]
    if type(batch) is not int or not 1 <= batch <= 5 or request["batch"] != batch:
        raise ValueError("invalid batch identity")
    codes = lock["collection_order"][(batch - 1) * 20:batch * 20]
    if request["selected"] != codes or [r["code"] for r in manifest["records"]] != codes:
        raise ValueError("collection membership changed")
    dates = set(calendar_sessions(json.loads((ROOT / INPUT_PATHS["calendar"]).read_text())))
    checked, failures, total, suspended, st = [], [], 0, 0, 0
    for record in manifest["records"]:
        accepted = None
        for n, item in enumerate(record["attempts"], 1):
            if n > 2 or n != item["number"]:
                raise ValueError("invalid attempt sequence")
            if "file" in item:
                if item["file"] != f"{record['code']}.{n}.json.gz":
                    raise ValueError("unexpected response path")
                payload = read_archive(output / item["file"], item["sha256"])
                if "audit" in item:
                    if datetime.fromisoformat(payload["fetched_at"]) < datetime.fromisoformat(request["started_at"]):
                        raise ValueError("response predates frozen batch request")
                    check = audit_daily(payload, code=record["code"], plan=lock["data_protocol"], sessions=dates)
                    if check != item["audit"]:
                        raise ValueError("raw QA no longer reproduces")
                    if n == record.get("accepted_attempt"):
                        accepted = check
        if accepted is None:
            failures.append(record["code"])
        else:
            checked.append({"code": record["code"], **accepted})
            total += accepted["rows"]
            suspended += len(accepted["suspended_sessions"])
            st += len(accepted["st_sessions"])
    if total != manifest["rows"] or total > lock["budget"]["batch_rows"]:
        raise ValueError("audited row budget/count mismatch")
    return {"schema": "smc_expansion_raw_audit_v1", "batch": batch, "locked": len(codes),
            "structurally_checked": len(checked), "unavailable_or_invalid": failures, "rows": total,
            "full_window_symbols": sum(r["full_window"] for r in checked),
            "missing_stock_sessions": sum(len(r["missing_sessions"]) for r in checked),
            "suspended_stock_sessions": suspended, "st_stock_sessions": st,
            "ready_for_returns_or_trading": False, "replacement_symbols": [], "llm_calls": 0,
            "records": checked, "measurement": manifest["measurement"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "fetch", "audit"))
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--sdk-wheel", type=Path)
    parser.add_argument("--allow-network", action="store_true")
    args = parser.parse_args()
    if args.action == "fetch" and (not args.allow_network or args.sdk_wheel is None):
        parser.error("fetch requires --allow-network and --sdk-wheel")
    if args.action != "freeze" and args.output is None:
        parser.error("fetch/audit require --output")
    spec = importlib.util.spec_from_file_location("protection", ROOT / "research/smc_data_readiness_v1/audit_inputs.py")
    protection = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protection)
    if args.action != "fetch":
        sys.addaudithook(protection.no_network)
    before = protection.protected_files()
    if args.action == "freeze":
        result = prepare_expansion(ROOT)
        write_new(args.lock, result)
        print(json.dumps({"additional_symbols": 100, "remaining_candidates": result["selection"]["candidate_count"],
                          "quotas": result["selection"]["quotas"], "prices_decoded": 0}))
    else:
        result = fetch(args.lock, args.output, args.sdk_wheel, args.batch) if args.action == "fetch" else audit_batch(args.lock, args.output)
        print(json.dumps({k: v for k, v in result.items() if k != "records"}, ensure_ascii=False, indent=2))
    changed = [p for p, sha in before.items() if not (ROOT / p).exists() or protection.digest(ROOT / p) != sha]
    if changed:
        raise RuntimeError(f"Protected files changed: {changed}")
    if args.action == "fetch":
        write_new(args.output / "audit.json", {**result, "protection": {"checked": len(before), "changed": changed}})
        if result["unavailable_or_invalid"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
