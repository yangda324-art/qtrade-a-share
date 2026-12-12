#!/usr/bin/env python3
"""Offline normalization of a frozen 20-name expansion batch; no backtest approval."""
from __future__ import annotations

import argparse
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

from qtrade.data.research_cohort import read_archive, sha256  # noqa: E402
from qtrade.data.research_expansion import INPUT_PATHS, validate_expansion  # noqa: E402
from qtrade.data.research_normalization import normalize_daily, review_listing_end  # noqa: E402
from qtrade.data.research_smc_probe import sessions as calendar_sessions  # noqa: E402


def write_new(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def normalize_batch(lock_path: Path, batch: Path, output: Path) -> dict:
    """Retain suspended nulls and every selected security, including strict-QA failures."""
    if output.exists() or output.is_symlink():
        raise FileExistsError("normalization output must be new")
    if output.resolve().is_relative_to(batch.resolve()):
        raise ValueError("do not write inside the archived raw batch")
    lock = json.loads(lock_path.read_text())
    validate_expansion(ROOT, lock)
    spec = importlib.util.spec_from_file_location("frozen_expansion", ROOT / "scripts/collect_smc_expansion.py")
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    strict = collector.audit_batch(lock_path, batch)
    manifest_raw = (batch / "manifest.json").read_bytes()
    manifest = json.loads(manifest_raw)
    dates = set(calendar_sessions(json.loads((ROOT / INPUT_PATHS["calendar"]).read_text())))
    import pyarrow as pa

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    output.mkdir(parents=False, exist_ok=False)
    (output / "bars").mkdir()
    started, records = time.monotonic(), []
    try:
        for record in manifest["records"]:
            comparable, chosen, payload = None, None, None
            for attempt in record["attempts"]:
                if "file" not in attempt:
                    continue
                if attempt["file"] != f"{record['code']}.{attempt['number']}.json.gz":
                    raise ValueError("unexpected raw path")
                current = read_archive(batch / attempt["file"], attempt["sha256"])
                data = {k: v for k, v in current.items() if k != "fetched_at"}
                if comparable is not None and comparable != data:
                    raise ValueError("conflicting raw retries")
                comparable, chosen, payload = data, attempt, current
            if chosen is None:
                raise ValueError(f"no raw evidence for selected code {record['code']}; do not replace")
            frame, summary = normalize_daily(payload, code=record["code"], plan=lock["data_protocol"], sessions=dates)
            summary["listing_end_review"] = review_listing_end(frame, summary, None)
            filename = f"bars/{record['code']}.parquet"
            with (output / filename).open("xb") as stream:
                frame.to_parquet(stream, index=False, compression="zstd")
            records.append({**summary, "file": filename, "file_sha256": sha256((output / filename).read_bytes()),
                            "source_file": chosen["file"], "source_sha256": chosen["sha256"],
                            "source_fetched_at": payload["fetched_at"]})
        if len(records) != 20 or sum(r["rows"] for r in records) > 30000:
            raise ValueError("20-name/30000-row normalization budget")
        if manifest_raw != (batch / "manifest.json").read_bytes():
            raise ValueError("raw manifest changed during normalization")
        result = {"schema": "historical_cohort_normalization_v1", "source_cohort_schema": lock["schema"],
                  "source_bundle": str(batch.resolve()), "source_manifest_sha256": sha256(manifest_raw),
                  "cohort_sha256": sha256(lock_path.read_bytes()), "created_at": datetime.now(timezone.utc).isoformat(),
                  "normalized_symbols": len(records), "total_rows": sum(r["rows"] for r in records),
                  "strict_original_accepted_symbols": strict["structurally_checked"],
                  "unknown_activity_stock_sessions": sum(len(r["unknown_activity_sessions"]) for r in records),
                  "suspended_stock_sessions": sum(len(r["suspended_sessions"]) for r in records),
                  "st_stock_sessions": sum(len(r["st_sessions"]) for r in records),
                  "actual_missing_stock_sessions": sum(len(r["missing_sessions"]) for r in records),
                  "quality_review_items": sum(len(r["quality_issues"]) for r in records),
                  "nullable_policy": "suspended empty volume/amount -> null, never zero",
                  "adjustment": "unadjusted vendor 3, no price/date edits",
                  "listing_review": "no missing date is not primary certification of listing history",
                  "ready_for_returns_or_trading": False, "llm_calls": 0, "network_calls": 0,
                  "remaining_gates": ["halt_notice_checks", "corporate_action_crosscheck", "reference_and_payment_timing"],
                  "measurement": {"seconds": round(time.monotonic() - started, 3), "workers": 1,
                    "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)},
                  "code_sha256": {p: sha256((ROOT / p).read_bytes()) for p in
                    ("scripts/normalize_smc_expansion.py", "src/qtrade/data/research_normalization.py")},
                  "records": records}
        write_new(output / "manifest.json", result)
        return result
    except Exception as exc:
        write_new(output / "failure.json", {"status": "incomplete_do_not_use", "error": str(exc)[:1000]})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("protection", ROOT / "research/smc_data_readiness_v1/audit_inputs.py")
    protection = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protection)
    sys.addaudithook(protection.no_network)
    before = protection.protected_files()
    result = normalize_batch(args.lock, args.batch, args.output)
    changed = [p for p, h in before.items() if not (ROOT / p).exists() or protection.digest(ROOT / p) != h]
    if changed:
        raise RuntimeError(f"Protected file changes: {changed}")
    write_new(args.output / "protection.json", {"checked": len(before), "changed": changed})
    print(json.dumps({k: v for k, v in result.items() if k != "records"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
