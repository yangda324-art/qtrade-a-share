#!/usr/bin/env python3
"""Bounded single-worker dividend evidence collection, exclusively to a new bundle."""
from __future__ import annotations

import argparse
import gzip
import json
import resource
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from qtrade.data import research_dividends
from qtrade.data.research_actions import MAX_BYTES, action_url
from qtrade.data.research_baostock import SDK_SHA256, check_sdk
from qtrade.data.research_cohort import sha256
from qtrade.data.research_dividends import read_dividends


def write_new(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def collect(normalized: Path, output: Path, sdk: Path) -> dict:
    check_sdk(sdk)
    raw_manifest = (normalized / "manifest.json").read_bytes()
    manifest = json.loads(raw_manifest)
    codes = [r["code"] for r in manifest["records"]]
    if (manifest["schema"] != "historical_cohort_normalization_v1"
            or not 1 <= len(codes) <= 100 or len(set(codes)) != len(codes)):
        raise ValueError("invalid normalized cohort")
    for code in codes:
        action_url(code)
    output.mkdir(exist_ok=False)
    write_new(output / "request.json", {
        "schema": "research_dividends_request_v1", "codes": codes,
        "normalized_manifest_sha256": sha256(raw_manifest), "sdk_sha256": SDK_SHA256,
        "years": list(research_dividends.YEARS), "year_type": "operate",
        "requested_at": datetime.now(timezone.utc).isoformat(),
        "budget": {"workers": 1, "attempts_per_stock": 1, "stock_timeout_seconds": 35,
                   "batch_timeout_seconds": 600, "max_queries": 500, "stop_after_failures": 3},
        "code_sha256": {"collector": sha256(Path(__file__).read_bytes()),
                        "adapter": sha256(Path(research_dividends.__file__).read_bytes())},
    })
    started, failures, records = time.monotonic(), 0, []
    for code in codes:
        record = {"code": code}
        try:
            if failures >= 3 or time.monotonic() - started > 565:
                raise ValueError("not_attempted_after_failure_or_time_budget")
            command = [sys.executable, str(Path(research_dividends.__file__).resolve()), str(sdk.resolve()), code]
            with tempfile.TemporaryFile() as stream, tempfile.TemporaryFile() as err:
                process = subprocess.run(command, stdout=stream, stderr=err, timeout=35, check=False)
                stream.seek(0)
                raw = stream.read(MAX_BYTES + 1)
                if process.returncode or len(raw) > MAX_BYTES:
                    err.seek(0)
                    raise ValueError(f"dividend fetch failed: {err.read(1000).decode(errors='replace')}")
            filename = f"{code}.json.gz"
            with (output / filename).open("xb") as stream:
                stream.write(gzip.compress(raw, mtime=0))
            record.update(file=filename, sha256=sha256(raw))
            record["dividends"] = read_dividends(raw, code)
            failures = 0
        except (ValueError, OSError, TypeError, KeyError, IndexError, subprocess.TimeoutExpired) as exc:
            failures += 1
            record["error"] = f"{type(exc).__name__}: {str(exc)[:600]}"
        records.append(record)
        write_new(output / f"{code}.record.json", record)
        print(f"{len(records)}/{len(codes)} {code}: {record.get('error', 'archived')}", flush=True)
        time.sleep(.1)
    divisor = 1024 ** 2 if sys.platform == "darwin" else 1024
    result = {"schema": "research_dividends_collection_v1", "records": records,
              "normalized_manifest_sha256": sha256(raw_manifest), "errors": sum("error" in r for r in records),
              "measurement": {"seconds": round(time.monotonic() - started, 3), "workers": 1,
                              "parent_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor,
                              "child_peak_rss_mib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / divisor}}
    write_new(output / "manifest.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normalized", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--allow-network", action="store_true")
    args = parser.parse_args()
    if not args.allow_network:
        parser.error("public queries require --allow-network")
    result = collect(args.normalized, args.output, args.sdk)
    print(json.dumps({k: v for k, v in result.items() if k != "records"}))
    if result["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
