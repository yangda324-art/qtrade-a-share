#!/usr/bin/env python3
"""Single-worker bounded action collection for an immutable normalized cohort."""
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

from qtrade.data import research_actions
from qtrade.data.research_actions import MAX_BYTES, fetch_actions, parse_actions
from qtrade.data.research_cohort import sha256


def write_new(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def collect(normalized: Path, output: Path) -> dict:
    raw_manifest = (normalized / "manifest.json").read_bytes()
    manifest = json.loads(raw_manifest)
    if (manifest["schema"] != "historical_cohort_normalization_v1"
            or not 1 <= len(manifest["records"]) <= 100
            or len({r["code"] for r in manifest["records"]}) != len(manifest["records"])):
        raise ValueError("invalid normalized cohort")
    for record in manifest["records"]:
        research_actions.action_url(record["code"])
    output.mkdir(exist_ok=False)
    write_new(output / "request.json", {
        "schema": "research_actions_request_v1", "normalized_manifest_sha256": sha256(raw_manifest),
        "cohort_sha256": manifest["cohort_sha256"], "codes": [r["code"] for r in manifest["records"]],
        "start": "2020-01-01", "end": "2024-12-31", "requested_at": datetime.now(timezone.utc).isoformat(),
        "budget": {"workers": 1, "attempts_per_stock": 1, "timeout_seconds": 25,
                   "max_batch_seconds": 600, "response_bytes": MAX_BYTES, "stop_after_consecutive_failures": 3},
        "code_sha256": {"collector": sha256(Path(__file__).read_bytes()),
                        "adapter": sha256(Path(research_actions.__file__).read_bytes())},
    })
    started, failures, records = time.monotonic(), 0, []
    for source in manifest["records"]:
        code = source["code"]
        record = {"code": code}
        try:
            if failures >= 3 or time.monotonic() - started > 575:
                raise ValueError("not_attempted_after_failure_or_time_budget")
            command = [sys.executable, str(Path(__file__).resolve()), "worker", "--allow-network", "--code", code]
            with tempfile.TemporaryFile() as stream, tempfile.TemporaryFile() as err:
                result = subprocess.run(command, stdout=stream, stderr=err, timeout=25, check=False)
                stream.seek(0)
                raw = stream.read(MAX_BYTES + 1)
                if result.returncode or len(raw) > MAX_BYTES:
                    err.seek(0)
                    raise ValueError(f"action fetch failed: {err.read(1000).decode(errors='replace')}")
            filename = f"{code}.html.gz"
            with (output / filename).open("xb") as stream:
                stream.write(gzip.compress(raw, mtime=0))
            record.update(file=filename, sha256=sha256(raw), url=research_actions.action_url(code),
                          fetched_at=datetime.now(timezone.utc).isoformat())
            record["events"] = parse_actions(raw, code=code, start="2020-01-01", end="2024-12-31")
            failures = 0
        except (ValueError, OSError, TypeError, KeyError, IndexError, subprocess.TimeoutExpired) as exc:
            failures += 1
            record["error"] = f"{type(exc).__name__}: {str(exc)[:600]}"
        records.append(record)
        write_new(output / f"{code}.record.json", record)
        print(f"{len(records)}/{len(manifest['records'])} {code}: {record.get('error', 'archived')}", flush=True)
        time.sleep(.2)
    divisor = 1024 ** 2 if sys.platform == "darwin" else 1024
    result = {"schema": "research_actions_collection_v1", "normalized_manifest_sha256": sha256(raw_manifest),
              "start": "2020-01-01", "end": "2024-12-31", "records": records,
              "errors": sum("error" in r for r in records),
              "measurement": {"seconds": round(time.monotonic() - started, 3), "workers": 1,
                              "parent_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor,
                              "child_peak_rss_mib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / divisor}}
    write_new(output / "manifest.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "worker"))
    parser.add_argument("--normalized", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-network", action="store_true")
    parser.add_argument("--code")
    args = parser.parse_args()
    if not args.allow_network:
        parser.error("network requests require --allow-network")
    if args.action == "worker":
        resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_BYTES, MAX_BYTES))
        raw, _ = fetch_actions(args.code)
        sys.stdout.buffer.write(raw)
    else:
        if not args.allow_network or args.normalized is None or args.output is None:
            parser.error("collect requires --allow-network, --normalized and NEW --output")
        result = collect(args.normalized, args.output)
        print(json.dumps({k: v for k, v in result.items() if k != "records"}))
        if result["errors"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
