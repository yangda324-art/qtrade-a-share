#!/usr/bin/env python3
"""Offline SMC acceptance: frozen ten-name sample, no backtest or model calls."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import resource
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import ModuleType
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]


def load(name: str, relative: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_new(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true", help="Freeze protocol only, before reading prices")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.prepare and (args.protocol.exists() or args.output is not None):
        parser.error("Prepare requires a NEW protocol path and no output directory")
    if not args.prepare and (args.output is None or args.output.exists()):
        parser.error("Run requires a NEW output directory")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024**2, 16 * 1024**2))
    audit = load("smc_input_protection", "research/smc_data_readiness_v1/audit_inputs.py")
    sys.addaudithook(audit.no_network)
    before = audit.protected_files()
    smc = load("smc_signals", "src/qtrade/strategies/research_smc.py")
    data = load("smc_inputs", "src/qtrade/data/research_smc_inputs.py")
    if args.prepare:
        protocol = data.prepare_protocol(ROOT, smc.RULES)
        write_new(args.protocol, protocol)
        print(json.dumps({"protocol": str(args.protocol), "selected": [r["code"] for r in protocol["selected"]],
                          "prices_decoded": 0, "network_calls": 0, "llm_calls": 0}))
        return
    started = time.monotonic()
    protocol = json.loads(args.protocol.read_text())
    data.validate_protocol(ROOT, protocol, smc.RULES)
    probe = load("smc_calendar", "src/qtrade/data/research_smc_probe.py")
    calendar = json.loads((ROOT / data.SOURCES["calendar"]).read_text())
    sessions = probe.sessions(calendar)
    benchmarks = json.loads((ROOT / data.SOURCES["benchmarks"]).read_text())
    if benchmarks["review_sha256"] != data.file_hash(ROOT / data.SOURCES["benchmark_review"]):
        raise ValueError("Benchmark review mismatch")
    benchmark = [r for r in benchmarks["series"]["sh000300"] if protocol["period"][0] <= r["date"] <= protocol["period"][1]]
    events = json.loads((ROOT / data.SOURCES["events"]).read_text())
    import pyarrow as pa

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    results, total_rows = [], 0
    for selected in protocol["selected"]:
        rows = data.load_symbol(ROOT, selected, protocol["period"])
        total_rows += len(rows)
        if total_rows > protocol["budget"]["max_rows"]:
            raise ValueError("Total row budget exceeded")
        ex_dates = {r["ex_date"] for r in events if r["code"] == selected["code"]}
        result = smc.scan_symbol(selected["code"], rows, sessions, benchmark, ex_dates=ex_dates, end=protocol["period"][1])
        results.append(result)
        del rows
    changed = [p for p, sha in before.items() if not (ROOT / p).exists() or audit.digest(ROOT / p) != sha]
    if changed:
        raise RuntimeError(f"Protected files changed: {changed}")
    counts = Counter()
    for result in results:
        counts.update(result["event_counts"])
    sources = ["src/qtrade/strategies/research_smc.py", "src/qtrade/data/research_smc_inputs.py",
               "src/qtrade/data/research_smc_probe.py", "research/smc_data_readiness_v1/audit_inputs.py",
               "scripts/run_smc_signal_check.py", "research/smc_daily_v1/RESEARCH_PLAN.md"]
    summary = {"schema": "smc_daily_signal_acceptance_v1",
               "created_at": datetime.now(ZoneInfo("America/Vancouver")).isoformat(),
               "protocol_sha256": data.file_hash(args.protocol), "input_sha256": protocol["input_sha256"],
               "code_sha256": {p: data.file_hash(ROOT / p) for p in sources},
               "counts": {"symbols": len(results), "rows": total_rows, "events": dict(counts),
                          "signals": sum(len(r["signals"]) for r in results)},
               "measurement": {"seconds": round(time.monotonic() - started, 3), "workers": 1,
                               "numeric_threads": 1, "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                                                         / (1024**2 if sys.platform == "darwin" else 1024), 3)},
               "protection": {"checked": len(before), "changed": changed},
               "network_calls": 0, "llm_calls": 0, "orders": [], "performance": None,
               "parameter_search": False, "stage": "signal_acceptance_not_performance_backtest"}
    args.output.mkdir(parents=True)
    write_new(args.output / "summary.json", summary)
    write_new(args.output / "protocol.json", protocol)
    write_new(args.output / "signals.json", {"securities": results})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
