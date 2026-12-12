#!/usr/bin/env python3
"""Offline all-signal V2 continuation study, without strategy changes or reruns."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import resource
import sys
import tempfile
import time
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "research/smc_confirmation_v2"
TESTS = ["tests/test_smc_continuation.py", "tests/test_smc_trade_review.py",
         "tests/test_research_smc_v2.py", "tests/test_smc_accounting.py"]
SOURCES = ["scripts/study_smc_continuation.py", "src/qtrade/backtest/smc_continuation.py",
           "src/qtrade/backtest/cohort_attribution.py",
           "research/smc_confirmation_v2/CONTINUATION_PROTOCOL.md", *TESTS]
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"


def comparison_runner() -> ModuleType:
    spec = importlib.util.spec_from_file_location("comparison_runner", ROOT / "scripts/run_smc_confirmation_comparison.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_protocol() -> dict:
    """Pin labels and sources before decoding forward paths; validate frozen rules."""
    from qtrade.data.research_smc_inputs import file_hash

    original = json.loads((BASE / "protocol.json").read_bytes())
    if comparison_runner().prepare_protocol() != original:
        raise ValueError("Frozen comparison changed")
    if json.loads((BASE / "run_01/protocol.json").read_bytes()) != original:
        raise ValueError("Archived comparison protocol mismatch")
    archived = ["summary.json", "comparison.json", "event_audit.json", "v2/signals.json",
                "v2/development.json", "v2/exploratory_validation.json"]
    return {"schema": "smc_continuation_protocol_v1", "periods": original["periods"],
            "original_protocol_sha256": file_hash(BASE / "protocol.json"),
            "baseline_sha256": {p: file_hash(BASE / "run_01" / p) for p in archived},
            "code_sha256": {p: file_hash(ROOT / p) for p in SOURCES},
            "scope": "all_archived_V2_signals_original_100_stocks",
            "horizons": [5, 10], "labels_defined_in": "CONTINUATION_PROTOCOL.md",
            "entry_time_comparison": "confirmation_close_strictly_above_frozen_high5",
            "historical_only": True, "strategy_rerun": False, "parameter_search": False,
            "network_calls": 0, "llm_calls": 0, "live_orders": 0, "read_2025_prices": False,
            "budget": {"workers": 1, "numeric_threads": 1, "cpu_seconds": 120, "file_mib": 16}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.prepare and (args.protocol.exists() or args.output is not None):
        parser.error("prepare requires a NEW protocol and no output")
    if not args.prepare and (args.output is None or args.output.exists()):
        parser.error("run requires a NEW output directory")
    comparison = comparison_runner()
    audit = comparison.module("protection", "research/smc_data_readiness_v1/audit_inputs.py")
    writer = comparison.module("writer", "scripts/run_smc_backtest.py")
    sys.addaudithook(audit.no_network)
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024**2, 16 * 1024**2))
    before, started = audit.protected_files(), time.monotonic()
    protocol = prepare_protocol()
    if args.prepare:
        writer.write_new(args.protocol, protocol)
        print(json.dumps({"prepared": str(args.protocol), "forward_paths_decoded": 0}))
        return
    if json.loads(args.protocol.read_bytes()) != protocol:
        raise ValueError("Protocol/code/inputs changed; do not silently retune")
    with tempfile.TemporaryDirectory(prefix="qtrade-smc-continuation-") as temp:
        os.environ.update(QTRADE_CONFIG_DIR=temp, QTRADE_PATHS__DATA_DIR=temp, QTRADE_PATHS__CACHE_DIR=temp,
                          QTRADE_PATHS__LOG_DIR=temp, QTRADE_PATHS__DB_PATH=temp + "/test.sqlite", QT_QPA_PLATFORM="offscreen")
        import pyarrow as pa
        import pytest

        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        gate = writer.TestGate()
        rc = pytest.main(["-q", "-p", "no:cacheprovider", *TESTS], plugins=[gate])
        if rc or gate.failed or gate.skipped or not gate.passed:
            raise RuntimeError("Continuation acceptance tests failed")
        from qtrade.backtest.cohort_attribution import index_bars
        from qtrade.backtest.smc_continuation import study_period
        from qtrade.data.research_dataset import load_reviewed_cohort
        from qtrade.data.research_smc_inputs import SOURCES as INPUTS
        from qtrade.data.research_smc_inputs import STUDY, file_hash
        from qtrade.data.research_smc_probe import sessions as calendar_sessions

        frames, events, delistings, event_audit = load_reviewed_cohort(ROOT / STUDY)
        if event_audit != json.loads((BASE / "run_01/event_audit.json").read_bytes()):
            raise ValueError("Archived event audit changed")
        by_day = index_bars(frames)
        del frames
        calendar = calendar_sessions(json.loads((ROOT / INPUTS["calendar"]).read_bytes()))
        rows = json.loads((ROOT / INPUTS["benchmarks"]).read_bytes())["series"]["sh000300"]
        benchmark = {r["date"]: r for r in rows}
        if len(benchmark) != len(rows):
            raise ValueError("duplicate benchmark session")
        scans = json.loads((BASE / "run_01/v2/signals.json").read_bytes())["securities"]
        signals = [s for scan in scans for s in scan["signals"]]
        output = {}
        for period, bounds in protocol["periods"].items():
            raw = json.loads((BASE / "run_01/v2" / (period + ".json")).read_bytes())
            if raw["period"] != bounds:
                raise ValueError("Archived account period changed")
            output[period] = study_period(signals, raw, calendar, by_day, events, delistings, benchmark)
        if sum(len(v["records"]) for v in output.values()) != len(signals):
            raise ValueError("Some archived signals have no study period")
        changed = [p for p, h in before.items() if not (ROOT / p).exists() or audit.digest(ROOT / p) != h]
        if changed:
            raise RuntimeError(f"Protected files changed: {changed}")
        summary = {"schema": "smc_continuation_result_v1", "protocol_sha256": file_hash(args.protocol),
                   "signals": len(signals), "rows": event_audit["rows"], "tests": vars(gate),
                   "periods": {p: v["summary"] for p, v in output.items()},
                   "network_calls": 0, "llm_calls": 0, "live_orders": 0, "strategy_rerun": False,
                   "parameter_search": False, "read_2025_prices": False,
                   "protection": {"checked": len(before), "changed": changed},
                   "measurement": {"seconds": round(time.monotonic() - started, 3), "workers": 1,
                       "numeric_threads": 1, "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                       (1024**2 if sys.platform == "darwin" else 1024)},
                   "limitations": ["future_outcome_labels_not_entry_features", "not_executable_or_net_returns",
                       "complete_window_selection_bias", "small_correlated_sample", "not_independent_out_of_sample",
                       "universe_not_certified_PIT", "not_all_actions_primary_verified", "terminal_recoveries_unverified"]}
        args.output.mkdir(parents=False, exist_ok=False)
        for name, value in {"protocol": protocol, "summary": summary, **output}.items():
            writer.write_new(args.output / (name + ".json"), value)
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
