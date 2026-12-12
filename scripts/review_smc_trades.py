#!/usr/bin/env python3
"""Read-only review of registered V1/V2 trades, without new strategy experiments."""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "research/smc_confirmation_v2"
TESTS = ["tests/test_smc_trade_review.py", "tests/test_smc_accounting.py", "tests/test_cohort_attribution.py"]
OWN_SOURCES = ["scripts/review_smc_trades.py", "src/qtrade/backtest/smc_trade_review.py",
               "src/qtrade/backtest/cohort_attribution.py", *TESTS]
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"


def prepare_protocol() -> dict:
    from qtrade.data.research_smc_inputs import file_hash

    comparison = load_comparison_runner()
    original = json.loads((BASE / "protocol.json").read_bytes())
    if comparison.prepare_protocol() != original:
        raise ValueError("Frozen V1/V2 experiment changed")
    if json.loads((BASE / "run_01/protocol.json").read_bytes()) != original:
        raise ValueError("Archived comparison protocol mismatch")
    files = ["summary.json", "comparison.json", "event_audit.json"] + [
        f"{v}/{name}.json" for v in ("v1", "v2") for name in ("signals", "development", "exploratory_validation")]
    return {"schema": "smc_fixed_trade_review_protocol_v1", "comparison_protocol_sha256": file_hash(BASE / "protocol.json"),
            "baseline_sha256": {p: file_hash(BASE / "run_01" / p) for p in files},
            "code_sha256": {p: file_hash(ROOT / p) for p in OWN_SOURCES},
            "periods": original["periods"], "hypothesis_search": False, "strategy_rerun": False,
            "scope": "original_fills_only_fail_closed_on_non_fill_journal",
            "path": "entry_to_before_first_sale_complete_daily_bars_only",
            "reclaim_failure_label": "close_below_fixed_confirmation_high_within_first3_observed_sessions",
            "cost_addback": "same_quantities_idle_cash_not_reinvested_not_counterfactual_strategy",
            "setup_link": "security_and_sweep_date_not_similar_patterns",
            "network_calls": 0, "llm_calls": 0, "read_2025_prices": False,
            "budget": {"workers": 1, "numeric_threads": 1, "cpu_seconds": 120, "file_mib": 16}}


def load_comparison_runner():
    import importlib.util

    spec = importlib.util.spec_from_file_location("comparison_runner", ROOT / "scripts/run_smc_confirmation_comparison.py")
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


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
    comparison = load_comparison_runner()
    audit = comparison.module("protection", "research/smc_data_readiness_v1/audit_inputs.py")
    writer = comparison.module("writer", "scripts/run_smc_backtest.py")
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024**2, 16 * 1024**2))
    sys.addaudithook(audit.no_network)
    before, started = audit.protected_files(), time.monotonic()
    protocol = prepare_protocol()
    if args.prepare:
        writer.write_new(args.protocol, protocol)
        print(json.dumps({"prepared": str(args.protocol), "strategy_rerun": False}))
        return
    if json.loads(args.protocol.read_bytes()) != protocol:
        raise ValueError("Review code/results changed; no silent replacement")
    with tempfile.TemporaryDirectory(prefix="qtrade-smc-trade-review-") as temp:
        os.environ.update(QTRADE_CONFIG_DIR=temp, QTRADE_PATHS__DATA_DIR=temp, QTRADE_PATHS__CACHE_DIR=temp,
                          QTRADE_PATHS__LOG_DIR=temp, QTRADE_PATHS__DB_PATH=temp + "/test.sqlite", QT_QPA_PLATFORM="offscreen")
        import pyarrow as pa
        import pytest

        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        gate = writer.TestGate()
        rc = pytest.main(["-q", "-p", "no:cacheprovider", *TESTS], plugins=[gate])
        if rc or gate.failed or gate.skipped or not gate.passed:
            raise RuntimeError("Trade review tests failed")
        from qtrade.backtest.cohort_attribution import index_bars
        from qtrade.backtest.smc_trade_review import attribute_run, compare_setups
        from qtrade.data.research_dataset import load_reviewed_cohort
        from qtrade.data.research_smc_inputs import SOURCES, STUDY

        frames, _, _, event_audit = load_reviewed_cohort(ROOT / STUDY)
        if event_audit != json.loads((BASE / "run_01/event_audit.json").read_bytes()):
            raise ValueError("Original event audit changed")
        by_day = index_bars(frames)
        del frames
        benchmark = {r["date"]: r for r in json.loads((ROOT / SOURCES["benchmarks"]).read_bytes())["series"]["sh000300"]}
        scans = {v: json.loads((BASE / "run_01" / v / "signals.json").read_bytes())["securities"] for v in ("v1", "v2")}
        output = {}
        for period in protocol["periods"]:
            raw = {v: json.loads((BASE / "run_01" / v / (period + ".json")).read_bytes()) for v in ("v1", "v2")}
            reviews = {v: attribute_run(raw[v], scans[v], by_day, benchmark) for v in ("v1", "v2")}
            reviews["setup_links"] = compare_setups(reviews["v2"]["cycles"], scans["v1"], raw["v1"])
            output[period] = reviews
        changed = [p for p, h in before.items() if not (ROOT / p).exists() or audit.digest(ROOT / p) != h]
        if changed:
            raise RuntimeError(f"Protected files changed: {changed}")
        summary = {"schema": "smc_fixed_trade_review_v1", "tests": vars(gate), "network_calls": 0, "llm_calls": 0,
                   "parameter_search": False, "strategy_rerun": False, "read_2025_prices": False,
                   "periods": {p: {v: {k: output[p][v][k] for k in ("bridge", "closed", "by_terminal_reason", "path_status_counts")}
                                   for v in ("v1", "v2")} for p in output},
                   "protection": {"checked": len(before), "changed": changed},
                   "measurement": {"seconds": round(time.monotonic() - started, 3), "workers": 1, "numeric_threads": 1,
                       "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                         (1024**2 if sys.platform == "darwin" else 1024)},
                   "limitations": ["post_hoc_description_not_causal_exit_experiment", "few_correlated_trades",
                       "not_independent_out_of_sample", "daily_extrema_are_not_executable_returns",
                       "original_data_tax_fills_and_delisting_assumptions_unchanged"]}
        args.output.mkdir(parents=False, exist_ok=False)
        for name, value in {"protocol": protocol, "summary": summary, **output}.items():
            writer.write_new(args.output / (name + ".json"), value)
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
