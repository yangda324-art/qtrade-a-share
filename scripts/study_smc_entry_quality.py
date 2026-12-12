#!/usr/bin/env python3
"""Offline V2 entry diagnosis with separate causal information and future labels."""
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
TESTS = ["tests/test_smc_entry_quality.py", "tests/test_smc_trade_review.py",
         "tests/test_research_smc_v2.py", "tests/test_smc_continuation.py"]
SOURCES = ["scripts/study_smc_entry_quality.py", "src/qtrade/backtest/smc_entry_quality.py",
           "src/qtrade/backtest/smc_continuation.py", "research/smc_entry_quality_v1/PROTOCOL.md", *TESTS]
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"


def module(name: str, path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def prepare_protocol() -> dict:
    """Pin inputs/old results/definitions without decoding new diagnostic paths."""
    from qtrade.data.research_smc_inputs import file_hash

    review = module("old_review", "scripts/review_smc_trades.py").prepare_protocol()
    if review != json.loads((BASE / "trade_review_protocol_01.json").read_bytes()):
        raise ValueError("Frozen V2/trade review changed")
    protection = module("old_protection", "scripts/run_smc_profit_protection.py").prepare_protocol()
    if protection != json.loads((ROOT / "research/smc_profit_protection_v1/protocol.json").read_bytes()):
        raise ValueError("Frozen protection study changed")
    archives = ["run_01/protocol.json", "run_01/event_audit.json", "run_01/v2/signals.json",
                "run_01/v2/development.json", "run_01/v2/exploratory_validation.json",
                "trade_review_01/development.json", "trade_review_01/exploratory_validation.json"]
    return {"schema": "smc_entry_quality_protocol_v1", "periods": review["periods"],
            "baseline_sha256": {p: file_hash(BASE / p) for p in archives},
            "source_sha256": {p: file_hash(ROOT / p) for p in SOURCES},
            "scope": "all_41_archived_V2_signals_original_100_stocks_original_fills",
            "prefix_checks": "one_per_signal_original_scanner_only_historical_prefix",
            "primary": "closed_loss_close_below_1r_before_first_sale",
            "account_backtests": 0, "parameter_search": False, "llm_calls": 0, "network_calls": 0,
            "live_orders": 0, "read_2025_prices": False,
            "budget": {"workers": 1, "numeric_threads": 1, "cpu_seconds": 120,
                       "file_mib": 16, "max_symbols": 100, "max_rows": 150000}}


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
    audit = module("protection", "research/smc_data_readiness_v1/audit_inputs.py")
    writer = module("writer", "scripts/run_smc_backtest.py")
    sys.addaudithook(audit.no_network)
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024**2, 16 * 1024**2))
    before, started = audit.protected_files(), time.monotonic()
    protocol = prepare_protocol()
    if args.prepare:
        writer.write_new(args.protocol, protocol)
        print(json.dumps({"prepared": str(args.protocol), "prices_decoded": 0}))
        return
    if protocol != json.loads(args.protocol.read_bytes()):
        raise ValueError("Diagnostic definition/code/archive changed")
    with tempfile.TemporaryDirectory(prefix="qtrade-smc-entry-quality-") as temp:
        os.environ.update(QTRADE_CONFIG_DIR=temp, QTRADE_PATHS__DATA_DIR=temp, QTRADE_PATHS__CACHE_DIR=temp,
                          QTRADE_PATHS__LOG_DIR=temp, QTRADE_PATHS__DB_PATH=temp + "/test.sqlite", QT_QPA_PLATFORM="offscreen")
        import pyarrow as pa
        import pytest

        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        gate = writer.TestGate()
        rc = pytest.main(["-q", "-p", "no:cacheprovider", *TESTS], plugins=[gate])
        if rc or gate.failed or gate.skipped or not gate.passed:
            raise RuntimeError("Entry-quality acceptance failed")
        from qtrade.backtest.cohort_attribution import index_bars
        from qtrade.backtest.smc_entry_quality import study_period
        from qtrade.data.research_dataset import load_reviewed_cohort
        from qtrade.data.research_smc_inputs import SOURCES as INPUTS
        from qtrade.data.research_smc_inputs import STUDY
        from qtrade.data.research_smc_probe import sessions as calendar_sessions

        frames, events, delistings, event_audit = load_reviewed_cohort(ROOT / STUDY)
        if event_audit != json.loads((BASE / "run_01/event_audit.json").read_bytes()):
            raise ValueError("Frozen data audit differs")
        by_day = index_bars(frames)
        del frames
        calendar = calendar_sessions(json.loads((ROOT / INPUTS["calendar"]).read_bytes()))
        index = json.loads((ROOT / INPUTS["benchmarks"]).read_bytes())["series"]["sh000300"]
        benchmark = {r["date"]: r for r in index}
        if len(benchmark) != len(index):
            raise ValueError("Duplicate benchmark session")
        scans = json.loads((BASE / "run_01/v2/signals.json").read_bytes())["securities"]
        output = {}
        for period, bounds in protocol["periods"].items():
            raw = json.loads((BASE / "run_01/v2" / (period + ".json")).read_bytes())
            if raw["period"] != bounds:
                raise ValueError("Account period mismatch")
            diagnosis = study_period(scans, raw, calendar, by_day, events, delistings, benchmark)
            if diagnosis["original_reconciliation"] != json.loads((BASE / "trade_review_01" / (period + ".json")).read_bytes())["v2"]:
                raise ValueError("Original account attribution not reproduced")
            output[period] = diagnosis
        count = sum(len(v["records"]) for v in output.values())
        if count != sum(len(s["signals"]) for s in scans) or count != 41:
            raise ValueError("Lost/extra archived signals")
        changed = [p for p, h in before.items() if not (ROOT / p).exists() or audit.digest(ROOT / p) != h]
        if changed:
            raise RuntimeError(f"Protected files changed: {changed}")
        summary = {"schema": "smc_entry_quality_result_v1", "signals": count,
                   "prefix_checks": count, "symbols": len(scans), "rows": event_audit["rows"],
                   "tests": vars(gate), "periods": {p: {"summary": d["summary"], "groups": d["groups"],
                       "primary_overlapping_holding_clusters": d["primary_overlapping_holding_clusters"],
                       "account_days_reconciled": d["original_reconciliation"]["daily_accounts_reconciled"]} for p, d in output.items()},
                   "original_accounts_match": True, "account_backtests": 0, "network_calls": 0,
                   "llm_calls": 0, "live_orders": 0, "parameter_search": False, "read_2025_prices": False,
                   "protection": {"checked": len(before), "changed": changed},
                   "measurement": {"seconds": round(time.monotonic() - started, 3), "workers": 1,
                       "numeric_threads": 1, "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                       (1024**2 if sys.platform == "darwin" else 1024)},
                   "limitations": ["outcome_conditioned_not_causal_or_predictive_validation", "small_correlated_sample",
                       "reused_validation_period", "first_sale_day_excluded_extrema_not_executable",
                       "frozen_PIT_corporate_action_and_execution_limits_unchanged"]}
        args.output.mkdir(exist_ok=False)
        for name, data in {"protocol": protocol, "summary": summary, **output}.items():
            writer.write_new(args.output / (name + ".json"), data)
        print(json.dumps({k: v for k, v in summary.items() if k != "periods"}, indent=2))
        for period, data in output.items():
            print(json.dumps({"period": period, "groups": {k: {f: v[f] for f in (
                "signals", "net_pnl", "high_1r", "early_break", "not_above_old_high5", "exits")}
                for k, v in data["groups"].items()}}, indent=2))


if __name__ == "__main__":
    main()
