#!/usr/bin/env python3
"""Bounded offline daily audit of four frozen V2 round trips; no rule changes."""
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
TARGETS = [("sh.600376", "2024-11-29"), ("sh.600744", "2024-11-29"),
           ("sz.000547", "2024-11-29"), ("sz.000932", "2024-12-02")]
TESTS = ["tests/test_smc_exit_audit.py", "tests/test_smc_accounting.py", "tests/test_smc_trade_review.py"]
SOURCES = ["scripts/audit_smc_exits.py", "src/qtrade/backtest/smc_exit_audit.py",
           "src/qtrade/backtest/smc_trade_review.py", "src/qtrade/backtest/cohort_attribution.py",
           "research/smc_confirmation_v2/EXIT_AUDIT_PROTOCOL.md", *TESTS]
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"


def module(name: str, path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def prepare_protocol() -> dict:
    """Validate prior hashes and freeze the selected audit, without reading new paths."""
    from qtrade.data.research_smc_inputs import file_hash

    for script, filename in (("study_smc_continuation", "continuation_protocol_01.json"),
                             ("review_smc_trades", "trade_review_protocol_01.json")):
        old = module(script, f"scripts/{script}.py")
        if old.prepare_protocol() != json.loads((BASE / filename).read_bytes()):
            raise ValueError("Prior research fingerprint changed")
    files = ["continuation_protocol_01.json", "trade_review_protocol_01.json",
             "continuation_01/exploratory_validation.json", "trade_review_01/exploratory_validation.json",
             "run_01/event_audit.json", "run_01/v2/signals.json", "run_01/v2/exploratory_validation.json"]
    return {"schema": "smc_four_exit_audit_protocol_v1", "targets": [list(t) for t in TARGETS],
            "baseline_sha256": {p: file_hash(BASE / p) for p in files},
            "code_sha256": {p: file_hash(ROOT / p) for p in SOURCES},
            "purpose": "correctness_audit_not_strategy_experiment",
            "real_data_strategy_rerun": False, "network_calls": 0, "llm_calls": 0,
            "parameter_search": False, "read_2025_prices": False,
            "budget": {"workers": 1, "numeric_threads": 1, "cpu_seconds": 120, "file_mib": 16}}


def daily_markdown(audits: list[dict]) -> str:
    """Readable projection of the complete JSON evidence; no discretionary labels."""
    lines = ["# Four-cycle daily exit audit", "",
             "Prices/MA use original unadjusted coordinates. R = actual entry - fixed stop.",
             "A dash in touches means no valid intraday holding observation, NOT no trigger.",
             "OHLC after an opening exit is shown for context but is not used for decisions/peaks.",
             "Full expected/actual decisions, attempts, capacity and T+1 evidence are in audit.json.", ""]
    for a in audits:
        lines += [f"## {a['code']} {a['opened']} to {a['closed']}", "",
                  f"Status: {a['status']}. Entry {a['entry_price']:.4f}; stop {a['stop']:.6f}; "
                  f"2R {a['target2']:.6f}; 3R {a['target3']:.6f}.", "",
                  "| Date | O/H/L/C | MA60 | Stop/2R/3R touched | Close pending | Actual sells | Closing shares |",
                  "| --- | --- | ---: | --- | --- | --- | ---: |"]
        for r in a["daily"]:
            prices = "/".join(f"{p:.2f}" for p in r["ohlc"]) if r["ohlc"] else "unknown"
            ma = f"{r['ma60']:.6f}" if r["ma60"] is not None else "warming/reset"
            touched = "/".join("yes" if r["touches_while_held"][k] else "no" for k in ("stop", "target2", "target3")) if r["touches_while_held"] else "-"
            sells = "; ".join(f"{x['phase']} {x['exit']} {x['status']} {x['filled']} "
                              f"({x['reason'] or 'ok'})" for x in r["actual_attempts"] if x["side"] == "sell") or "-"
            lines.append(f"| {r['date']} | {prices} | {ma} | {touched} | {r['pending_at_close'] or '-'} | {sells} | {r['closing_quantity']} |")
        lines.append("")
    return "\n".join(lines) + "\n"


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
    protection = module("protection", "research/smc_data_readiness_v1/audit_inputs.py")
    writer = module("writer", "scripts/run_smc_backtest.py")
    sys.addaudithook(protection.no_network)
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024**2, 16 * 1024**2))
    before, started = protection.protected_files(), time.monotonic()
    protocol = prepare_protocol()
    if args.prepare:
        writer.write_new(args.protocol, protocol)
        print(json.dumps({"prepared": str(args.protocol), "paths_audited": 0}))
        return
    if json.loads(args.protocol.read_bytes()) != protocol:
        raise ValueError("Audit fingerprint changed; no silent replacement")
    with tempfile.TemporaryDirectory(prefix="qtrade-four-exit-audit-") as temp:
        os.environ.update(QTRADE_CONFIG_DIR=temp, QTRADE_PATHS__DATA_DIR=temp, QTRADE_PATHS__CACHE_DIR=temp,
                          QTRADE_PATHS__LOG_DIR=temp, QTRADE_PATHS__DB_PATH=temp + "/test.sqlite", QT_QPA_PLATFORM="offscreen")
        import pyarrow as pa
        import pytest

        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        gate = writer.TestGate()
        rc = pytest.main(["-q", "-p", "no:cacheprovider", *TESTS], plugins=[gate])
        if rc or gate.failed or gate.skipped or not gate.passed:
            raise RuntimeError("Exit audit tests failed")
        from qtrade.backtest.cohort_attribution import index_bars
        from qtrade.backtest.smc_exit_audit import audit_cycle
        from qtrade.backtest.smc_trade_review import attribute_run
        from qtrade.data.research_dataset import load_reviewed_cohort
        from qtrade.data.research_smc_inputs import SOURCES as INPUTS
        from qtrade.data.research_smc_inputs import STUDY
        from qtrade.data.research_smc_probe import sessions as calendar_sessions

        frames, events, delistings, event_audit = load_reviewed_cohort(ROOT / STUDY)
        if event_audit != json.loads((BASE / "run_01/event_audit.json").read_bytes()):
            raise ValueError("Original event audit changed")
        by_day = index_bars(frames)
        del frames
        calendar = calendar_sessions(json.loads((ROOT / INPUTS["calendar"]).read_bytes()))
        benchmark = {r["date"]: r for r in json.loads((ROOT / INPUTS["benchmarks"]).read_bytes())["series"]["sh000300"]}
        result = json.loads((BASE / "run_01/v2/exploratory_validation.json").read_bytes())
        scans = json.loads((BASE / "run_01/v2/signals.json").read_bytes())["securities"]
        review = attribute_run(result, scans, by_day, benchmark)
        if review != json.loads((BASE / "trade_review_01/exploratory_validation.json").read_bytes())["v2"]:
            raise ValueError("Whole-account review not reproduced")
        continuation = json.loads((BASE / "continuation_01/exploratory_validation.json").read_bytes())["records"]
        audits = []
        for code, opened in TARGETS:
            matches = [c for c in review["cycles"] if c["code"] == code and c["opened"] == opened]
            if len(matches) != 1:
                raise ValueError("Ambiguous audit cycle")
            cycle = matches[0]
            labels = [r for r in continuation if r["code"] == code and r["confirmed_on"] == cycle["signal"]["confirmed_on"]]
            if len(labels) != 1 or labels[0]["classification"] != "sustained_extension" or cycle["net_pnl"] >= 0:
                raise ValueError("Selected continuation/losing-cycle identity changed")
            audits.append(audit_cycle(cycle, result, calendar, by_day, events, delistings))
        changed = [p for p, h in before.items() if not (ROOT / p).exists() or protection.digest(ROOT / p) != h]
        if changed:
            raise RuntimeError(f"Protected files changed: {changed}")
        summary = {"schema": "smc_four_exit_audit_v1", "tests": vars(gate),
                   "whole_account_days_reconciled": review["daily_accounts_reconciled"],
                   "cycles": [{k: v for k, v in a.items() if k != "daily"} for a in audits],
                   "daily_rows": sum(len(a["daily"]) for a in audits),
                   "real_data_strategy_rerun": False, "network_calls": 0, "llm_calls": 0,
                   "parameter_search": False, "read_2025_prices": False, "live_orders": 0,
                   "protection": {"checked": len(before), "changed": changed},
                   "measurement": {"seconds": round(time.monotonic() - started, 3), "workers": 1,
                       "numeric_threads": 1, "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                       (1024**2 if sys.platform == "darwin" else 1024)},
                   "limitations": ["four_outcome_selected_correlated_cycles", "shared_frozen_market_fill_assumptions",
                       "no_exchange_orderbook_proof", "not_an_exit_optimization", "prior_data_evidence_limits_unchanged"]}
        args.output.mkdir(parents=False, exist_ok=False)
        for name, value in {"protocol": protocol, "summary": summary, "audit": audits}.items():
            writer.write_new(args.output / (name + ".json"), value)
        with (args.output / "DAILY.md").open("x") as stream:
            stream.write(daily_markdown(audits))
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if any(a["status"] != "verified_under_frozen_model" for a in audits):
            raise SystemExit("Audit discrepancies recorded; do not classify as rule-only losses")


if __name__ == "__main__":
    main()
