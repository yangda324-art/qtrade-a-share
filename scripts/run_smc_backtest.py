#!/usr/bin/env python3
"""Offline fixed-rule SMC accounting: synthetic acceptance gate, then existing cohort."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import resource
import sys
import tempfile
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = ["tests/test_smc_accounting.py", "tests/test_research_smc.py", "tests/test_research_smc_inputs.py",
         "tests/test_cohort_accounting.py", "tests/test_exit_retry.py", "tests/test_smc_probe.py"]
SOURCES = ["src/qtrade/backtest/smc_accounting.py", "src/qtrade/risk/smc_historical.py",
           "src/qtrade/strategies/smc_holding.py", "src/qtrade/strategies/research_smc.py",
           "src/qtrade/execution/historical_account.py", "src/qtrade/risk/research_rules.py",
           "src/qtrade/backtest/metrics.py", "src/qtrade/data/research_dataset.py",
           "src/qtrade/data/research_smc_inputs.py", "src/qtrade/data/research_smc_probe.py",
           "research/smc_daily_v1/RESEARCH_PLAN.md", "research/smc_execution_v1/PROTOCOL.md",
           "scripts/run_smc_backtest.py", *TESTS]
PERIODS = {"development": ["2020-01-02", "2022-12-30"],
           "exploratory_validation": ["2023-01-03", "2024-12-31"]}


def write_new(path: Path, value: dict) -> None:
    def encode(item):
        if isinstance(item, Decimal):
            return str(item)
        raise TypeError(type(item).__name__)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2, default=encode)
        stream.write("\n")


class TestGate:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.skipped = 0

    def pytest_runtest_logreport(self, report) -> None:
        if report.failed:
            self.failed += 1
        if report.skipped:
            self.skipped += 1
        if report.when == "call" and report.passed:
            self.passed += 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.prepare and (args.protocol.exists() or args.output is not None):
        parser.error("Prepare requires a new protocol and no output")
    if not args.prepare and (args.output is None or args.output.exists()):
        parser.error("Run requires a new output directory")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    resource.setrlimit(resource.RLIMIT_CPU, (180, 180))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))
    spec = importlib.util.spec_from_file_location("protection", ROOT / "research/smc_data_readiness_v1/audit_inputs.py")
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    sys.addaudithook(audit.no_network)
    before = audit.protected_files()
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="qtrade-smc-accounting-") as temp:
        os.environ.update(QTRADE_CONFIG_DIR=temp, QTRADE_PATHS__DATA_DIR=temp, QTRADE_PATHS__CACHE_DIR=temp,
                          QTRADE_PATHS__LOG_DIR=temp, QTRADE_PATHS__DB_PATH=temp + "/test.sqlite", QT_QPA_PLATFORM="offscreen")
        from qtrade.data.research_smc_inputs import SOURCES as INPUTS
        from qtrade.data.research_smc_inputs import STUDY, file_hash
        from qtrade.strategies.research_smc import RULES, scan_symbol
        from qtrade.strategies.smc_holding import HOLDING_RULES

        manifest = json.loads((ROOT / INPUTS["bars"]).read_text())
        selected = [{"code": r["code"], "sha256": r["file_sha256"]} for r in manifest["records"]]
        protocol = {"schema": "smc_accounting_protocol_v1", "periods": PERIODS,
                    "selection": "all_existing_100_no_reselection", "selected": selected,
                    "signal_rules": RULES, "holding_rules": HOLDING_RULES,
                    "input_sha256": {k: file_hash(ROOT / p) for k, p in INPUTS.items()},
                    "code_sha256": {p: file_hash(ROOT / p) for p in SOURCES},
                    "budget": {"workers": 1, "numeric_threads": 1, "max_rows": 150000,
                               "max_symbols": 100, "cpu_seconds": 180, "file_mib": 32},
                    "network_calls": 0, "llm_calls": 0, "parameter_search": False,
                    "fundamentals_industry_sentiment_enabled": False, "read_2025_prices": False}
        if args.prepare:
            write_new(args.protocol, protocol)
            print(json.dumps({"prepared": str(args.protocol), "symbols": len(selected), "stock_prices_decoded": 0}))
            return
        if protocol != json.loads(args.protocol.read_text()):
            raise ValueError("Frozen inputs/code/rules changed; no silent protocol update")
        if len(selected) != 100:
            raise ValueError("Expected the existing 100-stock cohort")
        import pyarrow as pa
        import pytest

        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        gate = TestGate()
        code = pytest.main(["-q", "-p", "no:cacheprovider", *[str(ROOT / p) for p in TESTS]], plugins=[gate])
        if code != 0 or gate.failed or gate.skipped or gate.passed == 0:
            raise RuntimeError(f"Acceptance gate did not pass: {vars(gate)}")
        from qtrade.backtest.smc_accounting import run_smc_accounting
        from qtrade.data.research_dataset import load_reviewed_cohort
        from qtrade.data.research_smc_probe import sessions as calendar_sessions

        frames, events, delistings, event_audit = load_reviewed_cohort(ROOT / STUDY)
        if any(event_audit["input_sha256"][k] != protocol["input_sha256"][k] for k in event_audit["input_sha256"]):
            raise ValueError("Reviewed cohort differs from frozen inputs")
        sessions = calendar_sessions(json.loads((ROOT / INPUTS["calendar"]).read_text()))
        benchmark = json.loads((ROOT / INPUTS["benchmarks"]).read_text())
        if benchmark["review_sha256"] != protocol["input_sha256"]["benchmark_review"]:
            raise ValueError("Benchmark evidence mismatch")
        scans = []
        for security, frame in sorted(frames.items()):
            scans.append(scan_symbol(security, frame.to_dict("records"), sessions, benchmark["series"]["sh000300"],
                                     ex_dates={e["ex_date"] for e in events if e["code"] == security}, end="2024-12-31"))
        intents = [intent for scan in scans for intent in scan["signals"]]
        results = {}
        for label, (start, end) in PERIODS.items():
            results[label] = run_smc_accounting(frames, events, delistings, intents, sessions, start=start, end=end)
        changed = [p for p, sha in before.items() if not (ROOT / p).exists() or audit.digest(ROOT / p) != sha]
        if changed:
            raise RuntimeError(f"Protected files changed: {changed}")
        summary = {"schema": "smc_accounting_acceptance_v1", "created_at": datetime.now(timezone.utc).isoformat(),
                   "tests": vars(gate), "protocol_sha256": file_hash(args.protocol),
                   "rows": event_audit["rows"], "symbols": len(frames), "events": len(events),
                   "signals": len(intents), "network_calls": 0, "llm_calls": 0, "parameter_search": False,
                   "results": {k: {f: v[f] for f in ("counts", "performance", "fees", "modeled_slippage",
                               "first_unknown_valuation_date", "final_account")} for k, v in results.items()},
                   "protection": {"checked": len(before), "changed": changed},
                   "measurement": {"seconds": round(time.monotonic() - started, 3), "workers": 1, "numeric_threads": 1,
                       "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                                             (1024**2 if sys.platform == "darwin" else 1024), 3)}}
        args.output.mkdir(parents=True)
        for name, value in {"protocol": protocol, "summary": summary, "signals": {"securities": scans},
                            "event_audit": event_audit, **results}.items():
            write_new(args.output / (name + ".json"), value)
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
