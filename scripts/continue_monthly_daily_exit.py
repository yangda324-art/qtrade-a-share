#!/usr/bin/env python3
"""Authorized engineering retry: actual slots 2-4, with unchanged strategy/gates."""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "research/monthly_daily_exit_v1"
STUDY = PARENT / "continuation_01"
FILES = ["scripts/continue_monthly_daily_exit.py", "tests/test_monthly_daily_exit_continuation.py",
         "research/monthly_daily_exit_v1/continuation_01/AMENDMENT.md"]
CASES = (("development", "development", 1), ("exploration", "exploration", 1),
         ("exploration_stress", "exploration", 2))

spec = importlib.util.spec_from_file_location("continued_daily_exit", ROOT / "scripts/run_monthly_daily_exit.py")
daily = importlib.util.module_from_spec(spec)
spec.loader.exec_module(daily)
monthly = daily.monthly


def validate_origin(summary: dict, ledger: list[dict]) -> None:
    expected = [
        {"new_slot": 1, "monthly_series_slot": 4, "name": "development", "stage": "development",
         "cost_multiplier": 1, "event": "started"},
        {"new_slot": 1, "name": "development", "event": "failed",
         "error": "ValueError: Original monthly signal/selection changed"},
    ]
    if (ledger != expected or summary["status"] != "stopped_execution_error"
            or summary["new_backtests_used"] != 1 or summary["new_backtests_max"] != 3
            or summary["prior_monthly_backtests"] != 3 or summary["monthly_series_total"] != 4
            or summary["gates"] or summary["per_case"] or summary["chart"] is not None
            or summary["protection"]["changed"] or summary["protection"]["frozen_sha256_changed"]):
        raise ValueError("Origin is not the authorized single engineering failure")


def prepare_protocol() -> dict:
    from qtrade.backtest.monthly_daily_exit import RULES

    parent = json.loads((PARENT / "protocol.json").read_bytes())
    if monthly.prepare_protocol() != json.loads((monthly.STUDY / "protocol.json").read_bytes()):
        raise ValueError("Original monthly strategy/data evidence drifted")
    if parent["rules"] != RULES or parent["gates"] != daily.GATES or parent["periods"] != monthly.PERIODS:
        raise ValueError("Candidate rules, gates or periods changed")
    validate_origin(json.loads((PARENT / "run_01/summary.json").read_bytes()),
                    [json.loads(s) for s in (PARENT / "run_01/attempts.jsonl").read_text().splitlines()])
    repaired = json.loads((PARENT / "repair_01/verification/checks.json").read_bytes())
    if not monthly.checks_passed(repaired):
        raise ValueError("Comparator repair checks did not pass")
    for name, expected in (parent["baseline_sha256"] | parent["original_code_sha256"]
                           | repaired["tested_code_sha256"]).items():
        if daily.digest(ROOT / name) != expected:
            raise ValueError(f"Frozen archive or repaired source changed: {name}")
    allowed = {"scripts/run_monthly_daily_exit.py", "tests/test_monthly_daily_exit_runner.py"}
    for name, expected in parent["code_sha256"].items():
        path = PARENT / "failure_snapshot" / Path(name).name if name in allowed else ROOT / name
        if daily.digest(path) != expected:
            raise ValueError("Failed-version evidence or candidate engine changed")
    if daily.digest(PARENT / "verification/checks.json") != parent["verification_sha256"]:
        raise ValueError("Original verification evidence changed")
    # Only research records, never price caches or sealed 2025 files.
    evidence = [PARENT / "protocol.json", PARENT / "PROTOCOL.md", PARENT / "FINDINGS.md"]
    for folder in ("run_01", "verification", "failure_snapshot", "repair_01"):
        evidence.extend(p for p in (PARENT / folder).rglob("*") if p.is_file())
    hashes = {p: daily.digest(ROOT / p) for p in FILES}
    verification = STUDY / "verification/checks.json"
    if verification.exists() and json.loads(verification.read_bytes())["tested_code_sha256"] != hashes:
        raise ValueError("Continuation changed after verification")
    return {"schema": "monthly_daily_exit_continuation_v1",
            "authorization": "one_extra_engineering_retry_actual_start_cap_four",
            "parent_evidence_sha256": {str(p.relative_to(ROOT)): daily.digest(p) for p in sorted(evidence)},
            "repaired_code_sha256": repaired["tested_code_sha256"], "code_sha256": hashes,
            "baseline_sha256": parent["baseline_sha256"], "original_code_sha256": parent["original_code_sha256"],
            "verification_sha256": daily.digest(verification) if verification.exists() else None,
            "rules": parent["rules"], "gates": parent["gates"], "periods": parent["periods"],
            "input_sha256": parent["input_sha256"], "selected": parent["selected"],
            "event_audit_sha256": parent["event_audit_sha256"], "baseline_paths": parent["baseline_paths"],
            "versions": parent["versions"], "strategy_changed": False,
            "previous_failed_starts": 1, "remaining_actual_slots": [2, 3, 4], "actual_start_cap": 4,
            "prior_monthly_backtests": 3, "monthly_series_cumulative_max": 7,
            "budget": parent["budget"] | {"max_backtests": 4, "remaining_backtests": 3},
            "stop_on_failed_gate_or_exception": True, "read_2025_prices": False,
            "network_calls": 0, "llm_calls": 0, "parameter_search": False, "production_changed": False,
            "independent_out_of_sample": False}


def verify(writer) -> dict:
    import pytest

    directory = STUDY / "verification"
    if directory.exists():
        raise ValueError("Verification already recorded")
    before, started, stream = daily.protected_snapshot(), time.monotonic(), io.StringIO()
    gate = writer.TestGate()
    with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        rc = pytest.main(["-q", "-p", "no:cacheprovider"], plugins=[gate])
    lint = subprocess.run([str(ROOT / ".venv/bin/ruff"), "check", ".", "--no-cache"], cwd=ROOT,
                          capture_output=True, text=True, timeout=120, check=False)
    with tempfile.TemporaryDirectory(prefix="daily-exit-retry-bytecode-") as cache:
        compiled = subprocess.run([sys.executable, "-m", "compileall", "-q", "src/qtrade", "tests", FILES[0]],
                                  cwd=ROOT, env=os.environ | {"PYTHONPYCACHEPREFIX": cache},
                                  capture_output=True, text=True, timeout=120, check=False)
    checks = {"tests": vars(gate), "pytest_exit_code": int(rc), "ruff_exit_code": lint.returncode,
              "compile_exit_code": compiled.returncode,
              "protection": {"checked": len(before), "changed": daily.protection_changes(before), "method": "metadata_only"},
              "tested_code_sha256": prepare_protocol()["code_sha256"],
              "measurement": {"seconds": round(time.monotonic() - started, 3), "peak_rss_mib": monthly.base.rss_mib()},
              "real_cohort_backtests_started": 0, "llm_calls": 0, "network_calls": 0,
              "not_run": {"format_mypy": "non_gating", "live_ui": "offline_research_only"}}
    directory.mkdir(exist_ok=False)
    for name, content in (("pytest.log", stream.getvalue()), ("ruff.log", lint.stdout + lint.stderr),
                          ("compile.log", compiled.stdout + compiled.stderr)):
        with (directory / name).open("x", encoding="utf-8") as f:
            f.write(content)
    writer.write_new(directory / "checks.json", checks)
    print(json.dumps(checks, ensure_ascii=False), flush=True)
    return checks


def run_cases(protocol: dict, output: Path, writer) -> tuple:
    from qtrade.backtest.monthly_daily_exit import reconcile_daily_exit, run_monthly_daily_exit
    from qtrade.data.research_smc_search_inputs import load_prefix

    comparisons, timings, details = {}, {}, {}
    output.mkdir(exist_ok=False)
    with daily.Budget() as budget, (output / "attempts.jsonl").open("x", encoding="utf-8") as ledger:
        def run_case(name: str, stage: str, cost: int) -> dict:
            if budget.count >= 3 or (name, stage, cost) != CASES[budget.count]:
                raise ValueError("Unapproved continuation slot/order")
            slot = 2 + budget.count
            ledger.write(json.dumps({"new_slot": slot, "monthly_series_slot": 3 + slot, "name": name,
                                     "stage": stage, "cost_multiplier": cost, "event": "started"}) + "\n")
            ledger.flush()
            try:
                budget.begin()
                started = time.monotonic()
                frames, events, endings, days, benchmark = load_prefix(ROOT, protocol, stage)
                result = run_monthly_daily_exit(frames, events, endings, days,
                                               start=protocol["periods"][stage][0], end=protocol["periods"][stage][1],
                                               cost_multiplier=cost, check_budget=budget.check)
                reconciled = reconcile_daily_exit(result, events, frames, endings)
                baseline = json.loads((ROOT / protocol["baseline_paths"][name]).read_bytes())
                comparisons[name] = daily.compare(result, baseline)
                details[name] = monthly.base.diagnostics(result, benchmark)
                budget.check()
                writer.write_new(output / (name + ".json"), result)
                timings[name] = {"seconds": round(time.monotonic() - started, 3), "peak_rss_mib": monthly.base.rss_mib(),
                                 "reconciliation": reconciled}
                ledger.write(json.dumps({"new_slot": slot, "name": name, "event": "completed"}) + "\n")
                ledger.flush()
                print(json.dumps({"completed": name, "actual_slot": slot, "performance": result["performance"]}), flush=True)
                budget.deadline = None
                return result
            except Exception as exc:
                ledger.write(json.dumps({"new_slot": slot, "name": name, "event": "failed",
                                         "error": type(exc).__name__ + ": " + str(exc)}) + "\n")
                ledger.flush()
                raise
        outcome = daily.evaluate_stages(run_case)
    return outcome, comparisons, timings, details, budget.count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    frozen, output = STUDY / "protocol.json", STUDY / "run_01"
    if (args.prepare and frozen.exists()) or (not args.prepare and not args.verify and output.exists()):
        parser.error("No overwrite, budget reset or second engineering retry")
    resource.setrlimit(resource.RLIMIT_CPU, (600, 600))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))
    guard = monthly.module("daily_exit_retry_guard", "research/smc_data_readiness_v1/audit_inputs.py")
    writer = monthly.module("daily_exit_retry_writer", "scripts/run_smc_backtest.py")
    sys.addaudithook(guard.no_network)
    with tempfile.TemporaryDirectory(prefix="qtrade-daily-exit-retry-") as temp:
        os.environ.update(QTRADE_CONFIG_DIR=temp, QTRADE_PATHS__DATA_DIR=temp, QTRADE_PATHS__CACHE_DIR=temp,
                          QTRADE_PATHS__LOG_DIR=temp, QTRADE_PATHS__DB_PATH=temp + "/test.sqlite", QT_QPA_PLATFORM="offscreen")
        import pyarrow as pa
        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        if args.verify:
            sys.exit(0 if monthly.checks_passed(verify(writer)) else 1)
        if not monthly.checks_passed(json.loads((STUDY / "verification/checks.json").read_bytes())):
            raise ValueError("Continuation verification did not pass")
        protocol = prepare_protocol()
        if args.prepare:
            writer.write_new(frozen, protocol)
            print(json.dumps({"prepared": str(frozen), "prices_decoded": 0, "remaining_actual_slots": [2, 3, 4]}))
            return
        if protocol != json.loads(frozen.read_bytes()):
            raise ValueError("Frozen continuation drifted")
        before, started = daily.protected_snapshot(), time.monotonic()
        import pytest
        gate = writer.TestGate()
        rc = pytest.main(["-q", "-p", "no:cacheprovider", *daily.TESTS,
                          "tests/test_monthly_daily_exit_continuation.py"], plugins=[gate])
        if rc or gate.failed or gate.skipped or not gate.passed:
            raise RuntimeError("Pre-run tests failed; no cohort backtests started")
        outcome, comparisons, timings, details, count = run_cases(protocol, output, writer)
        chart = monthly.chart(outcome["results"], output / "EQUITY.html") if outcome["results"] else None
        changed = daily.protection_changes(before)
        hashes = (protocol["parent_evidence_sha256"] | protocol["repaired_code_sha256"] | protocol["code_sha256"]
                  | protocol["baseline_sha256"] | protocol["original_code_sha256"])
        drifted = [p for p, h in hashes.items() if daily.digest(ROOT / p) != h]
        summary = {"status": outcome["status"], "continuation_starts": count, "previous_failed_starts": 1,
                   "new_backtests_used": 1 + count, "new_backtests_max": 4,
                   "prior_monthly_backtests": 3, "monthly_series_total": 4 + count,
                   "tests": vars(gate), "gates": outcome["gates"], "per_case": timings,
                   "baseline_backtests_rerun": 0, "read_2025_prices": False, "llm_calls": 0, "network_calls": 0,
                   "parameter_search": False, "production_changed": False, "strategy_changed": False,
                   "protection": {"checked": len(before), "changed": changed, "frozen_sha256_changed": drifted,
                                  "other_data_check": "stat_only_no_sealed_price_reads"},
                   "measurement": {"seconds": round(time.monotonic() - started, 3), "peak_rss_mib": monthly.base.rss_mib(),
                                   "workers": 1, "numeric_threads": 1}, "chart": chart}
        for name, value in (("summary.json", summary), ("comparison.json", comparisons), ("diagnostics.json", details)):
            writer.write_new(output / name, value)
        with (output / "REPORT.md").open("x", encoding="utf-8") as f:
            f.write("原第1次工程失败保留在 ../../run_01。用户补充授权1次额度，实际上限4次；本目录从第2次接续。\n\n")
            f.write(daily.report(outcome, summary, comparisons, details))
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        if changed or drifted or outcome["status"] == "stopped_execution_error":
            sys.exit(1)


if __name__ == "__main__":
    main()
