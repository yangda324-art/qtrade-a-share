#!/usr/bin/env python3
"""Offline fixed V1/V2 confirmation comparison on the original 100 stocks."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import resource
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "research/smc_execution_v1"
NEW_SOURCES = ["src/qtrade/strategies/research_smc_v2.py",
               "scripts/run_smc_confirmation_comparison.py", "tests/test_research_smc_v2.py",
               "research/smc_confirmation_v2/PROTOCOL.md"]
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"


def module(name: str, path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def prepare_protocol() -> dict:
    """Fingerprint inputs and the sole candidate before generating any signals."""
    from qtrade.data.research_smc_inputs import SOURCES as INPUTS
    from qtrade.data.research_smc_inputs import file_hash
    from qtrade.strategies.research_smc import RULES
    from qtrade.strategies.research_smc_v2 import CONFIRMATION_RULE
    from qtrade.strategies.smc_holding import HOLDING_RULES

    original = json.loads((BASELINE / "protocol.json").read_bytes())
    for path, fingerprint in original["code_sha256"].items():
        if file_hash(ROOT / path) != fingerprint:
            raise ValueError(f"V1 source changed: {path}")
    for name, fingerprint in original["input_sha256"].items():
        if file_hash(ROOT / INPUTS[name]) != fingerprint:
            raise ValueError(f"V1 input changed: {name}")
    manifest = json.loads((ROOT / INPUTS["bars"]).read_bytes())
    selected = [{"code": r["code"], "sha256": r["file_sha256"]} for r in manifest["records"]]
    if len(selected) != 100 or selected != original["selected"]:
        raise ValueError("Original 100-stock cohort changed")
    if original["signal_rules"] != RULES or original["holding_rules"] != HOLDING_RULES:
        raise ValueError("Original rules changed")
    reference_files = ["signals.json", "event_audit.json", "development.json", "exploratory_validation.json"]
    return {"schema": "smc_confirmation_comparison_protocol_v1",
            "purpose": "single_variable_exploratory_research_not_live_strategy",
            "v1_protocol_sha256": file_hash(BASELINE / "protocol.json"),
            "selected": selected, "periods": original["periods"],
            "signal_rules": RULES, "holding_rules": HOLDING_RULES,
            "only_behavior_change": {"v1": "subsequent_close_above_fixed_five_bar_high_at_sweep",
                                     "v2": CONFIRMATION_RULE},
            "input_sha256": original["input_sha256"],
            "v1_code_sha256": original["code_sha256"],
            "v1_result_sha256": {p: file_hash(BASELINE / "run_01" / p) for p in reference_files},
            "code_sha256": {p: file_hash(ROOT / p) for p in NEW_SOURCES},
            "budget": original["budget"], "versions": ["v1", "v2"],
            "network_calls": 0, "llm_calls": 0, "parameter_search": False,
            "fundamentals_industry_sentiment_enabled": False, "read_2025_prices": False}


def comparison_row(result: dict) -> dict:
    """Keep fills, round trips and costs distinct; unknown NAV is never zero return."""
    performance = result["performance"]
    buys = [j for j in result["journal"] if j["kind"] == "fill" and j["side"] == "buy"]
    return {"signals": result["counts"]["entry_intents"], "entry_fills": len(buys),
            "all_fills": result["counts"]["fills"], "round_trips": result["counts"]["round_trips"],
            "rejections": result["counts"]["rejections"],
            "performance": performance, "fees_cny": result["fees"],
            "modeled_slippage_cny": result["modeled_slippage"],
            "final_account": result["final_account"],
            "first_unknown_valuation_date": result["first_unknown_valuation_date"],
            "interpretation": ("unknown_valuation_no_return_claim" if performance is None else
                               "no_trades_cash_only_not_efficacy_evidence" if not buys else
                               "exploratory_not_evidence_of_profitability")}


def compare_results(results: dict) -> dict:
    rows = {}
    for period in ("development", "exploratory_validation"):
        first, second = (comparison_row(results[v][period]) for v in ("v1", "v2"))
        delta = {k: second[k] - first[k] for k in ("signals", "entry_fills", "all_fills", "round_trips",
                                                  "fees_cny", "modeled_slippage_cny")}
        for metric in ("total_return", "max_drawdown"):
            delta[metric + "_percentage_points"] = (
                (second["performance"][metric] - first["performance"][metric]) * 100
                if first["performance"] is not None and second["performance"] is not None else None)
        rows[period] = {"v1": first, "v2": second, "delta_v2_minus_v1": delta}
    return {"periods": rows, "costs_already_in_net_return": True,
            "periods_have_separate_opening_cash": True, "independent_out_of_sample": False,
            "parameter_search": False, "read_2025_prices": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.prepare and (args.protocol.exists() or args.output is not None):
        parser.error("Prepare requires a NEW protocol and no output")
    if not args.prepare and (args.output is None or args.output.exists()):
        parser.error("Run requires a NEW output directory")
    resource.setrlimit(resource.RLIMIT_CPU, (180, 180))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))
    audit = module("protection", "research/smc_data_readiness_v1/audit_inputs.py")
    sys.addaudithook(audit.no_network)
    before, started = audit.protected_files(), time.monotonic()
    baseline = module("baseline_runner", "scripts/run_smc_backtest.py")
    protocol = prepare_protocol()
    if args.prepare:
        baseline.write_new(args.protocol, protocol)
        print(json.dumps({"prepared": str(args.protocol), "symbols": 100, "stock_prices_decoded": 0}))
        return
    if json.loads(args.protocol.read_bytes()) != protocol:
        raise ValueError("Comparison protocol/code/inputs changed; do not silently retune")
    with tempfile.TemporaryDirectory(prefix="qtrade-smc-v2-") as temp:
        os.environ.update(QTRADE_CONFIG_DIR=temp, QTRADE_PATHS__DATA_DIR=temp, QTRADE_PATHS__CACHE_DIR=temp,
                          QTRADE_PATHS__LOG_DIR=temp, QTRADE_PATHS__DB_PATH=temp + "/test.sqlite", QT_QPA_PLATFORM="offscreen")
        import pyarrow as pa
        import pytest

        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        gate = baseline.TestGate()
        rc = pytest.main(["-q", "-p", "no:cacheprovider", *baseline.TESTS, "tests/test_research_smc_v2.py"], plugins=[gate])
        if rc or gate.failed or gate.skipped or not gate.passed:
            raise RuntimeError(f"Acceptance failed: {vars(gate)}")
        from qtrade.backtest.smc_accounting import run_smc_accounting
        from qtrade.data.research_dataset import load_reviewed_cohort
        from qtrade.data.research_smc_inputs import SOURCES as INPUTS
        from qtrade.data.research_smc_inputs import STUDY, file_hash
        from qtrade.data.research_smc_probe import sessions as calendar_sessions
        from qtrade.strategies.research_smc import scan_symbol as scan_v1
        from qtrade.strategies.research_smc_v2 import scan_symbol as scan_v2

        frames, events, delistings, event_audit = load_reviewed_cohort(ROOT / STUDY)
        if any(event_audit["input_sha256"][k] != protocol["input_sha256"][k] for k in event_audit["input_sha256"]):
            raise ValueError("Re-audited inputs changed")
        if event_audit != json.loads((BASELINE / "run_01/event_audit.json").read_bytes()):
            raise ValueError("V1 event audit not reproduced")
        sessions = calendar_sessions(json.loads((ROOT / INPUTS["calendar"]).read_bytes()))
        benchmark = json.loads((ROOT / INPUTS["benchmarks"]).read_bytes())
        if benchmark["review_sha256"] != protocol["input_sha256"]["benchmark_review"]:
            raise ValueError("Benchmark evidence changed")
        scans, results, funnels = {}, {}, {}
        for version, scanner in (("v1", scan_v1), ("v2", scan_v2)):
            scans[version] = [scanner(code, frame.to_dict("records"), sessions, benchmark["series"]["sh000300"],
                             ex_dates={e["ex_date"] for e in events if e["code"] == code}, end="2024-12-31")
                             for code, frame in sorted(frames.items())]
            intents = [i for s in scans[version] for i in s["signals"]]
            results[version] = {label: run_smc_accounting(frames, events, delistings, intents, sessions, start=start, end=end)
                               for label, (start, end) in protocol["periods"].items()}
            counts = Counter()
            for s in scans[version]:
                counts.update(s["event_counts"])
            funnels[version] = dict(counts)
            if version == "v1":
                expected = json.loads((BASELINE / "run_01/signals.json").read_bytes())
                if expected != {"securities": scans[version]}:
                    raise ValueError("V1 signals not reproduced; comparison stopped")
                for period, result in results[version].items():
                    if result != json.loads((BASELINE / "run_01" / (period + ".json")).read_bytes()):
                        raise ValueError("V1 accounting not reproduced; comparison stopped")
        changed = [p for p, h in before.items() if not (ROOT / p).exists() or audit.digest(ROOT / p) != h]
        if changed:
            raise RuntimeError(f"Protected files changed: {changed}")
        comparison = compare_results(results)
        summary = {"schema": "smc_confirmation_comparison_result_v1", "symbols": len(frames),
                   "rows": event_audit["rows"], "events": len(events), "tests": vars(gate),
                   "protocol_sha256": file_hash(args.protocol), "v1_reproduced_exactly": True,
                   "signal_event_counts": funnels, "network_calls": 0, "llm_calls": 0,
                   "parameter_search": False, "read_2025_prices": False,
                   "protection": {"checked": len(before), "changed": changed},
                   "measurement": {"seconds": round(time.monotonic() - started, 3), "workers": 1, "numeric_threads": 1,
                       "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                         (1024**2 if sys.platform == "darwin" else 1024)},
                   "limitations": ["exploratory_only_not_independent_out_of_sample", "no_profitability_claim",
                       "historical_universe_not_certified_PIT", "not_all_actions_primary_verified",
                       "delisting_recoveries_not_verified", "daily_bar_fills_and_dividend_tax_are_model_assumptions"]}
        args.output.mkdir(parents=False, exist_ok=False)
        for name, value in {"protocol": protocol, "summary": summary, "comparison": comparison, "event_audit": event_audit}.items():
            baseline.write_new(args.output / (name + ".json"), value)
        for version in ("v1", "v2"):
            folder = args.output / version
            folder.mkdir()
            for name, value in {"signals": {"securities": scans[version]}, **results[version]}.items():
                baseline.write_new(folder / (name + ".json"), value)
        print(json.dumps({"summary": summary, "comparison": comparison}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
