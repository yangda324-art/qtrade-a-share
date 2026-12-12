#!/usr/bin/env python3
"""One locked V2 profit-guard candidate versus the archived full-account baseline."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import resource
import sys
import tempfile
import time
from decimal import Decimal
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "research/smc_confirmation_v2"
TESTS = ["tests/test_smc_profit_protection.py", "tests/test_smc_accounting.py", "tests/test_smc_trade_review.py",
         "tests/test_research_smc_v2.py", "tests/test_cohort_accounting.py"]
SOURCES = ["src/qtrade/strategies/smc_profit_protection.py", "src/qtrade/backtest/smc_protected_accounting.py",
           "src/qtrade/backtest/smc_trade_review.py", "src/qtrade/backtest/cohort_attribution.py",
           "scripts/run_smc_profit_protection.py", "research/smc_profit_protection_v1/PROTOCOL.md", *TESTS]
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"


def module(name: str, path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def canonical(value: object) -> object:
    def encode(item: object) -> str:
        if isinstance(item, Decimal):
            return str(item)
        raise TypeError(type(item).__name__)
    return json.loads(json.dumps(value, allow_nan=False, default=encode))


def prepare_protocol() -> dict:
    """Freeze one candidate without loading prices or selecting on new results."""
    from qtrade.data.research_smc_inputs import file_hash
    from qtrade.strategies.smc_profit_protection import PROTECTION_RULE

    prior = module("comparison", "scripts/run_smc_confirmation_comparison.py").prepare_protocol()
    if prior != json.loads((BASE / "protocol.json").read_bytes()):
        raise ValueError("Frozen V1/V2 baseline changed")
    review = module("trade_review", "scripts/review_smc_trades.py").prepare_protocol()
    if review != json.loads((BASE / "trade_review_protocol_01.json").read_bytes()):
        raise ValueError("Trade review fingerprint changed")
    archives = ["run_01/protocol.json", "run_01/event_audit.json", "run_01/v2/signals.json",
                "run_01/v2/development.json", "run_01/v2/exploratory_validation.json",
                "trade_review_01/development.json", "trade_review_01/exploratory_validation.json"]
    return {"schema": "smc_profit_protection_protocol_v1", "periods": prior["periods"],
            "selection": prior["selected"], "input_sha256": prior["input_sha256"],
            "baseline_sha256": {p: file_hash(BASE / p) for p in archives},
            "source_sha256": {p: file_hash(ROOT / p) for p in SOURCES},
            "base_holding_rules": prior["holding_rules"], "only_added_rule": PROTECTION_RULE,
            "variants": ["original_v2", "close_1r_entry_stop"], "parameter_search": False,
            "budget": {"max_backtests": 4, "max_symbols": 100, "max_rows": 150000,
                       "workers": 1, "numeric_threads": 1, "cpu_seconds": 180, "file_mib": 32},
            "network_calls": 0, "llm_calls": 0, "read_2025_prices": False, "live_orders": 0}


def compare_period(original: dict, protected: dict, reviews: dict) -> dict:
    fields = ("total_return", "annual_return", "max_drawdown", "sharpe", "sortino", "annual_volatility",
              "turnover", "average_exposure", "win_rate", "n_fills", "n_trades", "final_equity")
    metrics = {}
    for key in fields:
        a = original["performance"][key] if original["performance"] else None
        b = protected["performance"][key] if protected["performance"] else None
        metrics[key] = {"original": a, "protected": b, "difference": b - a if a is not None and b is not None else None}
    first = next((a["date"] for a, b in zip(original["daily_accounts"], protected["daily_accounts"], strict=True) if a != b), None)
    matched = []
    if all(reviews.values()):
        maps = {v: {(c["code"], c["opened"]): c for c in r["cycles"]} for v, r in reviews.items()}
        if any(len(maps[v]) != len(reviews[v]["cycles"]) for v in maps):
            raise ValueError("Ambiguous entry key")
        for key in sorted(set(maps["original"]) | set(maps["protected"])):
            a, b = maps["original"].get(key), maps["protected"].get(key)
            def brief(c: dict | None) -> dict | None:
                return {k: c[k] for k in ("entry_quantity", "closed", "held_sessions", "net_pnl", "fees", "slippage",
                                         "remaining", "ending_value", "terminal_reason", "fixed_path_before_fees_slippage")} if c else None
            matched.append({"code": key[0], "opened": key[1], "original": brief(a), "protected": brief(b),
                            "net_pnl_delta": round(b["net_pnl"] - a["net_pnl"], 8) if a and b else None,
                            "entry_quantity_changed": a["entry_quantity"] != b["entry_quantity"] if a and b else None})
    activations = []
    for event in protected["profit_protection_events"]:
        exits = [a for a in protected["attempts"] if a["side"] == "sell" and a["exit"] == "stop"
                 and a["code"] == event["code"] and event["effective_from"] is not None
                 and a["date"] >= event["effective_from"]]
        # Bound attribution to this cycle, never link a later re-entry's stop.
        next_entries = [j["date"] for j in protected["journal"] if j["kind"] == "fill" and j["side"] == "buy"
                        and j["code"] == event["code"] and j["date"] > event["entered"]]
        if next_entries:
            exits = [a for a in exits if a["date"] < min(next_entries)]
        activations.append({**event, "subsequent_stop_attempts": exits})
    return {"metrics": metrics, "first_account_difference": first,
            "entry_intents": {"original": original["counts"]["entry_intents"], "protected": protected["counts"]["entry_intents"]},
            "account_reconciled": {v: r["daily_accounts_reconciled"] if r else None for v, r in reviews.items()},
            "costs": {"original": {"fees": original["fees"], "slippage": original["modeled_slippage"]},
                      "protected": {"fees": protected["fees"], "slippage": protected["modeled_slippage"]}},
            "ending_accounts": {"original": original["final_account"], "protected": protected["final_account"]},
            "pending_holdings": {"original": original["pending_holdings"], "protected": protected["pending_holdings"]},
            "round_trips": {"original": original["counts"]["round_trips"], "protected": protected["counts"]["round_trips"]},
            "rejections": {"original": original["counts"]["rejections"], "protected": protected["counts"]["rejections"]},
            "matched_entry_cycles": matched, "activations": activations,
            "worsened_original_winners": [c for c in matched if c["original"] and c["protected"]
                                          and c["original"]["net_pnl"] > 0 and c["net_pnl_delta"] < 0],
            "interpretation": "full_account_reruns_not_fixed_quantity_cost_addbacks_not_independent_OOS"}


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
    resource.setrlimit(resource.RLIMIT_CPU, (180, 180))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))
    before, started = audit.protected_files(), time.monotonic()
    protocol = prepare_protocol()
    if args.prepare:
        writer.write_new(args.protocol, protocol)
        print(json.dumps({"prepared": str(args.protocol), "prices_decoded": 0, "candidates": 1}))
        return
    if json.loads(args.protocol.read_bytes()) != protocol:
        raise ValueError("Locked candidate/inputs changed; no silent tuning")
    with tempfile.TemporaryDirectory(prefix="qtrade-smc-profit-guard-") as temp:
        os.environ.update(QTRADE_CONFIG_DIR=temp, QTRADE_PATHS__DATA_DIR=temp, QTRADE_PATHS__CACHE_DIR=temp,
                          QTRADE_PATHS__LOG_DIR=temp, QTRADE_PATHS__DB_PATH=temp + "/test.sqlite", QT_QPA_PLATFORM="offscreen")
        import pyarrow as pa
        import pytest

        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        gate = writer.TestGate()
        rc = pytest.main(["-q", "-p", "no:cacheprovider", *TESTS], plugins=[gate])
        if rc or gate.failed or gate.skipped or not gate.passed:
            raise RuntimeError("Profit protection acceptance failed")
        from qtrade.backtest.cohort_attribution import index_bars
        from qtrade.backtest.smc_accounting import run_smc_accounting as baseline
        from qtrade.backtest.smc_protected_accounting import run_smc_accounting as candidate
        from qtrade.backtest.smc_trade_review import attribute_run
        from qtrade.data.research_dataset import load_reviewed_cohort
        from qtrade.data.research_smc_inputs import SOURCES as INPUTS
        from qtrade.data.research_smc_inputs import STUDY
        from qtrade.data.research_smc_probe import sessions as calendar_sessions

        frames, events, delistings, event_audit = load_reviewed_cohort(ROOT / STUDY)
        if event_audit != json.loads((BASE / "run_01/event_audit.json").read_bytes()):
            raise ValueError("Original data audit not reproduced")
        calendar = calendar_sessions(json.loads((ROOT / INPUTS["calendar"]).read_bytes()))
        benchmark = {r["date"]: r for r in json.loads((ROOT / INPUTS["benchmarks"]).read_bytes())["series"]["sh000300"]}
        scans = json.loads((BASE / "run_01/v2/signals.json").read_bytes())["securities"]
        intents = [i for s in scans for i in s["signals"]]
        by_day = index_bars(frames)
        results, comparisons, attribution, uncertified = {}, {}, {}, []
        for period, (start, end) in protocol["periods"].items():
            results[period], attribution[period] = {}, {}
            for label, engine in (("original", baseline), ("protected", candidate)):
                raw = canonical(engine(frames, events, delistings, intents, calendar, start=start, end=end))
                if label == "original" and raw != json.loads((BASE / "run_01/v2" / (period + ".json")).read_bytes()):
                    raise ValueError("Full V2 baseline not reproduced exactly")
                results[period][label] = raw
                try:
                    review = attribute_run(raw, scans, by_day, benchmark)
                except ValueError as exc:
                    review = None
                    uncertified.append({"period": period, "variant": label, "reason": str(exc)})
                if label == "original" and review != json.loads((BASE / "trade_review_01" / (period + ".json")).read_bytes())["v2"]:
                    raise ValueError("Original whole-account review drifted")
                attribution[period][label] = review
            comparisons[period] = compare_period(results[period]["original"], results[period]["protected"], attribution[period])
        changed = [p for p, h in before.items() if not (ROOT / p).exists() or audit.digest(ROOT / p) != h]
        if changed:
            raise RuntimeError(f"Protected files changed: {changed}")
        summary = {"schema": "smc_profit_protection_result_v1", "signals": len(intents), "symbols": len(frames),
                   "tests": vars(gate), "baseline_exactly_reproduced": True, "uncertified": uncertified,
                   "backtests": 4, "candidates": 1, "periods": comparisons, "network_calls": 0, "llm_calls": 0,
                   "parameter_search": False, "read_2025_prices": False, "live_orders": 0,
                   "protection": {"checked": len(before), "changed": changed},
                   "measurement": {"seconds": round(time.monotonic() - started, 3), "workers": 1,
                       "numeric_threads": 1, "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                       (1024**2 if sys.platform == "darwin" else 1024)},
                   "limitations": ["exploratory_reused_periods_not_independent_OOS", "one_post_hoc_motivated_candidate",
                       "not_guaranteed_breakeven", "frozen_data_evidence_and_execution_assumptions_unchanged"]}
        args.output.mkdir(parents=False, exist_ok=False)
        writer.write_new(args.output / "protocol.json", protocol)
        writer.write_new(args.output / "summary.json", summary)
        for period in results:
            folder = args.output / period
            folder.mkdir()
            for label, raw in results[period].items():
                writer.write_new(folder / (label + ".json"), raw)
            writer.write_new(folder / "attribution.json", attribution[period])
        print(json.dumps({k: v for k, v in summary.items() if k != "periods"}, indent=2))
        for period, comparison in comparisons.items():
            print(json.dumps({"period": period, "metrics": comparison["metrics"], "costs": comparison["costs"],
                              "activations": len(comparison["activations"]), "worsened_winners": comparison["worsened_original_winners"]}, indent=2))
        if uncertified:
            raise SystemExit("New results preserved but reconciliation uncertified; no performance endorsement")


if __name__ == "__main__":
    main()
