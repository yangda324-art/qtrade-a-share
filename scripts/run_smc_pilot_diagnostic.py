#!/usr/bin/env python3
"""Offline 20-stock accounting diagnostic, not a full-sample strategy validation."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import resource
import sys
import tempfile
import time
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "research/smc_expansion_v1"
TESTS = ["tests/test_smc_pilot_diagnostic.py", "tests/test_smc_accounting.py",
         "tests/test_smc_expansion_review.py", "tests/test_research_actions.py"]
PERIODS = {"development": ["2020-01-02", "2022-12-30"],
           "exploratory_validation": ["2023-01-03", "2024-12-31"]}
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

from qtrade.data.research_cohort import sha256  # noqa: E402
from qtrade.data.research_partial_sample import coverage_impact, load_diagnostic_pilot  # noqa: E402
from qtrade.data.research_smc_inputs import SOURCES  # noqa: E402


def module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def write_new(path: Path, value: dict) -> None:
    def encode(item):
        if isinstance(item, Decimal):
            return str(item)
        raise TypeError(type(item).__name__)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2, default=encode)
        stream.write("\n")


def prepare_protocol() -> dict:
    """Freeze the already selected pilot and existing rules before computing signals."""
    baseline_path = ROOT / "research/smc_execution_v1/protocol.json"
    baseline = json.loads(baseline_path.read_bytes())
    for path, fingerprint in baseline["code_sha256"].items():
        if sha256((ROOT / path).read_bytes()) != fingerprint:
            raise ValueError("frozen SMC source changed")
    for key, fingerprint in baseline["input_sha256"].items():
        if sha256((ROOT / SOURCES[key]).read_bytes()) != fingerprint:
            raise ValueError("frozen baseline input changed")
    collector = module("raw", "scripts/collect_smc_expansion.py")
    lock = json.loads((BASE / "cohort.json").read_bytes())
    received, batches = [], {}
    for number in range(1, 6):
        folder = BASE / f"batch_{number:02d}"
        if not folder.exists():
            continue
        collector.audit_batch(BASE / "cohort.json", folder)
        manifest = json.loads((folder / "manifest.json").read_bytes())
        received.extend(r["code"] for r in manifest["records"] if any("file" in a for a in r["attempts"]))
        batches[str(number)] = sha256((folder / "manifest.json").read_bytes())
    paths = ["cohort.json", "normalization_01/manifest.json", "actions_01/manifest.json",
             "dividends_01/manifest.json", "reviewed_notices_01.json"]
    manifest = json.loads((BASE / "normalization_01/manifest.json").read_bytes())
    if [r["code"] for r in manifest["records"]] != lock["collection_order"][:20]:
        raise ValueError("pilot changed from before-price selection")
    own_sources = ["scripts/run_smc_pilot_diagnostic.py", "src/qtrade/data/research_partial_sample.py",
                   "scripts/review_smc_expansion.py", "scripts/review_research_events.py",
                   "src/qtrade/data/research_expansion_review.py", *TESTS]
    return {"schema": "smc_pilot_diagnostic_protocol_v1", "purpose": "engineering_diagnostic_only",
            "selected": lock["collection_order"][:20], "periods": PERIODS,
            "baseline_protocol_sha256": sha256(baseline_path.read_bytes()),
            "signal_rules": baseline["signal_rules"], "holding_rules": baseline["holding_rules"],
            "input_sha256": {p: sha256((BASE / p).read_bytes()) for p in paths},
            "batch_manifest_sha256": batches,
            "code_sha256": {p: sha256((ROOT / p).read_bytes()) for p in own_sources},
            "coverage": coverage_impact(lock, received),
            "selection": "entire_preselected_batch_01_not_all_successfully_downloaded_names",
            "budget": {"workers": 1, "numeric_threads": 1, "max_symbols": 20, "max_rows": 30000,
                       "cpu_seconds": 120, "file_mib": 16},
            "complete_cohort_inference_allowed": False, "network_calls": 0, "llm_calls": 0,
            "parameter_search": False, "read_2025_prices": False,
            "event_timing_assumption": "vendor_timing_with_disclosed_partial_primary_spotcheck",
            "certified_point_in_time": False}


def probe_events(events: list[dict]) -> list[dict]:
    """Synthetic 100-share ledger probes, never strategy fills or market orders."""
    from qtrade.execution.historical_account import CENT, CorporateAction, HistoricalAccount

    probes = []
    for event in events:
        action = CorporateAction.from_event(event)
        account = HistoricalAccount(Decimal(100000), [action])
        account.begin_day(action.record_date)
        account.trade(action.code, "buy", 100, Decimal(10))
        opening = account.cash
        assert account.available(action.code) == 0
        account.close_day()
        cash = (100 * action.cash).quantize(CENT, rounding=ROUND_HALF_UP)
        shares = int(100 * (action.bonus + action.capitalization))
        for day in sorted({d for d in (action.ex_date, action.cash_pay_date, action.bonus_listing_date) if d}):
            account.begin_day(day)
            assert account.quantity(action.code) == 100 + shares
            assert account.available(action.code) == 100 + (shares if action.bonus_listing_date and day >= action.bonus_listing_date else 0)
            account.close_day()
            paid = action.cash_pay_date is not None and day >= action.cash_pay_date
            assert account.cash == opening + (cash if paid else 0)
            assert account.receivables == (0 if paid else cash)
            previous = len(account.journal)
            account.close_day()
            assert len(account.journal) == previous
        probes.append({"event_id": action.event_id, "kind": "synthetic_ledger_probe_not_strategy_trade",
                       "passed": True, "shares_added": shares, "cash": str(cash),
                       "bonus_listing_date": action.bonus_listing_date})
    return probes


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
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024**2, 16 * 1024**2))
    protection = module("protection", "research/smc_data_readiness_v1/audit_inputs.py")
    sys.addaudithook(protection.no_network)
    before, started = protection.protected_files(), time.monotonic()
    protocol = prepare_protocol()
    if args.prepare:
        write_new(args.protocol, protocol)
        print(json.dumps({"prepared": str(args.protocol), "pilot": 20, "coverage": protocol["coverage"]}))
        return
    if json.loads(args.protocol.read_bytes()) != protocol:
        raise ValueError("diagnostic inputs/code/rules changed; do not silently reselect")
    with tempfile.TemporaryDirectory(prefix="qtrade-pilot-diagnostic-") as temp:
        os.environ.update(QTRADE_CONFIG_DIR=temp, QTRADE_PATHS__DATA_DIR=temp, QTRADE_PATHS__CACHE_DIR=temp,
                          QTRADE_PATHS__LOG_DIR=temp, QTRADE_PATHS__DB_PATH=temp + "/test.sqlite", QT_QPA_PLATFORM="offscreen")
        import pyarrow as pa
        import pytest

        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        acceptance = module("baseline_runner", "scripts/run_smc_backtest.py").TestGate()
        rc = pytest.main(["-q", "-p", "no:cacheprovider", *TESTS], plugins=[acceptance])
        if rc or acceptance.failed or acceptance.skipped or not acceptance.passed:
            raise RuntimeError("diagnostic acceptance failed")
        reviewed = Path(temp) / "fresh_review"
        gate = module("review", "scripts/review_smc_expansion.py").review(BASE, reviewed)
        if not gate["data_consistency_gate_passed"] or gate["blockers"]:
            raise ValueError("pilot data consistency not passed")
        candidates = json.loads((reviewed / "candidate_events.json").read_bytes())["events"]
        frames, events = load_diagnostic_pilot(BASE / "normalization_01", protocol["selected"], candidates)
        probes = probe_events(events)
        from qtrade.backtest.smc_accounting import run_smc_accounting
        from qtrade.data.research_smc_probe import sessions as calendar_sessions
        from qtrade.strategies.research_smc import scan_symbol

        dates = calendar_sessions(json.loads((ROOT / SOURCES["calendar"]).read_bytes()))
        benchmark = json.loads((ROOT / SOURCES["benchmarks"]).read_bytes())["series"]["sh000300"]
        scans = [scan_symbol(code, frame.to_dict("records"), dates, benchmark,
                            ex_dates={e["ex_date"] for e in events if e["code"] == code}, end="2024-12-31")
                 for code, frame in sorted(frames.items())]
        intents = [i for s in scans for i in s["signals"]]
        results = {label: run_smc_accounting(frames, events, {}, intents, dates, start=start, end=end)
                   for label, (start, end) in PERIODS.items()}
        changed = [p for p, h in before.items() if not (ROOT / p).exists() or protection.digest(ROOT / p) != h]
        if changed:
            raise RuntimeError(f"protected files changed: {changed}")
        summary = {"schema": "smc_pilot_diagnostic_result_v1", "purpose": "engineering_diagnostic_only",
                   "complete_cohort_inference_allowed": False, "pilot_symbols": len(frames),
                   "rows": sum(len(f) for f in frames.values()), "signals": len(intents),
                   "events": len(events), "synthetic_probes": len(probes),
                   "coverage": protocol["coverage"], "network_calls": 0, "llm_calls": 0,
                   "parameter_search": False, "read_2025_prices": False,
                   "protocol_sha256": sha256(args.protocol.read_bytes()), "tests": vars(acceptance),
                   "results": {k: {f: v[f] for f in ("counts", "performance", "final_account", "fees",
                       "modeled_slippage", "first_unknown_valuation_date")} for k, v in results.items()},
                   "protection": {"checked": len(before), "changed": changed},
                   "measurement": {"seconds": round(time.monotonic() - started, 3), "workers": 1,
                       "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                         (1024**2 if sys.platform == "darwin" else 1024)},
                   "limitations": ["partial_fixed_pilot_not_full_100_or_200_stock_result",
                       "vendor_event_timing_not_all_primary_verified", "retrospective_universe_not_certified_PIT",
                       "2023_2024_not_independent_out_of_sample", "daily_OHLC_assumed_fills_not_real_execution",
                       "fundamentals_industry_news_sentiment_not_enabled"]}
        args.output.mkdir(parents=False, exist_ok=False)
        for name, value in {"summary": summary, "protocol": protocol, "signals": {"securities": scans},
                            "event_probes": {"synthetic_not_strategy": True, "probes": probes},
                            "data_review": gate, "events": {"events": events}, **results}.items():
            write_new(args.output / (name + ".json"), value)
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
