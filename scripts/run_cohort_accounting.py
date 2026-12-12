#!/usr/bin/env python3
"""Offline, single-worker accounting backtest; new output directory only."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import tempfile
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("research/short_term_reversal_v2"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; choose a NEW directory")
    protocol_path = args.study / "accounting_backtest_protocol_v1.json"
    protocol_raw = protocol_path.read_bytes()
    protocol = json.loads(protocol_raw)
    if (protocol["schema"] != "cohort_accounting_protocol_v1"
            or protocol["strategy"] != {"name": "five_session_reversal_long_only", "lookback_sessions": 5,
                                       "selected_losers": 5, "rebalance_sessions": 5,
                                       "target_weight_each": 0.18, "initial_cash_each_period": 100000, "variants": 1}
            or protocol["periods"] != {"development": ["2020-01-01", "2022-12-31"],
                                      "exploratory_validation": ["2023-01-01", "2024-12-31"]}):
        parser.error("unsupported protocol; no silent parameter overrides")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))
    started = time.monotonic()
    # Existing execution package imports its logger: isolate BEFORE importing it.
    with tempfile.TemporaryDirectory(prefix="qtrade-cohort-accounting-") as temporary:
        tmp = Path(temporary)
        os.environ.update(QTRADE_CONFIG_DIR=str(tmp / "config"),
                          QTRADE_PATHS__DATA_DIR=str(tmp / "data"),
                          QTRADE_PATHS__CACHE_DIR=str(tmp / "cache"),
                          QTRADE_PATHS__LOG_DIR=str(tmp / "logs"),
                          QTRADE_PATHS__DB_PATH=str(tmp / "data/qtrade.sqlite"))
        (tmp / "config").mkdir()
        import pyarrow as pa

        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        from qtrade.backtest.cohort_accounting import run_cohort
        from qtrade.data.research_dataset import load_reviewed_cohort

        frames, events, delistings, audit = load_reviewed_cohort(args.study)
        results = {name: run_cohort(frames, events, delistings, start=period[0], end=period[1])
                   for name, period in protocol["periods"].items()}
        divisor = 1024**2 if sys.platform == "darwin" else 1024
        code_files = [Path(__file__), *[Path("src/qtrade") / name for name in (
            "data/research_dataset.py", "data/research_resolution.py", "data/research_actions.py",
            "data/research_dividends.py", "data/research_event_review.py", "execution/historical_account.py",
            "risk/research_rules.py", "strategies/research_reversal.py", "backtest/cohort_accounting.py",
            "backtest/metrics.py")]]
        summary = {"schema": "cohort_accounting_run_v1", "input_sha256": audit["input_sha256"],
                   "protocol_sha256": hashlib.sha256(protocol_raw).hexdigest(),
                   "code_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in code_files},
                   "resolved_duplicate_groups": len(audit["duplicates"]),
                   "resolved_reference_exceptions": len(audit["reference_resolutions"]),
                   "remaining_event_blockers": len(audit["blockers"]),
                   "periods": {name: {key: r[key] for key in ("status", "performance", "counts", "fees", "first_unknown_valuation_date")}
                               for name, r in results.items()},
                   "measurement": {"seconds": round(time.monotonic() - started, 3), "workers": 1,
                                   "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor},
                   "network_calls": 0, "llm_calls": 0, "live_orders": False}
        args.output.mkdir(parents=True, exist_ok=False)
        for name, value in {"summary": summary, "event_audit": audit, "resolved_events": events,
                            "protocol": protocol, **results}.items():
            with (args.output / f"{name}.json").open("x", encoding="utf-8") as stream:
                json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
                stream.write("\n")
        print(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
