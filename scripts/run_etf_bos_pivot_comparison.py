#!/usr/bin/env python3
"""Compare the archived two-bar pivots with one fixed one-bar pivot replay."""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from run_etf_bos_fixed_cost import ARMS, NEW_STOP, NEW_TARGET
from run_etf_bos_volume import INPUT, ROOT, _encode, _no_network, _write_new

BASELINE = ROOT / "data/research/etf_bos_volume_5m_fixed005_05sl1tp_v2"
SIGNAL_SOURCE = "src/qtrade/strategies/research_etf_bos.py"
AFTER_PIVOT_SIDE = 1


def _trade_stats(ledger: dict) -> dict:
    trades = ledger["trades"]
    summary = ledger["summary"]
    net = sum((Decimal(trade["net_pnl"]) for trade in trades), Decimal(0))
    if len(trades) != summary["metrics"]["n_trades"] or net != Decimal(summary["net_pnl"]):
        raise ValueError("Trade count or net PnL does not reconcile")

    def exchange_date(value: str | datetime) -> str:
        return (
            (datetime.fromisoformat(value) if isinstance(value, str) else value).date().isoformat()
        )

    dates = set()
    for trade in trades:
        entry_day = exchange_date(trade["entry_at"])
        if entry_day != exchange_date(trade["exit_bar_end"]):
            raise ValueError("Expected a closed intraday trade")
        dates.add(entry_day)
    return {
        "trades": len(trades),
        "distinct_trading_days": len(dates),
        "trading_dates_shanghai": sorted(dates),
        "net_pnl_cny": net,
        "net_mean_per_trade_cny": net / len(trades) if trades else None,
        "signals": summary["selected_signals"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--v2-signal-source", type=Path, required=True)
    args = parser.parse_args()
    for name in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024**2, 16 * 1024**2))
    sys.addaudithook(_no_network)

    from qtrade.backtest.etf_bos import ReplayTerms, replay, verify_daily_bands
    from qtrade.data.research_etf_minutes import load_etf_archive
    from qtrade.execution.research_etf_fills import SLIPPAGE
    from qtrade.strategies.research_etf_bos import PIVOT_SIDE, scan_upward_bos

    started = time.monotonic()
    old_bytes = (BASELINE / "protocol.json").read_bytes()
    previous = json.loads(old_bytes)
    old_summary = json.loads((BASELINE / "summary.json").read_bytes())
    old_sha = sha256(old_bytes).hexdigest()
    if (
        previous["schema"] != "etf_bos_fixed_cost_comparison_v2"
        or old_summary["protocol_sha256"] != old_sha
        or PIVOT_SIDE != 2
        or Decimal(previous["new_exit_replay"]["stop_fraction"]) != NEW_STOP
        or Decimal(previous["new_exit_replay"]["target_fraction"]) != NEW_TARGET
        or Decimal(previous["slippage_per_side_on_reference_notional"]) != SLIPPAGE
        or previous["arms"] != [arm for arm, _ in ARMS]
    ):
        raise ValueError("Baseline exit, cost or arm specification changed")
    for path, expected in previous["code_hashes_sha256"].items():
        source = args.v2_signal_source if path == SIGNAL_SOURCE else ROOT / path
        if sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen v2 source mismatch: {path}")

    archive = load_etf_archive(INPUT)
    coverage = [
        archive.sessions[0].isoformat(),
        archive.sessions[-1].isoformat(),
        len(archive.sessions),
    ]
    if archive.hashes != previous["input_hashes_sha256"] or coverage != previous["scope"]:
        raise ValueError("Market data changed since the baseline")
    before, baseline_ledgers = {}, {}
    for symbol, bars in archive.bars.items():
        verify_daily_bands(bars)
        before[symbol] = {}
        for arm, _ in ARMS:
            filename = f"{symbol}-{arm}-tight-exits.json"
            raw = (BASELINE / filename).read_bytes()
            ledger = json.loads(raw)
            if ledger["summary"] != old_summary["results"][symbol][arm]["tight_exit_replay"]:
                raise ValueError(f"Baseline ledger does not match saved summary: {filename}")
            baseline_ledgers[filename] = sha256(raw).hexdigest()
            before[symbol][arm] = _trade_stats(ledger)

    sources = (
        *previous["code_hashes_sha256"],
        "scripts/run_etf_bos_pivot_comparison.py",
        "tests/test_etf_bos_pivot_side.py",
    )
    protocol = {
        "schema": "etf_bos_pivot_comparison_v3",
        "baseline_directory": str(BASELINE.relative_to(ROOT)),
        "baseline_protocol_sha256": old_sha,
        "baseline_ledger_sha256": baseline_ledgers,
        "input_hashes_sha256": archive.hashes,
        "code_hashes_sha256": {p: sha256((ROOT / p).read_bytes()).hexdigest() for p in sources},
        "coverage": coverage,
        "only_strategy_change": {
            "pivot_bars_per_side": {"before": PIVOT_SIDE, "after": AFTER_PIVOT_SIDE}
        },
        "preserved_exit_rules": previous["new_exit_replay"],
        "preserved_slippage_per_side": SLIPPAGE,
        "preserved_all_other_v2_settings": True,
        "trading_day_definition": "distinct exchange dates of completed intraday trades, per symbol and arm",
        "historical_replay_rounds": 1,
        "baseline_rerun": False,
        "network_calls": 0,
        "llm_calls": 0,
        "parameter_search": False,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    _write_new(args.output / "protocol.json", protocol)
    shutil.copyfile(args.v2_signal_source, args.output / "v2_research_etf_bos.py")
    terms = ReplayTerms(stop=NEW_STOP, target=NEW_TARGET, slippage_as_charge=True)
    comparisons = {}
    try:
        for symbol, bars in archive.bars.items():
            signals = scan_upward_bos(bars, pivot_side=AFTER_PIVOT_SIDE)
            comparisons[symbol] = {}
            for arm, filtered in ARMS:
                ledger = replay(bars, signals, require_increasing=filtered, terms=terms)
                after = _trade_stats(ledger)
                _write_new(args.output / f"{symbol}-{arm}-one-bar-pivots.json", ledger)
                comparisons[symbol][arm] = {"before": before[symbol][arm], "after": after}
    except (ValueError, ArithmeticError) as error:
        _write_new(args.output / "failure.json", {"status": "stopped", "reason": str(error)})
        raise

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": sha256((args.output / "protocol.json").read_bytes()).hexdigest(),
        "results": comparisons,
        "seconds": round(time.monotonic() - started, 3),
        "peak_rss_mib": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (1024**2 if sys.platform == "darwin" else 1024),
            2,
        ),
    }
    _write_new(args.output / "summary.json", summary)
    print(
        json.dumps(
            {k: summary[k] for k in ("seconds", "peak_rss_mib", "protocol_sha256")}, default=_encode
        )
    )


if __name__ == "__main__":
    main()
