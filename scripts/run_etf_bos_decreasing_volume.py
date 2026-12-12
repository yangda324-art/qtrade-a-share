#!/usr/bin/env python3
"""Replay only the decreasing-volume arm against the frozen one-bar BOS study."""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from run_etf_bos_fixed_cost import ARMS, NEW_STOP, NEW_TARGET
from run_etf_bos_pivot_comparison import AFTER_PIVOT_SIDE, _trade_stats
from run_etf_bos_volume import INPUT, ROOT, _encode, _no_network, _write_new

if TYPE_CHECKING:
    from qtrade.strategies.research_etf_bos import BosSignal

BASELINE = ROOT / "data/research/etf_bos_volume_5m_pivot1_comparison_v3"


def _select_decreasing(signals: tuple[BosSignal, ...]) -> tuple[BosSignal, ...]:
    # The BOS scanner already requires three uninterrupted bars in the same session.
    return tuple(s for s in signals if s.volumes[0] > s.volumes[1] > s.volumes[2])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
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
    from qtrade.strategies.research_etf_bos import scan_upward_bos

    started = time.monotonic()
    old_bytes = (BASELINE / "protocol.json").read_bytes()
    previous = json.loads(old_bytes)
    old_summary = json.loads((BASELINE / "summary.json").read_bytes())
    old_sha = sha256(old_bytes).hexdigest()
    exit_rules = previous["preserved_exit_rules"]
    if (
        previous["schema"] != "etf_bos_pivot_comparison_v3"
        or old_summary["protocol_sha256"] != old_sha
        or previous["only_strategy_change"]["pivot_bars_per_side"]["after"] != AFTER_PIVOT_SIDE
        or Decimal(exit_rules["stop_fraction"]) != NEW_STOP
        or Decimal(exit_rules["target_fraction"]) != NEW_TARGET
        or Decimal(previous["preserved_slippage_per_side"]) != SLIPPAGE
    ):
        raise ValueError("The frozen v3 pivot, exit or cost specification changed")
    for path, expected in previous["code_hashes_sha256"].items():
        if sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen v3 source mismatch: {path}")

    archive = load_etf_archive(INPUT)
    coverage = [
        archive.sessions[0].isoformat(),
        archive.sessions[-1].isoformat(),
        len(archive.sessions),
    ]
    if archive.hashes != previous["input_hashes_sha256"] or coverage != previous["coverage"]:
        raise ValueError("Market data changed since the baseline")
    comparisons, baseline_ledgers = {}, {}
    for symbol, bars in archive.bars.items():
        verify_daily_bands(bars)
        comparisons[symbol] = {}
        for arm, _ in ARMS:
            filename = f"{symbol}-{arm}-one-bar-pivots.json"
            raw = (BASELINE / filename).read_bytes()
            stats = json.loads(json.dumps(_trade_stats(json.loads(raw)), default=_encode))
            if stats != old_summary["results"][symbol][arm]["after"]:
                raise ValueError(f"Frozen v3 ledger does not match summary: {filename}")
            baseline_ledgers[filename] = sha256(raw).hexdigest()
            comparisons[symbol][arm] = stats

    sources = (
        *previous["code_hashes_sha256"],
        "scripts/run_etf_bos_decreasing_volume.py",
        "tests/test_etf_bos_decreasing_volume.py",
    )
    protocol = {
        "schema": "etf_bos_decreasing_volume_v4",
        "baseline_directory": str(BASELINE.relative_to(ROOT)),
        "baseline_protocol_sha256": old_sha,
        "baseline_ledger_sha256": baseline_ledgers,
        "input_hashes_sha256": archive.hashes,
        "code_hashes_sha256": {p: sha256((ROOT / p).read_bytes()).hexdigest() for p in sources},
        "coverage": coverage,
        "pivot_bars_per_side": AFTER_PIVOT_SIDE,
        "only_strategy_change": {
            "volume": {"before": "V[t-2] < V[t-1] < V[t]", "after": "V[t-2] > V[t-1] > V[t]"}
        },
        "preserved_exit_rules": exit_rules,
        "preserved_slippage_per_side": SLIPPAGE,
        "preserved_all_other_v3_settings": True,
        "historical_replay_rounds": 1,
        "baseline_rerun": False,
        "network_calls": 0,
        "llm_calls": 0,
        "parameter_search": False,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    _write_new(args.output / "protocol.json", protocol)
    terms = ReplayTerms(stop=NEW_STOP, target=NEW_TARGET, slippage_as_charge=True)
    try:
        for symbol, bars in archive.bars.items():
            signals = scan_upward_bos(bars, pivot_side=AFTER_PIVOT_SIDE)
            arms = comparisons[symbol]
            if (
                len(signals) != arms["bos_only"]["signals"]
                or sum(s.increasing for s in signals) != arms["bos_increasing_volume"]["signals"]
            ):
                raise ValueError(f"BOS scanner no longer matches its frozen controls: {symbol}")
            ledger = replay(
                bars, _select_decreasing(signals), require_increasing=False, terms=terms
            )
            _write_new(args.output / f"{symbol}-bos_decreasing_volume.json", ledger)
            arms["bos_decreasing_volume"] = _trade_stats(ledger)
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
