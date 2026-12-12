#!/usr/bin/env python3
"""Replay BOS with only the breakout bar's volume below the prior bar."""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from run_etf_bos_decreasing_volume import _select_decreasing
from run_etf_bos_fixed_cost import NEW_STOP, NEW_TARGET
from run_etf_bos_pivot_comparison import AFTER_PIVOT_SIDE, _trade_stats
from run_etf_bos_volume import INPUT, ROOT, _encode, _no_network, _write_new

if TYPE_CHECKING:
    from qtrade.strategies.research_etf_bos import BosSignal

BASELINE = ROOT / "data/research/etf_bos_volume_5m_pivot1_decreasing_v4"
ARM = "bos_breakout_lower_volume"


def _select_lower_breakout(signals: tuple[BosSignal, ...]) -> tuple[BosSignal, ...]:
    """Change only the volume comparison, keeping scanner continuity requirements."""
    return tuple(s for s in signals if s.volumes[2] < s.volumes[1])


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
    previous_bytes = (BASELINE / "protocol.json").read_bytes()
    previous = json.loads(previous_bytes)
    previous_sha = sha256(previous_bytes).hexdigest()
    old_summary = json.loads((BASELINE / "summary.json").read_bytes())
    exits = previous["preserved_exit_rules"]
    if (
        previous["schema"] != "etf_bos_decreasing_volume_v4"
        or old_summary["protocol_sha256"] != previous_sha
        or previous["pivot_bars_per_side"] != AFTER_PIVOT_SIDE
        or Decimal(exits["stop_fraction"]) != NEW_STOP
        or Decimal(exits["target_fraction"]) != NEW_TARGET
        or Decimal(previous["preserved_slippage_per_side"]) != SLIPPAGE
        or previous["only_strategy_change"]["volume"]["after"] != "V[t-2] > V[t-1] > V[t]"
    ):
        raise ValueError("The baseline is not the frozen three-bar decreasing-volume study")
    for path, expected in previous["code_hashes_sha256"].items():
        if sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen v4 source mismatch: {path}")

    archive = load_etf_archive(INPUT)
    coverage = [
        archive.sessions[0].isoformat(),
        archive.sessions[-1].isoformat(),
        len(archive.sessions),
    ]
    if archive.hashes != previous["input_hashes_sha256"] or coverage != previous["coverage"]:
        raise ValueError("Market data changed since the baseline")
    baseline_hashes = {}
    for symbol, bars in archive.bars.items():
        verify_daily_bands(bars)
        filename = f"{symbol}-bos_decreasing_volume.json"
        raw = (BASELINE / filename).read_bytes()
        stats = json.loads(json.dumps(_trade_stats(json.loads(raw)), default=_encode))
        if stats != old_summary["results"][symbol]["bos_decreasing_volume"]:
            raise ValueError(f"Frozen v4 ledger does not match summary: {filename}")
        baseline_hashes[filename] = sha256(raw).hexdigest()

    sources = (
        *previous["code_hashes_sha256"],
        "scripts/run_etf_bos_breakout_lower_volume.py",
        "tests/test_etf_bos_breakout_lower_volume.py",
    )
    protocol = {
        "schema": "etf_bos_breakout_lower_volume_v5",
        "baseline_directory": str(BASELINE.relative_to(ROOT)),
        "baseline_protocol_sha256": previous_sha,
        "baseline_ledger_sha256": baseline_hashes,
        "input_hashes_sha256": archive.hashes,
        "code_hashes_sha256": {p: sha256((ROOT / p).read_bytes()).hexdigest() for p in sources},
        "coverage": coverage,
        "pivot_bars_per_side": AFTER_PIVOT_SIDE,
        "only_strategy_change": {
            "volume": {"before": "V[t-2] > V[t-1] > V[t]", "after": "V[t] < V[t-1]"}
        },
        "preserved_exit_rules": exits,
        "preserved_slippage_per_side": SLIPPAGE,
        "preserved_all_other_v4_settings": True,
        "historical_replay_rounds": 1,
        "baseline_rerun": False,
        "network_calls": 0,
        "llm_calls": 0,
        "parameter_search": False,
    }

    args.output.mkdir(parents=True, exist_ok=False)
    _write_new(args.output / "protocol.json", protocol)
    terms = ReplayTerms(stop=NEW_STOP, target=NEW_TARGET, slippage_as_charge=True)
    results = {}
    try:
        for symbol, bars in archive.bars.items():
            baseline = old_summary["results"][symbol]
            signals = scan_upward_bos(bars, pivot_side=AFTER_PIVOT_SIDE)
            if (
                len(signals) != baseline["bos_only"]["signals"]
                or len(_select_decreasing(signals)) != baseline["bos_decreasing_volume"]["signals"]
            ):
                raise ValueError(f"The signal scanner no longer matches the frozen rules: {symbol}")
            chosen = _select_lower_breakout(signals)
            ledger = replay(bars, chosen, require_increasing=False, terms=terms)
            _write_new(args.output / f"{symbol}-{ARM}.json", ledger)
            results[symbol] = {**baseline, ARM: _trade_stats(ledger)}
    except (ArithmeticError, ValueError) as error:
        _write_new(args.output / "failure.json", {"status": "stopped", "reason": str(error)})
        raise

    summary = {
        "protocol_sha256": sha256((args.output / "protocol.json").read_bytes()).hexdigest(),
        "results": results,
        "seconds": round(time.monotonic() - started, 3),
        "peak_rss_mib": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (1024**2 if sys.platform == "darwin" else 1024),
            2,
        ),
    }
    _write_new(args.output / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("seconds", "peak_rss_mib", "protocol_sha256")}))


if __name__ == "__main__":
    main()
