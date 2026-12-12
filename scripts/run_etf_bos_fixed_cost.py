#!/usr/bin/env python3
"""Restate the saved ETF tape, then replay one tighter-exit fixed-cost comparison."""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import sys
import tarfile
import time
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from run_etf_bos_volume import FINGERPRINTS, INPUT, ROOT, _encode, _no_network, _write_new

RECORDED = ROOT / "data/research/etf_bos_volume_5m_2sl5tp_v1"
NEW_STOP = Decimal("0.005")
NEW_TARGET = Decimal("0.01")
ARMS = (("bos_only", False), ("bos_increasing_volume", True))


def _verify_v1_sources(path: Path, hashes: dict[str, str]) -> None:
    if set(hashes) != set(FINGERPRINTS):
        raise ValueError("Unrecognized original strategy code inventory")
    with tarfile.open(path, "r:gz") as bundle:
        for name, expected in hashes.items():
            member = bundle.getmember(name)
            stream = bundle.extractfile(member) if member.isfile() else None
            if stream is None:
                raise ValueError(f"Missing original source: {name}")
            with stream:
                if sha256(stream.read()).hexdigest() != expected:
                    raise ValueError(f"Original source hash mismatch: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--v1-sources", type=Path, required=True, help="The preserved v1 source tar.gz"
    )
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

    from qtrade.backtest.etf_bos import (
        ReplayTerms,
        replay,
        reprice_recorded_ledger,
        verify_daily_bands,
    )
    from qtrade.data.research_etf_minutes import load_etf_archive
    from qtrade.execution.research_etf_fills import SLIPPAGE
    from qtrade.strategies.research_etf_bos import scan_upward_bos

    started = time.monotonic()
    old_bytes = (RECORDED / "protocol.json").read_bytes()
    old_protocol = json.loads(old_bytes)
    old_summary = json.loads((RECORDED / "summary.json").read_bytes())
    old_sha = sha256(old_bytes).hexdigest()
    if (
        old_protocol["schema"] != "etf_bos_incremental_volume_5m_v1"
        or old_summary["protocol_sha256"] != old_sha
    ):
        raise ValueError("The recorded result does not match its frozen protocol")
    _verify_v1_sources(args.v1_sources, old_protocol["code_hashes_sha256"])
    archive = load_etf_archive(INPUT)
    if archive.hashes != old_protocol["input_hashes_sha256"]:
        raise ValueError("Original market-data fingerprints changed")
    for bars in archive.bars.values():
        verify_daily_bands(bars)

    source_paths = (
        *FINGERPRINTS,
        "scripts/run_etf_bos_fixed_cost.py",
        "tests/test_etf_bos_fixed_cost.py",
    )
    protocol = {
        "schema": "etf_bos_fixed_cost_comparison_v2",
        "original_results": str(RECORDED.relative_to(ROOT)),
        "original_protocol_sha256": old_sha,
        "original_source_archive_sha256": sha256(args.v1_sources.read_bytes()).hexdigest(),
        "input_hashes_sha256": archive.hashes,
        "code_hashes_sha256": {
            p: sha256((ROOT / p).read_bytes()).hexdigest() for p in source_paths
        },
        "scope": old_protocol["coverage"],
        "signals_and_allocation_unchanged": True,
        "arms": [arm for arm, _ in ARMS],
        "slippage_per_side_on_reference_notional": SLIPPAGE,
        "slippage_method": "cash charge at exact Decimal rate; no fill price adjustment or rounding",
        "commission": "same assumptions as v1; preserve original actual fees for the restated tape",
        "restatement": "keep exact original trade timestamps, quantities and old exit decisions; replace only modeled friction",
        "new_exit_replay": {
            "stop_fraction": NEW_STOP,
            "target_fraction": NEW_TARGET,
            "basis": "entry reference price before fees, triggers rounded outward to valid ticks",
            "timing_and_limits": "same as v1; stop-first if both touched and open inside the two levels",
        },
        "historical_replay_rounds": 1,
        "additional_data_or_parameter_search": False,
        "network_calls": 0,
        "llm_calls": 0,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    _write_new(args.output / "protocol.json", protocol)
    shutil.copyfile(args.v1_sources, args.output / "v1_sources.tar.gz")
    results = {}
    terms = ReplayTerms(stop=NEW_STOP, target=NEW_TARGET, slippage_as_charge=True)
    try:
        for symbol, bars in archive.bars.items():
            signals = scan_upward_bos(bars)
            results[symbol] = {}
            for arm, filtered in ARMS:
                archive_file = RECORDED / f"{symbol}-{arm}.json"
                archived_bytes = archive_file.read_bytes()
                recorded = json.loads(archived_bytes)
                if recorded["summary"] != old_summary["results"][symbol][arm]:
                    raise ValueError(f"Recorded ledger disagrees with its summary: {symbol} {arm}")
                restated = reprice_recorded_ledger(recorded)
                new = replay(bars, signals, require_increasing=filtered, terms=terms)
                if new["summary"]["selected_signals"] != recorded["summary"]["selected_signals"]:
                    raise ValueError(f"BOS signal count changed: {symbol} {arm}")
                _write_new(args.output / f"{symbol}-{arm}-restatement.json", restated)
                _write_new(args.output / f"{symbol}-{arm}-tight-exits.json", new)
                results[symbol][arm] = {
                    "original_ledger_sha256": sha256(archived_bytes).hexdigest(),
                    "original_net_pnl": recorded["summary"]["net_pnl"],
                    "repriced_same_trades": restated["summary"],
                    "tight_exit_replay": new["summary"],
                }
    except (ValueError, ArithmeticError) as error:
        _write_new(args.output / "failure.json", {"status": "stopped", "reason": str(error)})
        raise

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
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
    print(
        json.dumps(
            {k: summary[k] for k in ("seconds", "peak_rss_mib", "protocol_sha256")}, default=_encode
        )
    )


if __name__ == "__main__":
    main()
