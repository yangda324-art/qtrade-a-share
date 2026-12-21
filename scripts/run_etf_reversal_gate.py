"""Training-only diagnostic. Never evaluates volume filters, trades or holdouts."""

from __future__ import annotations

import argparse
import os
import resource
import sys
import time
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from scripts.run_etf_bos_exit_grid import TRAIN, load_inputs
from scripts.run_etf_bos_prediction import _sessions, _tape
from scripts.run_etf_bos_volume import ROOT, _no_network, _write_new
from scripts.run_etf_intraday_momentum import INVENTORY, SOURCES

PLAN = ROOT / "research/etf_reversal_gate_v1/PLAN.md"


def evaluate(out: Path, entries: dict[str, dict], calendar: tuple[str, ...]) -> dict:
    from qtrade.backtest.etf_reversal_gate import observation, study
    from qtrade.strategies.etf_intraday_momentum import LOOKBACK
    from qtrade.strategies.etf_peer_momentum import PEERS

    first, end = TRAIN.bounds(calendar, 1)
    days = calendar[first + LOOKBACK : end]
    if days[0] != "2026-02-02" or days[-1] != "2026-06-30" or len(days) != 96:
        raise ValueError("Unexpected training dates")
    rows = []
    for theme, symbols in PEERS.items():
        mornings = {}
        for symbol in symbols:
            sessions = _sessions(entries[symbol], calendar[:end])
            mornings[symbol] = [b[:8] for b in sessions[first + LOOKBACK :]]
        for i, day in enumerate(days):
            rows.append(observation(theme, day, {s: mornings[s][i] for s in symbols}))
    return {
        "panel": _tape(out, "train", rows),
        "start": days[0],
        "end": days[-1],
        **study(rows, days),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    for key in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    resource.setrlimit(resource.RLIMIT_CPU, (45, 45))
    resource.setrlimit(resource.RLIMIT_FSIZE, (8 * 1024**2, 8 * 1024**2))
    sys.addaudithook(_no_network)
    started = time.monotonic()

    from qtrade.strategies.etf_peer_momentum import PEERS

    universe, calendar, reference = load_inputs()
    entries = {r["symbol"]: r for r in universe}
    members = {s for group in PEERS.values() for s in group}
    if (
        reference["inventory_sha256"] != INVENTORY
        or not members <= entries.keys()
        or (len(PEERS["health"]), len(PEERS["tech"]), len(members)) != (9, 7, 16)
    ):
        raise ValueError("Universe or peer groups changed")
    sources = set(SOURCES).union(
        {
            "scripts/run_etf_reversal_gate.py",
            "src/qtrade/backtest/etf_reversal_gate.py",
            "src/qtrade/strategies/etf_peer_momentum.py",
            "src/qtrade/backtest/etf_peer_momentum.py",
            "src/qtrade/backtest/etf_opening_edge.py",
        }
    )
    plan = PLAN.read_bytes()
    protocol = {
        "schema": "etf_reversal_gate_v1",
        "historical_only": True,
        "blind": False,
        "plan": plan.decode(),
        "plan_sha256": sha256(plan).hexdigest(),
        "window": asdict(TRAIN),
        "themes": PEERS,
        "inventory_sha256": INVENTORY,
        "symbols": {s: entries[s]["sha256"] for s in sorted(members)},
        "source_sha256": {s: sha256((ROOT / s).read_bytes()).hexdigest() for s in sorted(sources)},
    }
    out.mkdir(parents=True, exist_ok=False)
    _write_new(out / "protocol.json", protocol)
    token = sha256((out / "protocol.json").read_bytes()).hexdigest()
    try:
        result = evaluate(out, entries, calendar)
    except Exception as exc:
        _write_new(out / "failure.json", {"stage": "train", "reason": str(exc)})
        raise
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary = {
        "protocol_sha256": token,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "peak_rss_mib": round(rss / (1024**2 if sys.platform == "darwin" else 1024), 1),
    }
    _write_new(out / "summary.json", {**summary, **result})
    print({**summary, "confirmed": result["confirmed"]})


if __name__ == "__main__":
    main()
