"""One training-only screen of half-hour periodicity in the local ETF archive."""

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

PLAN = ROOT / "research/etf_clock_v1/PLAN.md"


def evaluate(out: Path, entries: list[dict], days: tuple[str, ...]) -> dict:
    import numpy as np

    from qtrade.backtest.etf_clock import SLOTS, half_hours, study
    from qtrade.strategies.etf_intraday_momentum import LOOKBACK
    from qtrade.strategies.etf_peer_momentum import PEERS

    symbols = [e["symbol"] for e in entries]
    groups = [e["group"] for e in entries]
    peers = set().union(*PEERS.values())
    if len(peers) != 16 or not peers <= set(symbols) or groups.count("cross_border_equity") != 28:
        raise ValueError("ETF group drift")
    moves = np.empty((len(days), SLOTS, len(entries)))
    volumes = np.empty_like(moves)
    for j, entry in enumerate(entries):
        for i, (day, bars) in enumerate(zip(days, _sessions(entry, days), strict=True)):
            moves[i, :, j], volumes[i, :, j] = half_hours(bars, day)
    summary, scores = study(moves, volumes, symbols, groups, peers)
    dates = days[LOOKBACK:]
    records = [
        {"day": d, **{k: float(v[i]) for k, v in scores.items()}} for i, d in enumerate(dates)
    ]
    return {"first": dates[0], "last": dates[-1], "daily": _tape(out, "daily", records), **summary}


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
    entries, calendar, reference = load_inputs()
    start, end = TRAIN.bounds(calendar, 1)
    if start != 0 or reference["inventory_sha256"] != INVENTORY or len(entries) != 35:
        raise ValueError("Unexpected calendar or ETF selection")
    sources = set(SOURCES) | {
        "scripts/run_etf_clock.py",
        "src/qtrade/backtest/etf_clock.py",
        "src/qtrade/strategies/etf_peer_momentum.py",
        "src/qtrade/data/research_etf_minutes.py",
    }
    protocol = {
        "schema": "etf_clock_v1",
        "historical_only": True,
        "blind": False,
        "plan": PLAN.read_text(encoding="utf-8"),
        "window": asdict(TRAIN),
        "inventory_sha256": INVENTORY,
        "calendar_sha256": reference["calendar_sha256"],
        "symbols": {e["symbol"]: {"group": e["group"], "sha256": e["sha256"]} for e in entries},
        "source_sha256": {s: sha256((ROOT / s).read_bytes()).hexdigest() for s in sorted(sources)},
    }
    out.mkdir(parents=True, exist_ok=False)
    _write_new(out / "protocol.json", protocol)
    token = sha256((out / "protocol.json").read_bytes()).hexdigest()
    try:
        result = evaluate(out, entries, calendar[:end])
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
    print({**summary, "keep_price": result["keep_price"], "keep_profile": result["keep_profile"]})


if __name__ == "__main__":
    main()
