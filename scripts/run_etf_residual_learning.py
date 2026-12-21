"""Offline Phase 1/2 of the ETF residual study. No post-June evaluation path."""

from __future__ import annotations

import argparse
import time
from hashlib import sha256
from pathlib import Path

from scripts.run_etf_bos_exit_grid import TRAIN, load_inputs
from scripts.run_etf_bos_prediction import _sessions, _tape
from scripts.run_etf_bos_volume import ROOT, _write_new
from scripts.run_etf_intraday_momentum import INVENTORY, SOURCES
from scripts.run_etf_persistence import limits, usage

PLAN = ROOT / "research/etf_residual_learning_v1/PLAN.md"


def training_data(entries: list[dict], days: tuple[str, ...]) -> dict:
    import numpy as np

    from qtrade.backtest.etf_clock import SLOTS, half_hours
    from qtrade.backtest.etf_clock_volatility import realized_bp
    from qtrade.backtest.etf_residual_learning import dataset

    if (len(days), days[0], days[-1]) != (116, "2026-01-05", "2026-06-30"):
        raise ValueError("Only the pinned first-half window is permitted")
    moves = np.empty((len(days), SLOTS, len(entries)))
    volumes = np.empty_like(moves, dtype=np.int64)
    rv = np.empty_like(moves)
    for j, entry in enumerate(entries):
        sessions = _sessions(entry, days)
        for i, (day, bars) in enumerate(zip(days, sessions, strict=True)):
            moves[i, :, j], volumes[i, :, j] = half_hours(bars, day)
            rv[i, :, j] = [realized_bp(bars[k : k + 6]) for k in range(0, len(bars), 6)]
    return dataset(moves, volumes, rv)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    limits()
    started = time.monotonic()

    import numpy as np
    import sklearn

    from qtrade.backtest.etf_clock_interaction import INITIAL
    from qtrade.backtest.etf_residual_learning import evaluate, walk_forward
    from qtrade.strategies.etf_intraday_momentum import LOOKBACK
    from qtrade.strategies.etf_residual import SIGNALS
    from qtrade.strategies.etf_residual_learning import LASSO, RIDGE, TERMS

    entries, calendar, ref = load_inputs()
    start, end = TRAIN.bounds(calendar, 1)
    days = calendar[start:end]
    dates = days[LOOKBACK:]
    scoring = dates[INITIAL:]
    symbols = [e["symbol"] for e in entries]
    if (
        ref["inventory_sha256"] != INVENTORY
        or len(set(symbols)) != len(symbols)
        or len(symbols) != 35
        or (LOOKBACK, INITIAL, SIGNALS) != (20, 48, (0, 1, 2, 4, 5))
    ):
        raise ValueError("Unexpected inventory or protocol")
    sources = set(SOURCES) | {
        "scripts/run_etf_residual_learning.py",
        "scripts/run_etf_persistence.py",
        "scripts/run_etf_bos_volume.py",
        "src/qtrade/backtest/etf_clock.py",
        "src/qtrade/backtest/etf_clock_interaction.py",
        "src/qtrade/backtest/etf_clock_volatility.py",
        "src/qtrade/backtest/etf_residual.py",
        "src/qtrade/backtest/etf_residual_learning.py",
        "src/qtrade/backtest/etf_opening_edge.py",
        "src/qtrade/data/research_etf_minutes.py",
        "src/qtrade/strategies/etf_residual.py",
        "src/qtrade/strategies/etf_residual_learning.py",
    }
    protocol = {
        "schema": "etf_residual_learning_v1",
        "historical_only": True,
        "stage": "train",
        "blind": False,
        "plan": PLAN.read_text(encoding="utf-8"),
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "terms": TERMS,
        "ridge": RIDGE,
        "lasso": LASSO,
        "days": days,
        "signal_slots": SIGNALS,
        "symbols": symbols,
        "inventory_sha256": INVENTORY,
        "calendar_sha256": ref["calendar_sha256"],
        "data_sha256": ref["symbols"],
        "source_sha256": {s: sha256((ROOT / s).read_bytes()).hexdigest() for s in sorted(sources)},
    }
    out.mkdir(parents=True, exist_ok=False)
    _write_new(out / "protocol.json", protocol)

    def tape(name: str, labels: tuple[str, ...], columns: dict) -> dict:
        records = [
            {"day": day, **{k: v[i].tolist() for k, v in columns.items()}}
            for i, day in enumerate(labels)
        ]
        return _tape(out, name, records)

    try:
        data = training_data(entries, days)
        panel = tape("panel", dates, data)
        predictions, fits = walk_forward(data, dates)
        result = evaluate(data["Y"][INITIAL:], data["S"][INITIAL:], predictions, scoring)
        records = tape("predictions", scoring, predictions)
        models = _tape(out, "fits", fits)
    except Exception as exc:
        _write_new(out / "failure.json", {"reason": str(exc)})
        raise
    run = {
        "protocol_sha256": sha256((out / "protocol.json").read_bytes()).hexdigest(),
        "panel": panel,
        "predictions": records,
        "fits": models,
        "candidate": result["candidate"],
        **usage(started),
    }
    _write_new(out / "summary.json", {**run, "train": result})
    print(run)


if __name__ == "__main__":
    main()
