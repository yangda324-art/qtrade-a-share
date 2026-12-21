"""Training gate for the preregistered ETF clock-volume interaction."""

from __future__ import annotations

import argparse
import os
import resource
import sys
import time
from datetime import date
from hashlib import sha256
from pathlib import Path

from scripts.run_etf_bos_exit_grid import TRAIN, load_inputs
from scripts.run_etf_bos_prediction import _sessions, _tape
from scripts.run_etf_bos_volume import ROOT, _no_network, _write_new
from scripts.run_etf_intraday_momentum import INVENTORY, SOURCES

PLAN = ROOT / "research/etf_clock_interaction_v1/PLAN.md"


def observations(entry: dict, days: tuple[str, ...]) -> list[tuple[float, float, float]]:
    from qtrade.backtest.etf_clock import half_hours
    from qtrade.strategies.etf_clock_interaction import observe
    from qtrade.strategies.etf_intraday_momentum import LOOKBACK

    history = []
    rows = []
    for day, bars in zip(days, _sessions(entry, days), strict=True):
        signal = observe(bars[:12], history[-LOOKBACK:]) if len(history) >= LOOKBACK else None
        # Only labels and future sessions may see the completed day.
        moves, volumes = half_hours(bars, day)
        if signal is not None:
            rows.append((*signal, moves[2]))
        total = sum(volumes)
        history.append((date.fromisoformat(day), volumes[0] / total, volumes[1] / total))
    return rows


def evaluate(out: Path, entries: list[dict], days: tuple[str, ...]) -> dict:
    import numpy as np

    from qtrade.backtest.etf_clock_interaction import INITIAL, fit, scores, walk_forward
    from qtrade.strategies.etf_intraday_momentum import LOOKBACK

    dates = days[LOOKBACK:]
    panel = np.stack([observations(e, days) for e in entries], axis=1)
    if panel.shape != (96, 35, 3) or not np.isfinite(panel).all():
        raise ValueError("Expected a balanced 96 x 35 training panel")
    preds = walk_forward(panel)
    r, a, y = np.moveaxis(panel, -1, 0)
    result = scores(y[INITIAL:], preds, dates[INITIAL:])
    records = []
    for t, day in enumerate(dates):
        records.append(
            {
                "day": day,
                "r_bp": r[t].tolist(),
                "a": a[t].tolist(),
                "y_bp": y[t].tolist(),
                "forecast_mean_base_interaction": preds[t - INITIAL].tolist()
                if t >= INITIAL
                else None,
            }
        )
    fitted = fit(panel)
    _write_new(out / "fit.json", {"symbols": [e["symbol"] for e in entries], **fitted})
    return {
        "training_panel": _tape(out, "train", records),
        "fit_sha256": sha256((out / "fit.json").read_bytes()).hexdigest(),
        "initial_last": dates[INITIAL - 1],
        "screen": result,
        "counts": {
            "positive_a": int((a > 0).sum()),
            "positive_r": int((r > 0).sum()),
            "negative_r": int((r < 0).sum()),
            "flat_r": int((r == 0).sum()),
        },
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
    entries, calendar, reference = load_inputs()
    first, end = TRAIN.bounds(calendar, 1)
    symbols = [e["symbol"] for e in entries]
    if first != 0 or reference["inventory_sha256"] != INVENTORY or len(set(symbols)) != 35:
        raise ValueError("ETF inventory or calendar drift")
    sources = set(SOURCES) | {
        "scripts/run_etf_clock_interaction.py",
        "src/qtrade/backtest/etf_clock.py",
        "src/qtrade/backtest/etf_clock_interaction.py",
        "src/qtrade/backtest/etf_opening_edge.py",
        "src/qtrade/strategies/etf_clock_interaction.py",
        "src/qtrade/data/research_etf_minutes.py",
    }
    protocol = {
        "schema": "etf_clock_interaction_v1",
        "historical_only": True,
        "blind": False,
        "plan": PLAN.read_text(encoding="utf-8"),
        "train_days": calendar[:end],
        "inventory_sha256": INVENTORY,
        "symbols": symbols,
        "data_sha256": {e["symbol"]: e["sha256"] for e in entries},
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
    print({**summary, "passed": result["screen"]["passed"]})


if __name__ == "__main__":
    main()
