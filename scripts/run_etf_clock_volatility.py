"""Offline, gated study of whether relative volume improves volatility forecasts."""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from scripts.run_etf_bos_exit_grid import WINDOWS, Window, load_inputs
from scripts.run_etf_bos_prediction import _sessions, _tape
from scripts.run_etf_bos_volume import ROOT, _no_network, _write_new
from scripts.run_etf_intraday_momentum import INVENTORY, SOURCES

PLAN = ROOT / "research/etf_clock_volatility_v1/PLAN.md"


def evaluate(
    out: Path, entries: list[dict], calendar: tuple[str, ...], window: Window, frozen: dict | None
) -> tuple[dict, dict | None]:
    import numpy as np

    from qtrade.backtest.etf_clock_volatility import (
        ARMS,
        COLUMNS,
        INITIAL,
        fit,
        observations,
        predict,
        scores,
        walk_forward,
    )
    from qtrade.strategies.etf_intraday_momentum import LOOKBACK

    first, end = window.bounds(calendar, 1)
    start = max(first, LOOKBACK)
    symbols = [entry["symbol"] for entry in entries]
    if (window.name == "train") != (frozen is None):
        raise ValueError("Non-training stages require the frozen training fit")
    if frozen is not None and frozen["symbols"] != symbols:
        raise ValueError("Unexpected ETF order")
    skip = start - LOOKBACK
    days = calendar[start:end]
    panel = np.stack(
        [observations(_sessions(e, calendar[:end])[skip:], calendar[skip:end]) for e in entries],
        axis=1,
    )
    if panel.shape != (len(days), 35, len(COLUMNS)) or not np.isfinite(panel).all():
        raise ValueError("Incomplete ETF panel")

    if frozen is None:
        preds = walk_forward(panel)
        offset = INITIAL
        fitted = {"symbols": symbols, "models": fit(panel)}
    else:
        preds = np.stack([predict(frozen["models"], row[:, :-1]) for row in panel])
        offset = 0
        fitted = None
    result = scores(panel[offset:, :, -1], preds, days[offset:], stage=window.name)
    tape = [
        {
            "day": d,
            "panel": panel[i].tolist(),
            "forecast": preds[i - offset].tolist() if i >= offset else None,
        }
        for i, d in enumerate(days)
    ]
    result.update({"tape": _tape(out, window.name, tape), "columns": COLUMNS, "arms": ARMS})
    return result, fitted


def run_stages(out: Path, entries: list[dict], calendar: tuple[str, ...]) -> dict:
    results = {}
    fit_hash = None
    path = out / "fit.json"
    for window in WINDOWS:
        frozen = None
        if window.name != "train":
            raw = path.read_bytes()
            if sha256(raw).hexdigest() != fit_hash:
                raise ValueError("Training coefficients changed")
            frozen = json.loads(raw)
        try:
            result, fitted = evaluate(out, entries, calendar, window, frozen)
        except Exception as exc:
            _write_new(out / "failure.json", {"stage": window.name, "reason": str(exc)})
            raise
        if fitted is not None:
            _write_new(path, fitted)
            fit_hash = sha256(path.read_bytes()).hexdigest()
        results[window.name] = result
        print(window.name, "passed:", result["passed"], flush=True)
        if not result["passed"]:
            break
    return {"fit_sha256": fit_hash, "stages": results}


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
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    resource.setrlimit(resource.RLIMIT_FSIZE, (8 * 1024**2, 8 * 1024**2))
    sys.addaudithook(_no_network)
    started = time.monotonic()
    entries, calendar, reference = load_inputs()
    symbols = [e["symbol"] for e in entries]
    if (
        reference["inventory_sha256"] != INVENTORY
        or len(set(symbols)) != 35
        or len(calendar) != 213
    ):
        raise ValueError("ETF inventory or calendar drift")
    sources = set(SOURCES) | {
        "scripts/run_etf_clock_volatility.py",
        "src/qtrade/backtest/etf_clock.py",
        "src/qtrade/backtest/etf_clock_interaction.py",
        "src/qtrade/backtest/etf_clock_volatility.py",
        "src/qtrade/backtest/etf_opening_edge.py",
        "src/qtrade/strategies/etf_clock_interaction.py",
        "src/qtrade/data/research_etf_minutes.py",
    }
    protocol = {
        "schema": "etf_clock_volatility_v1",
        "historical_only": True,
        "blind": False,
        "plan": PLAN.read_text(encoding="utf-8"),
        "windows": [asdict(w) for w in WINDOWS],
        "inventory_sha256": INVENTORY,
        "symbols": symbols,
        "calendar_sha256": reference["calendar_sha256"],
        "data_sha256": {e["symbol"]: e["sha256"] for e in entries},
        "source_sha256": {s: sha256((ROOT / s).read_bytes()).hexdigest() for s in sorted(sources)},
    }
    out.mkdir(parents=True, exist_ok=False)
    _write_new(out / "protocol.json", protocol)
    token = sha256((out / "protocol.json").read_bytes()).hexdigest()
    result = run_stages(out, entries, calendar)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary = {
        "protocol_sha256": token,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "peak_rss_mib": round(rss / (1024**2 if sys.platform == "darwin" else 1024), 1),
    }
    _write_new(out / "summary.json", {**summary, **result})
    print(summary)


if __name__ == "__main__":
    main()
