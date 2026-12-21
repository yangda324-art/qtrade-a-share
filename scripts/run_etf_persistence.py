"""Offline time validation for the original ETF volatility-only model."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import resource
import sys
import time
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from scripts.run_etf_bos_exit_grid import REVIEW, TRAIN, VALIDATION, Window, load_inputs
from scripts.run_etf_bos_prediction import _sessions, _tape
from scripts.run_etf_bos_volume import ROOT, _no_network, _write_new

PRIOR = ROOT / "data/research/etf_clock_volatility_v1"
PLAN = ROOT / "research/etf_persistence_v1/PLAN.md"
PINNED = {
    "protocol.json": "963ac53c79155d5faaa50378a619a587758f31cbebc847980d448dab26b11514",
    "fit.json": "f9293048a1c105daf3cfb66cfb8a7f47bb60b2183e7a064af799d119befb362e",
    "train.json.gz": "140f4d060ba66f4db6c02aea8874aef7e2c2b0b7c720c2dd4edb95ec433e1593",
}


def checked(path: Path, digest: str) -> bytes:
    blob = path.read_bytes()
    if sha256(blob).hexdigest() != digest:
        raise ValueError(f"Changed input: {path.name}")
    return blob


def frozen(entries: list[dict], days: tuple[str, ...], reference: dict) -> dict:
    import numpy as np

    from qtrade.backtest.etf_persistence import fraction

    files = {name: checked(PRIOR / name, token) for name, token in PINNED.items()}
    original = json.loads(files["protocol.json"])
    fit = json.loads(files["fit.json"])
    tape = json.loads(gzip.decompress(files["train.json.gz"]))
    symbols = [e["symbol"] for e in entries]
    if (
        symbols != original["symbols"]
        or symbols != fit["symbols"]
        or original["calendar_sha256"] != reference["calendar_sha256"]
        or original["data_sha256"] != reference["symbols"]
        or [asdict(w) for w in (TRAIN, VALIDATION, REVIEW)] != original["windows"]
    ):
        raise ValueError("Frozen training archive does not match this panel")
    for path, digest in original["source_sha256"].items():
        checked(ROOT / path, digest)
    forecasts = [r for r in tape if r["forecast"] is not None]
    if [r["day"] for r in forecasts] != list(days[TRAIN.sessions - 48 : TRAIN.sessions]):
        raise ValueError("Changed training forecast dates")
    data = np.asarray([row["forecast"] for row in forecasts])
    # Original tape order: history, no-volume base, adjusted, raw.
    static = fraction(data[:, :, 0], data[:, :, 1]).mean(axis=0)
    return {"symbols": symbols, "base": fit["models"]["base"], "static": static.tolist()}


def evaluate(
    out: Path, entries: list[dict], days: tuple[str, ...], model: dict, window: Window
) -> dict:
    import numpy as np

    from qtrade.backtest.etf_clock_volatility import observations
    from qtrade.backtest.etf_persistence import forecast, score
    from qtrade.strategies.etf_intraday_momentum import LOOKBACK

    start, end = window.bounds(days, 1)
    skip = start - LOOKBACK
    panel = np.stack(
        [observations(_sessions(e, days[:end])[skip:], days[skip:end]) for e in entries], axis=1
    )
    if panel.shape != (window.sessions, 35, 6) or model["symbols"] != [
        e["symbol"] for e in entries
    ]:
        raise ValueError("Unexpected ETF panel")
    h, y = panel[:, :, 0], panel[:, :, -1]
    b = forecast(model["base"], panel[:, :, :3])
    stats = score(y, h, b, days[start:end], window.name)
    rows = [
        {"day": d, "h": h[i].tolist(), "b": b[i].tolist(), "z": y[i].tolist()}
        for i, d in enumerate(days[start:end])
    ]
    return {**stats, "tape": _tape(out, window.name, rows)}


def validate(out: Path, entries: list[dict], days: tuple[str, ...], model: dict) -> dict:
    stages = {}
    for window in (VALIDATION, REVIEW):
        try:
            result = evaluate(out, entries, days, model, window)
        except Exception as exc:
            _write_new(out / "failure.json", {"stage": window.name, "reason": str(exc)})
            raise
        stages[window.name] = result
        print(window.name, result["gain"], result["passed"], flush=True)
        if not result["passed"]:
            break
    return stages


def limits() -> None:
    for key in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    resource.setrlimit(resource.RLIMIT_FSIZE, (12 * 1024**2, 12 * 1024**2))
    sys.addaudithook(_no_network)


def usage(started: float) -> dict:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "peak_rss_mib": round(rss / (1024**2 if sys.platform == "darwin" else 1024), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    limits()
    started = time.monotonic()
    entries, days, ref = load_inputs()
    model = frozen(entries, days, ref)
    sources = ("scripts/run_etf_persistence.py", "src/qtrade/backtest/etf_persistence.py")
    protocol = {
        "schema": "etf_persistence_v1",
        "historical_only": True,
        "blind": False,
        "plan": PLAN.read_text(encoding="utf-8"),
        "prior": PINNED,
        "frozen": model,
        "source_sha256": {s: sha256((ROOT / s).read_bytes()).hexdigest() for s in sources},
    }
    out.mkdir(parents=True, exist_ok=False)
    _write_new(out / "protocol.json", protocol)
    token = sha256((out / "protocol.json").read_bytes()).hexdigest()
    stages = validate(out, entries, days, model)
    run = {"protocol_sha256": token, **usage(started)}
    _write_new(out / "summary.json", {**run, "stages": stages})
    print(run)


if __name__ == "__main__":
    main()
