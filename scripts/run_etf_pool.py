"""Offline, bounded ETF study. One new directory per run; never replace past results."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from hashlib import sha256
from pathlib import Path

from scripts.run_etf_bos_exit_grid import WINDOWS, Window, load_inputs
from scripts.run_etf_bos_volume import ROOT, _encode, _write_new
from scripts.run_etf_half_day_attribution import CLASSIFICATION
from scripts.run_etf_persistence import checked, limits, usage
from scripts.run_etf_ten import sessions

PLAN = ROOT / "research/etf_pool_v2/PLAN.md"
PIN = "220517df036840dc65bc4b27a27ab420bf841f9801c62167811751fe1360bbea"


def stage(
    out: Path,
    entries: list[dict],
    calendar: tuple[str, ...],
    window: Window,
    candidates: list[str],
) -> dict:
    import numpy as np

    from qtrade.backtest.etf_bos import _reference_bands, verify_daily_bands
    from qtrade.backtest.etf_pool import capacity, replay
    from qtrade.backtest.etf_ten import prediction, screen
    from qtrade.strategies.etf_pool import HISTORY, NAMES, SLOTS, representatives, signals

    first, end = window.bounds(calendar, 1)
    first = max(HISTORY, first)
    days = list(calendar[first:end])
    symbols = [e["symbol"] for e in entries]
    shape = (len(days) + HISTORY, len(SLOTS), len(entries))
    candles = np.empty((*shape, 6, 6))
    halves = np.empty(shape)
    late = np.empty((shape[0], shape[2]))
    intraday = np.empty_like(late)
    labels = np.empty((len(days), *shape[1:]))
    caps = np.empty_like(labels, dtype=int)
    flags, tapes, bands = {}, [], []
    for k, entry in enumerate(entries):
        tape = sessions(entry, calendar[:end], first - HISTORY)
        flags[symbols[k]] = verify_daily_bands(tuple(b for bars in tape for b in bars))
        tapes.append(tape[HISTORY:])
        bands.append([_reference_bands(row[-2:])[0] for row in tape[HISTORY - 1 : -1]])
        for i, bars in enumerate(tape):
            late[i, k] = bars[-1].close / bars[-6].open - 1
            intraday[i, k] = bars[-1].close / bars[0].open - 1
            for j, s in enumerate(SLOTS):
                candles[i, j, k] = [
                    (b.open, b.high, b.low, b.close, b.volume, b.amount) for b in bars[s - 6 : s]
                ]
                halves[i, j, k] = bars[s + 17].close / bars[s - 6].open - 1
                if i >= HISTORY:
                    labels[i - HISTORY, j, k] = (bars[s + 16].open / bars[s + 1].open - 1) * 10000
                    caps[i - HISTORY, j, k] = capacity(tape[i - 20 : i], s)
    masks, history = signals(candles, halves, late, intraday, symbols)
    masks["always"] = np.ones_like(labels, dtype=bool)
    dest = out / (window.name + ".jsonl.gz")
    results, diagnostic = {}, {}
    with gzip.GzipFile(str(dest), "xb", compresslevel=3, mtime=0) as log:

        def run(name: str, picked: np.ndarray, *, fixed: bool = False) -> dict:
            def emit(record: dict) -> None:
                data = {"arm": name, **record}
                log.write((json.dumps(data, default=_encode, allow_nan=False) + "\n").encode())

            return replay(picked, days, symbols, tapes, bands, caps, emit, fixed=fixed)

        if window.name == "train":
            raw = masks[NAMES[0]]
            unique = representatives(raw, history, symbols)
            diagnostic["raw_fixed"] = run("raw_fixed", raw, fixed=True)[30]
            diagnostic["unique_fixed"] = run("unique_fixed", unique, fixed=True)[30]
            paired = run(NAMES[0], unique)
            diagnostic["shared_30"] = paired[30]
            diagnostic["shared_75"] = paired[75]
            diagnostic["prediction"] = prediction(unique, labels)

        for name in ["always", *candidates]:
            picked = representatives(masks[name], history, symbols)
            paired = run(name, picked)
            results[name] = {
                "raw": int(masks[name].sum()),
                "prediction": prediction(picked, labels),
                "account": paired[75],
                "shadow": paired[30],
            }
    return {
        "days": days,
        "warmup_start": calendar[first - HISTORY],
        "band_flags": flags,
        "ledger_sha256": sha256(dest.read_bytes()).hexdigest(),
        "diagnostic": diagnostic,
        "arms": results,
        "selected": screen(window.name, results, candidates),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    limits()
    started = time.monotonic()
    from qtrade.backtest.etf_pool import START
    from qtrade.execution import etf_participation as fill
    from qtrade.strategies.etf_pool import GROUP, NAMES

    entries, calendar, ref = load_inputs()
    prior = json.loads(
        checked(ROOT / "data/research/etf_residual_v1/protocol.json", CLASSIFICATION)
    )
    if (
        [e["symbol"] for e in entries] != prior["symbols"]
        or set(prior["symbols"]) != GROUP.keys()
        or len(entries) != 35
        or prior["data_sha256"] != ref["symbols"]
        or prior["calendar_sha256"] != ref["calendar_sha256"]
        or (
            str(fill.COMMISSION),
            str(fill.SLIPPAGE),
            fill.COMMISSION_MIN,
            fill.BUY_PCT,
            fill.SELL_PCT,
            fill.LOT,
            START,
        )
        != ("0.0001", "0.00015", 5, 1, 5, 100, 3500000)
    ):
        raise ValueError("Frozen ETF set or execution terms changed")
    sources = (
        "scripts/run_etf_pool.py",
        "scripts/run_etf_ten.py",
        "scripts/run_etf_bos_exit_grid.py",
        "src/qtrade/strategies/etf_pool.py",
        "src/qtrade/strategies/etf_ten.py",
        "src/qtrade/backtest/etf_pool.py",
        "src/qtrade/backtest/etf_ten.py",
        "src/qtrade/backtest/etf_intraday_momentum.py",
        "src/qtrade/backtest/etf_bos.py",
        "src/qtrade/backtest/etf_bos_participation.py",
        "src/qtrade/backtest/etf_momentum_stats.py",
        "src/qtrade/execution/etf_participation.py",
        "src/qtrade/execution/research_etf_fills.py",
        "src/qtrade/data/research_etf_flow.py",
        "src/qtrade/data/research_etf_prefix.py",
    )
    protocol = {
        "plan": checked(PLAN, PIN).decode(),
        "plan_sha256": PIN,
        "historical_only": True,
        "blind": False,
        "input_sha256": ref["symbols"],
        "symbols": prior["symbols"],
        "groups": GROUP,
        "calendar_sha256": ref["calendar_sha256"],
        "costs": ref["costs"],
        "source_sha256": {s: sha256((ROOT / s).read_bytes()).hexdigest() for s in sources},
    }
    out.mkdir(parents=True, exist_ok=False)
    _write_new(out / "protocol.json", protocol)
    candidates = list(NAMES[1:])
    stages = {}
    for window in WINDOWS:
        try:
            result = stage(out, entries, calendar, window, candidates)
            _write_new(out / (window.name + ".json"), result)
        except Exception as err:
            _write_new(out / "failure.json", {"stage": window.name, "error": repr(err)})
            raise
        candidates = result["selected"]
        stages[window.name] = candidates
        if not candidates:
            break
    summary = {"selections": stages, "qualified": candidates, **usage(started)}
    _write_new(out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
