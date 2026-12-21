"""Offline matched-horizon research using previously frozen ETF scores."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from hashlib import sha256
from pathlib import Path

from scripts.run_etf_bos_exit_grid import WINDOWS, load_inputs
from scripts.run_etf_bos_prediction import _sessions, _tape
from scripts.run_etf_bos_volume import ROOT, _write_new
from scripts.run_etf_persistence import checked, limits, usage

PLAN = ROOT / "research/etf_residual_decay_v1/PLAN.md"
PLAN_SHA = "b1b56001c122aea788b7148a292b9b15df9f30e7a45e787427d5e11f88c41120"
TRAIN = "etf_residual_learning_v1/"
LATER = "etf_class_transfer_v1/"
PINS = {
    TRAIN + "protocol.json": "5ca863670fdb6bba6c20a54f3fc3248aa2f3eb54d979d985dd356611799422a1",
    TRAIN + "panel.json.gz": "113a2fe49a1b256d96775332cec9b840dddb4ee56aead4f5f99c2acd1d19cf0a",
    LATER + "protocol.json": "2001fb37fd1e8d4314942e84d6de0dce7757bab6374a44593825fa6eaec50de7",
    LATER
    + "validation.json.gz": "a7dbcbb4af55e2e7c274c73c553c5f4a5d6666558d96c8b3535a4f2266dcf918",
    LATER + "review.json.gz": "6ad3aafc424509037e671e24d9705b3c915fe422245459423537a87ef3a24d9a",
}


def frozen(symbols: list[str], days: tuple[str, ...], reference: dict) -> tuple:
    import numpy as np

    def read(path: str) -> bytes:
        return checked(ROOT / "data/research" / path, PINS[path])

    for name in (TRAIN, LATER):
        prior = json.loads(read(name + "protocol.json"))
        if (
            prior["symbols"] != symbols
            or prior["data_sha256"] != reference["symbols"]
            or (name == TRAIN and prior["signal_slots"] != [0, 1, 2, 4, 5])
        ):
            raise ValueError("Score archive order or prices changed")
    scores, original = [], []
    for window in WINDOWS:
        a, b = window.bounds(days, 1)
        early = window.name == "train"
        path = TRAIN + "panel.json.gz" if early else LATER + window.name + ".json.gz"
        rows = json.loads(gzip.decompress(read(path)))
        if tuple(r["day"] for r in rows) != days[max(a, 20) : b]:
            raise ValueError("Unexpected frozen dates")
        scores.extend(r["S" if early else "fixed_s"][:3] for r in rows)
        original.extend(r["Y"][:3] for r in rows)
    return np.asarray(scores), np.asarray(original)


def evaluate(out: Path, entries: list[dict], calendar: tuple[str, ...], ref: dict) -> dict:
    import numpy as np

    from qtrade.backtest import etf_residual_decay as decay
    from qtrade.backtest.etf_bos import verify_daily_bands
    from qtrade.strategies.etf_intraday_momentum import LOOKBACK
    from qtrade.strategies.etf_peer_momentum import PEERS

    universe = [e["symbol"] for e in entries]
    raw, prior = frozen(universe, calendar, ref)
    symbols = [s for members in PEERS.values() for s in members]
    idx = [universe.index(s) for s in symbols]
    days = calendar[LOOKBACK:]
    scores = raw[..., idx]
    selected = decay.picks(scores, symbols)
    targets = np.empty((*scores.shape, len(decay.KEYS)))
    events, flags = [], {}
    for k, col in enumerate(idx):
        sessions = _sessions(entries[col], calendar)
        flags[symbols[k]] = verify_daily_bands(
            tuple(bar for session in sessions for bar in session)
        )
        for d, day in enumerate(days):
            bars = sessions[d + LOOKBACK]
            for j, buy in enumerate(decay.BUYS):
                targets[d, j, k] = decay.labels(bars, buy)
                if selected[d, j, k]:
                    row = decay.matched_event(sessions[d : d + LOOKBACK], bars, buy)
                    events.append({"day": day, "symbol": symbols[k], "buy": buy, **row})
        del sessions
    np.testing.assert_allclose(targets[..., 0], prior[..., idx], rtol=0, atol=1e-9)
    tape = _tape(
        out,
        "labels",
        [
            {"day": day, "s": s.tolist(), "bp": y.tolist()}
            for day, s, y in zip(days, scores, targets, strict=True)
        ],
    )
    fills = _tape(out, "events", events)
    stages = {}
    for w in WINDOWS:
        a, b = w.bounds(calendar, 1)
        sl = slice(max(0, a - LOOKBACK), b - LOOKBACK)
        rows = [e for e in events if w.start <= e["day"] <= w.end]
        stages[w.name] = decay.study(list(days[sl]), symbols, scores[sl], targets[sl], rows)
    decision = {
        key: all(
            decay.passes(stages[n], key, final=n == "review") for n in ("validation", "review")
        )
        for key in decay.KEYS
    }
    return {
        "labels": tape,
        "events": fills,
        "checked_labels": scores.size,
        "band_flags": flags,
        "stages": stages,
        "passed": decision,
        "stop": not any(decision.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    limits()
    started = time.monotonic()

    from qtrade.backtest import etf_residual_decay as decay
    from qtrade.execution import etf_participation as fill

    entries, calendar, ref = load_inputs()
    if (
        str(fill.COMMISSION),
        str(fill.SLIPPAGE),
        fill.COMMISSION_MIN,
        fill.BUY_PCT,
        fill.SELL_PCT,
        fill.LOT,
        decay.INITIAL_CASH,
    ) != ("0.0001", "0.00015", 5, 1, 5, 100, 100000):
        raise ValueError("Changed historical execution terms")
    sources = (
        "scripts/run_etf_residual_decay.py",
        "src/qtrade/backtest/etf_residual_decay.py",
        "src/qtrade/backtest/etf_class_neutral.py",
        "src/qtrade/backtest/etf_intraday_momentum.py",
        "src/qtrade/execution/etf_participation.py",
        "src/qtrade/backtest/etf_momentum_stats.py",
        "src/qtrade/backtest/etf_bos_participation.py",
        "src/qtrade/backtest/etf_factor_decay.py",
    )
    protocol = {
        "schema": "etf_residual_decay_v1",
        "historical_only": True,
        "blind": False,
        "prior_sha256": PINS,
        "plan": checked(PLAN, PLAN_SHA).decode(),
        "plan_sha256": PLAN_SHA,
        "data_sha256": ref["symbols"],
        "themes": decay.PEERS,
        "buys": decay.BUYS,
        "keys": decay.KEYS,
        "costs": ref["costs"],
        "source_sha256": {s: sha256((ROOT / s).read_bytes()).hexdigest() for s in sources},
    }
    out.mkdir(parents=True, exist_ok=False)
    _write_new(out / "protocol.json", protocol)
    try:
        result = evaluate(out, entries, calendar, ref)
    except Exception as err:
        _write_new(out / "failure.json", {"error": repr(err), **usage(started)})
        raise
    run = {
        "protocol_sha256": sha256((out / "protocol.json").read_bytes()).hexdigest(),
        **usage(started),
    }
    _write_new(out / "summary.json", {**result, **run})
    print(run, result["checked_labels"], result["passed"])


if __name__ == "__main__":
    main()
