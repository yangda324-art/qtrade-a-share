"""Offline, sequential 10-hypothesis ETF study. Write only a new run directory."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from hashlib import sha256
from pathlib import Path

from scripts.collect_etf_t0_cohort import audit_rows
from scripts.run_etf_bos_cohort import DATA
from scripts.run_etf_bos_exit_grid import WINDOWS, Window, load_inputs
from scripts.run_etf_bos_volume import ROOT, _encode, _write_new
from scripts.run_etf_half_day_attribution import CLASSIFICATION
from scripts.run_etf_persistence import checked, limits, usage

PLAN = ROOT / "research/etf_ten_v1/PLAN.md"
PIN = "ff8d35c46a2bb3347c094159feb7f2183b1c839a731c71175a4d6b56f9aa3795"


def sessions(entry: dict, days: tuple[str, ...], offset: int) -> list[tuple]:
    from qtrade.data.research_etf_flow import build_session
    from qtrade.data.research_etf_prefix import read_sessions_prefix

    path = (ROOT / entry["file"]).resolve()
    if not path.is_relative_to(DATA) or path.name != entry["symbol"] + ".json.gz":
        raise ValueError("Unexpected ETF location")
    rows = read_sessions_prefix(path, entry, len(days))[offset * 48 :]
    subset = days[offset:]
    if not audit_rows(rows, entry["symbol"], subset)["passes"]:
        raise ValueError(f"Invalid session: {entry['symbol']}")
    return [build_session(d, rows[k * 48 : k * 48 + 48]) for k, d in enumerate(subset)]


def stage(
    out: Path,
    entries: list[dict],
    calendar: tuple[str, ...],
    groups: list[str],
    window: Window,
    candidates: list[str],
) -> dict:
    import numpy as np

    from qtrade.backtest.etf_bos import INITIAL_CASH, _reference_bands, verify_daily_bands
    from qtrade.backtest.etf_intraday_momentum import exit_reserve
    from qtrade.backtest.etf_ten import Book, prediction, screen
    from qtrade.strategies.etf_ten import HISTORY, SLOTS, signals

    first, end = window.bounds(calendar, 1)
    first = max(first, HISTORY)
    offset = first - HISTORY
    prefix = calendar[:end]
    n = end - first
    shape = (n + HISTORY, len(SLOTS), len(entries))
    candles = np.empty((*shape, 6, 6))
    y = np.empty(shape)
    # Two streaming passes keep at most one instrument's Decimal history in use.
    flags = {}
    for k, entry in enumerate(entries):
        tape = sessions(entry, prefix, offset)
        flags[entry["symbol"]] = verify_daily_bands(tuple(b for day in tape for b in day))
        for i, bars in enumerate(tape):
            for j, s in enumerate(SLOTS):
                candles[i, j, k] = [
                    (b.open, b.high, b.low, b.close, b.volume, b.amount) for b in bars[s - 6 : s]
                ]
                y[i, j, k] = float((bars[s + 7].open / bars[s + 1].open - 1) * 10000)
        del tape
    names = ["always", *candidates]
    symbols = [e["symbol"] for e in entries]
    masks = signals(candles, y, symbols, groups)
    labels = y[HISTORY:]
    masks["always"] = np.ones_like(labels, dtype=bool)
    results = {key: {"prediction": prediction(masks[key], labels)} for key in candidates}
    results["always"] = {"prediction": {"mean_bp": float(labels.mean())}}
    books = {key: Book(n) for key in names}

    dest = out / (window.name + ".jsonl.gz")
    with gzip.GzipFile(str(dest), "xb", compresslevel=3, mtime=0) as log:
        for k, entry in enumerate(entries):
            cash = dict.fromkeys(names, INITIAL_CASH)
            tape = sessions(entry, prefix, offset)
            for d, bars in enumerate(tape[HISTORY:]):
                band, _ = _reference_bands(tape[d + HISTORY - 1][-2:])
                caps = [
                    exit_reserve(
                        [row[s + 7].volume + row[s + 8].volume for row in tape[d : d + HISTORY]]
                    )
                    for s in SLOTS
                ]
                for name in names:
                    active = masks[name][d, :, k]
                    cash[name], trades = books[name].run_day(
                        d, cash[name], bars, band, caps, active
                    )
                    if active.any():
                        record = {
                            "day": prefix[first + d],
                            "symbol": symbols[k],
                            "arm": name,
                            "signals": [s for s, flag in zip(SLOTS, active, strict=True) if flag],
                            "cash": cash[name],
                            "trades": trades,
                        }
                        log.write(
                            (json.dumps(record, default=_encode, allow_nan=False) + "\n").encode()
                        )
            del tape
    for name, book in books.items():
        results[name]["account"] = book.report(len(entries), int(masks[name].sum()))
    return {
        "days": calendar[first:end],
        "band_flags": flags,
        "ledger_sha256": sha256(dest.read_bytes()).hexdigest(),
        "arms": results,
        "selected": screen(window.name, results, candidates),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    limits()
    started = time.monotonic()
    from qtrade.backtest.etf_bos import INITIAL_CASH
    from qtrade.execution import etf_participation as fill
    from qtrade.strategies.etf_ten import NAMES

    entries, calendar, ref = load_inputs()
    prior = json.loads(
        checked(ROOT / "data/research/etf_residual_v1/protocol.json", CLASSIFICATION)
    )
    terms = (
        str(fill.COMMISSION),
        str(fill.SLIPPAGE),
        fill.COMMISSION_MIN,
        fill.BUY_PCT,
        fill.SELL_PCT,
        fill.LOT,
        INITIAL_CASH,
    )
    if (
        len(entries) != 35
        or [e["symbol"] for e in entries] != prior["symbols"]
        or prior["data_sha256"] != ref["symbols"]
        or prior["calendar_sha256"] != ref["calendar_sha256"]
        or terms != ("0.0001", "0.00015", 5, 1, 5, 100, 100000)
    ):
        raise ValueError("ETF universe or execution terms changed")
    sources = (
        "scripts/run_etf_ten.py",
        "src/qtrade/strategies/etf_ten.py",
        "src/qtrade/backtest/etf_ten.py",
        "src/qtrade/backtest/etf_intraday_momentum.py",
        "src/qtrade/backtest/etf_bos.py",
        "src/qtrade/backtest/etf_bos_participation.py",
        "src/qtrade/backtest/etf_momentum_stats.py",
        "src/qtrade/execution/etf_participation.py",
        "src/qtrade/data/research_etf_flow.py",
        "src/qtrade/data/research_etf_prefix.py",
    )
    protocol = {
        "plan": checked(PLAN, PIN).decode(),
        "plan_sha256": PIN,
        "historical_only": True,
        "blind": False,
        "input_sha256": ref["symbols"],
        "classification_sha256": CLASSIFICATION,
        "symbols": prior["symbols"],
        "groups": prior["groups"],
        "calendar_sha256": ref["calendar_sha256"],
        "costs": ref["costs"],
        "source_sha256": {s: sha256((ROOT / s).read_bytes()).hexdigest() for s in sources},
    }
    out.mkdir(parents=True, exist_ok=False)
    _write_new(out / "protocol.json", protocol)
    candidates = list(NAMES)
    stages = {}
    for window in WINDOWS:
        try:
            result = stage(out, entries, calendar, prior["groups"], window, candidates)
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
