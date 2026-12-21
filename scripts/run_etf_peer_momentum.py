"""Frozen within-theme relative momentum, historical archives only."""

from __future__ import annotations

import argparse
import os
import resource
import sys
import time
from dataclasses import asdict
from datetime import date, datetime
from hashlib import sha256
from pathlib import Path

from scripts.run_etf_bos_exit_grid import WINDOWS, Window, load_inputs
from scripts.run_etf_bos_prediction import _sessions, _tape
from scripts.run_etf_bos_volume import ROOT, _no_network, _write_new
from scripts.run_etf_intraday_momentum import INVENTORY, SOURCES

PLAN = ROOT / "research/etf_peer_momentum_v1/PLAN.md"


def evaluate(
    out: Path, window: Window, entries: dict[str, dict], calendar: tuple[str, ...]
) -> dict:
    from qtrade.backtest.etf_bos import INITIAL_CASH, _reference_bands, verify_daily_bands
    from qtrade.backtest.etf_bos_participation import Basket
    from qtrade.backtest.etf_intraday_momentum import exit_reserve, replay_day
    from qtrade.backtest.etf_opening_edge import shadow_bp
    from qtrade.backtest.etf_peer_momentum import portfolios, prediction
    from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI
    from qtrade.strategies.etf_intraday_momentum import LOOKBACK
    from qtrade.strategies.etf_peer_momentum import ARMS, PEERS, opening_move, select

    first, end = window.bounds(calendar, 1)
    start = max(first, LOOKBACK)
    days = calendar[start:end]
    times = tuple(
        datetime.combine(date.fromisoformat(d), t, SHANGHAI) for d in days for t in BAR_ENDS
    )
    baskets = {arm: Basket(times) for arm in ARMS}
    idle_count = len(entries) - sum(map(len, PEERS.values()))
    for basket in baskets.values():
        basket.marks = [idle_count * INITIAL_CASH] * len(times)
    rows = []
    discrepancies = {}
    for theme, symbols in PEERS.items():
        # One theme at a time; never hold the whole universe in memory.
        data = {}
        for symbol in symbols:
            sessions = _sessions(entries[symbol], calendar[:end])[start - LOOKBACK :]
            data[symbol] = sessions
            flags = verify_daily_bands(tuple(b for session in sessions for b in session))
            if flags:
                discrepancies[symbol] = [d for d in flags if d >= days[0]]
        cash = {arm: dict.fromkeys(symbols, INITIAL_CASH) for arm in ARMS}
        for offset, day in enumerate(days):
            i = offset + LOOKBACK
            moves = {s: opening_move(data[s][i][:6]) for s in symbols}
            picks = select(moves)
            labels = {}
            for symbol in symbols:
                history = data[symbol][offset:i]
                bars = data[symbol][i]
                band = _reference_bands(history[-1][-2:])[0]
                ceiling = exit_reserve([s[-2].volume + s[-1].volume for s in history])
                for arm, basket in baskets.items():
                    active = symbol in picks[arm]
                    ledger = replay_day(bars, band, cash[arm][symbol], ceiling, active=active)
                    if len(ledger.trades) + sum(ledger.skips.values()) != int(active):
                        raise ValueError("Missed or extra order")
                    cash[arm][symbol] = ledger.cash
                    basket.add(symbol, offset * len(BAR_ENDS), bars, ledger)
                labels[symbol] = shadow_bp(bars, band, ceiling)
            rows.append({"theme": theme, "day": day, "moves": moves, **picks, "gross_bp": labels})
    result = portfolios(baskets, days, len(entries))
    for arm, basket in baskets.items():
        account = result["accounts"][arm]
        if account["signals"] != sum(len(row[arm]) for row in rows):
            raise ValueError("Order count differs from morning selections")
        account["tape"] = _tape(out, window.name + "_" + arm, basket.trades)
    return {
        "days": len(days),
        "panel": _tape(out, window.name + "_panel", rows),
        "band_discrepancies": discrepancies,
        "prediction": prediction(rows, days),
        **result,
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
    resource.setrlimit(resource.RLIMIT_CPU, (90, 90))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024**2, 16 * 1024**2))
    sys.addaudithook(_no_network)
    started = time.monotonic()

    from qtrade.backtest.etf_bos import INITIAL_CASH
    from qtrade.backtest.etf_peer_momentum import decision
    from qtrade.execution.etf_participation import BUY_PCT, COMMISSION, SELL_PCT, SLIPPAGE
    from qtrade.execution.research_etf_fills import COMMISSION_MIN, LOT
    from qtrade.strategies.etf_peer_momentum import PEERS

    universe, calendar, ref = load_inputs()
    entries = {r["symbol"]: r for r in universe}
    members = {s for group in PEERS.values() for s in group}
    if (
        ref["inventory_sha256"] != INVENTORY
        or (len(calendar), len(entries)) != (213, 35)
        or not members <= entries.keys()
        or (len(PEERS["health"]), len(PEERS["tech"]), len(members)) != (9, 7, 16)
        or (INITIAL_CASH, LOT, BUY_PCT, SELL_PCT, COMMISSION_MIN) != (100000, 100, 1, 5, 5)
        or (str(COMMISSION), str(SLIPPAGE)) != ("0.0001", "0.00015")
    ):
        raise ValueError("Universe, group or execution drift")
    sources = set(SOURCES).union(
        ref["source_sha256"],
        {
            "scripts/run_etf_peer_momentum.py",
            "src/qtrade/strategies/etf_peer_momentum.py",
            "src/qtrade/backtest/etf_peer_momentum.py",
            "src/qtrade/backtest/etf_opening_edge.py",
            "src/qtrade/strategies/etf_opening_edge.py",
            "src/qtrade/backtest/metrics.py",
        },
    )
    plan = PLAN.read_bytes()
    out.mkdir(parents=True, exist_ok=False)
    protocol = {
        "schema": "etf_peer_momentum_v1",
        "historical_only": True,
        "blind": False,
        "plan": plan.decode(),
        "plan_sha256": sha256(plan).hexdigest(),
        "windows": [asdict(w) for w in WINDOWS],
        "themes": PEERS,
        "idle": sorted(entries.keys() - members),
        "benchmarks": {r["symbol"]: r["benchmark"] for r in universe},
        "inputs": {
            k: ref[k]
            for k in (
                "inventory",
                "inventory_sha256",
                "calendar_sha256",
                "symbols",
                "costs",
                "capital",
                "price_band_proxy",
            )
        },
        "source_sha256": {s: sha256((ROOT / s).read_bytes()).hexdigest() for s in sorted(sources)},
    }
    _write_new(out / "protocol.json", protocol)
    token = sha256((out / "protocol.json").read_bytes()).hexdigest()
    results = {}
    for window in WINDOWS:
        print("Historical only:", window.name, flush=True)
        try:
            result = evaluate(out, window, entries, calendar)
            _write_new(out / (window.name + ".json"), {"protocol_sha256": token, **result})
            results[window.name] = result
        except Exception as exc:
            _write_new(out / "failure.json", {"stage": window.name, "reason": str(exc)})
            raise
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary = {
        "decision": decision(results["validation"], results["review"]),
        "protocol_sha256": token,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "peak_rss_mib": round(rss / (1024**2 if sys.platform == "darwin" else 1024), 1),
    }
    _write_new(out / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
