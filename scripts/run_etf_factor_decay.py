"""Train-only exit selection followed by a locked, offline ETF decay study."""

from __future__ import annotations

import argparse
import json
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

PLAN = ROOT / "research/etf_factor_decay_v1/PLAN.md"


def evaluate(
    out: Path,
    window: Window,
    entries: dict[str, dict],
    calendar: tuple[str, ...],
    selected: str | None,
) -> dict:
    from qtrade.backtest.etf_bos import INITIAL_CASH, _reference_bands, verify_daily_bands
    from qtrade.backtest.etf_bos_participation import Basket
    from qtrade.backtest.etf_factor_decay import BUY, outcomes, reserve, schedules
    from qtrade.backtest.etf_intraday_momentum import replay_day
    from qtrade.backtest.etf_peer_momentum import portfolios, prediction
    from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI
    from qtrade.strategies.etf_intraday_momentum import LOOKBACK
    from qtrade.strategies.etf_peer_momentum import ARMS, PEERS, opening_move, select

    horizons = schedules(window.name, selected)
    training = window.name == "train"
    first, end = window.bounds(calendar, 1)
    start = max(first, LOOKBACK)
    days = calendar[start:end]
    times = tuple(
        datetime.combine(date.fromisoformat(d), t, SHANGHAI) for d in days for t in BAR_ENDS
    )
    baskets = {h: {arm: Basket(times) for arm in ARMS} for h in horizons}
    idle_cash = INITIAL_CASH * (len(entries) - sum(map(len, PEERS.values())))
    for pair in baskets.values():
        for basket in pair.values():
            basket.marks = [idle_cash] * len(times)
    panels = {h: [] for h in horizons}
    discrepancies = {}
    for theme, symbols in PEERS.items():
        data = {}
        for symbol in symbols:
            sessions = _sessions(entries[symbol], calendar[:end])[start - LOOKBACK :]
            data[symbol] = sessions
            flags = verify_daily_bands(tuple(b for session in sessions for b in session))
            if flags:
                discrepancies[symbol] = [d for d in flags if d >= days[0]]
        cash = {(h, a, s): INITIAL_CASH for h in horizons for a in ARMS for s in symbols}
        for offset, day in enumerate(days):
            i = offset + LOOKBACK
            moves = {s: opening_move(data[s][i][:BUY]) for s in symbols}
            picks = select(moves)
            common = {"day": day, "theme": theme, "moves": moves, **picks}
            for h in horizons:
                row = dict(common)
                for symbol in symbols:
                    bars = data[symbol][i]
                    history = data[symbol][offset:i]
                    band = _reference_bands(history[-1][-2:])[0]
                    ceiling = reserve(history, h, bars[0].end.date())
                    for arm, basket in baskets[h].items():
                        key = h, arm, symbol
                        active = symbol in picks[arm]
                        ledger = replay_day(
                            bars,
                            band,
                            cash[key],
                            ceiling,
                            active=active,
                            buy_index=BUY,
                            sell_index=h.sell,
                        )
                        if len(ledger.trades) + sum(ledger.skips.values()) != int(active):
                            raise ValueError("Unreconciled morning selection")
                        cash[key] = ledger.cash
                        basket.add(symbol, offset * len(BAR_ENDS), bars, ledger)
                    labels = outcomes(bars, band, ceiling, h, training=training)
                    for field, value in labels.items():
                        row.setdefault(field, {})[symbol] = value
                panels[h].append(row)

    results = {}
    for h in horizons:
        rows = panels[h]
        result = portfolios(baskets[h], days, len(entries))
        prefix = window.name + "_" + h.key
        for arm, basket in baskets[h].items():
            account = result["accounts"][arm]
            if account["signals"] != sum(len(r[arm]) for r in rows):
                raise ValueError("Signal count does not match tape")
            account["tape"] = _tape(out, prefix + "_" + arm, basket.trades)
            account["retried"] = sum(len(t["sales"]) > 1 for t in basket.trades)
            account["after_lunch_retry"] = sum(
                t["sales"][0]["end"].hour < 12 and t["exit_end"].hour >= 13 for t in basket.trades
            )
        result.update(
            stage=window.name,
            horizon=h.key,
            days=len(days),
            prediction=prediction(rows, days),
            panel=_tape(out, prefix + "_panel", rows),
            band_discrepancies=discrepancies,
        )
        for field in ("price_bp", "increment_bp") if training else ("price_bp",):
            price_panel = [{**r, "gross_bp": r[field]} for r in rows]
            result[field] = prediction(price_panel, days)
        results[h.key] = result
    return results


def read_selection(path: Path, digest: str, protocol: str) -> str:
    raw = path.read_bytes()
    lock = json.loads(raw)
    if sha256(raw).hexdigest() != digest or lock["protocol_sha256"] != protocol:
        raise ValueError("Selection changed after training")
    if sha256((path.parent / "train.json").read_bytes()).hexdigest() != lock["train_sha256"]:
        raise ValueError("Training results changed after selection")
    return lock["selected"]


def run_stages(out: Path, entries: dict, calendar: tuple[str, ...], token: str) -> dict:
    from qtrade.backtest.etf_factor_decay import choose_training
    from qtrade.backtest.etf_peer_momentum import decision

    lock = out / "selection.json"
    digest = ""
    holdouts = {}
    for window in WINDOWS:
        try:
            training = window.name == "train"
            selected = None if training else read_selection(lock, digest, token)
            print("Historical only:", window.name, selected or "seven exits", flush=True)
            results = evaluate(out, window, entries, calendar, selected)
            path = out / (window.name + ".json")
            if training:
                _write_new(path, {"protocol_sha256": token, "candidates": results})
                choice = choose_training(results)
                _write_new(
                    lock,
                    {
                        "protocol_sha256": token,
                        "train_sha256": sha256(path.read_bytes()).hexdigest(),
                        **choice,
                    },
                )
                digest = sha256(lock.read_bytes()).hexdigest()
                print("Locked", choice["selected"], digest, flush=True)
            else:
                if list(results) != [selected]:
                    raise ValueError("Unexpected evaluation outside locked horizon")
                holdouts[window.name] = results[selected]
                _write_new(
                    path,
                    {
                        "protocol_sha256": token,
                        "selection_sha256": digest,
                        **results[selected],
                    },
                )
        except Exception as exc:
            _write_new(out / "failure.json", {"stage": window.name, "reason": str(exc)})
            raise
    return {
        "selection_sha256": digest,
        "selected": read_selection(lock, digest, token),
        "decision": decision(holdouts["validation"], holdouts["review"]),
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
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024**2, 16 * 1024**2))
    sys.addaudithook(_no_network)
    started = time.monotonic()

    from qtrade.backtest.etf_bos import INITIAL_CASH
    from qtrade.backtest.etf_factor_decay import HORIZONS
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
        raise ValueError("Universe, theme or execution drift")
    sources = set(SOURCES).union(
        ref["source_sha256"],
        {
            "scripts/run_etf_factor_decay.py",
            "src/qtrade/backtest/etf_factor_decay.py",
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
        "schema": "etf_factor_decay_v1",
        "historical_only": True,
        "blind": False,
        "plan": plan.decode(),
        "plan_sha256": sha256(plan).hexdigest(),
        "windows": [asdict(w) for w in WINDOWS],
        "horizons": [asdict(h) for h in HORIZONS],
        "themes": PEERS,
        "idle": sorted(entries.keys() - members),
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
    results = run_stages(out, entries, calendar, token)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary = {
        **results,
        "protocol_sha256": token,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "peak_rss_mib": round(rss / (1024**2 if sys.platform == "darwin" else 1024), 1),
    }
    _write_new(out / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
