"""Offline opening-momentum study. No live quotes or broker access."""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from dataclasses import asdict
from datetime import date, datetime
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from scripts.run_etf_bos_exit_grid import WINDOWS, Window, load_inputs
from scripts.run_etf_bos_prediction import _sessions, _tape
from scripts.run_etf_bos_volume import ROOT, _no_network, _write_new
from scripts.run_etf_intraday_momentum import INVENTORY, SOURCES

PLAN = ROOT / "research/etf_opening_edge_v1/PLAN.md"
# Original momentum: completed trades, buy notional and exact post-cost P&L.
REFERENCE = {
    "validation": (845, "47741320.93", "-17827.0583125"),
    "review": (758, "39258815.80", "-38927.5114150"),
}


def evaluate(
    out: Path, window: Window, entries: list[dict], calendar: tuple[str, ...], training: dict | None
) -> dict:
    from qtrade.backtest.etf_bos import INITIAL_CASH, _reference_bands, verify_daily_bands
    from qtrade.backtest.etf_bos_participation import Basket
    from qtrade.backtest.etf_intraday_momentum import exit_reserve, replay_day
    from qtrade.backtest.etf_opening_edge import (
        FEATURES,
        estimated_cost_bp,
        fit,
        portfolio_scores,
        predictive_scores,
        shadow_bp,
    )
    from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI
    from qtrade.strategies.etf_intraday_momentum import LOOKBACK, Opening, change_bp
    from qtrade.strategies.etf_opening_edge import ARMS, Forecast, qualifies

    if (window == WINDOWS[0]) != (training is None):
        raise ValueError("Fit only on training, freeze for both later windows")
    first, end = window.bounds(calendar, 1)
    start = max(first, LOOKBACK)
    days = calendar[start:end]
    times = tuple(
        datetime.combine(date.fromisoformat(d), t, SHANGHAI) for d in days for t in BAR_ENDS
    )
    models = {k: Forecast(**training[k]) for k in FEATURES} if training else {}
    baskets = {k: Basket(times) for k in ARMS} if training else {}
    rows = []
    discrepancies = {}
    for entry in entries:
        symbol = entry["symbol"]
        sessions = _sessions(entry, calendar[:end])[start - LOOKBACK :]
        flags = verify_daily_bands(tuple(b for session in sessions for b in session))
        discrepancies[symbol] = [d for d in flags if d >= days[0]]
        cash = dict.fromkeys(ARMS, INITIAL_CASH)
        for offset, day in enumerate(days):
            i = offset + LOOKBACK
            bars, prev = sessions[i], sessions[i - 1]
            band = _reference_bands(prev[-2:])[0]
            ceiling = exit_reserve([s[-2].volume + s[-1].volume for s in sessions[offset:i]])
            opening = Opening.measure(bars[:6])
            row = {
                "day": day,
                "symbol": symbol,
                "momentum": change_bp(prev[-1].close, opening.close),
                "opening": change_bp(opening.opened, opening.close),
            }
            for key, model in models.items():
                row[key + "_forecast"] = model.predict(row[key])
            for arm, basket in baskets.items():
                key = arm.removesuffix("_cost")
                forecast = row[key + "_forecast"]
                cost = estimated_cost_bp(bars[-7], cash[arm], ceiling)
                active = row[key] > 0 if arm == key else qualifies(row[key], forecast, cost)
                row[arm + "_estimate"] = cost
                row[arm + "_active"] = active
                ledger = replay_day(bars, band, cash[arm], ceiling, active=active)
                if len(ledger.trades) + sum(ledger.skips.values()) != int(active):
                    raise ValueError("Unreconciled signal")
                for trade in ledger.trades:
                    trade.update(forecast_bp=forecast, estimated_cost_bp=cost)
                    if arm != key:
                        trade["signal_end"] = bars[-7].end
                cash[arm] = ledger.cash
                basket.add(symbol, offset * len(BAR_ENDS), bars, ledger)
            # Always evaluate the label, even for rejected or inactive signals.
            row["gross_bp"] = shadow_bp(bars, band, ceiling)
            rows.append(row)
    result = {
        "days": len(days),
        "panel": _tape(out, window.name + "_panel", rows),
        "band_discrepancies": {s: issues for s, issues in discrepancies.items() if issues},
    }
    if training is None:
        return {**result, "training": fit(rows)}
    result["prediction"] = predictive_scores(rows, days, training)
    names = {r["symbol"]: r["name"] for r in entries}
    result.update(portfolio_scores(baskets, days, names))
    for arm, basket in baskets.items():
        result["accounts"][arm]["tape"] = _tape(out, window.name + "_" + arm, basket.trades)
    base = result["accounts"]["momentum"]
    count, buys, pnl = REFERENCE[window.name]
    if (base["tape"]["rows"], base["buy_notional"], base["net"]) != (
        count,
        Decimal(buys),
        Decimal(pnl),
    ):
        raise ValueError("Baseline failed to reproduce prior trades, turnover or net P&L")
    return result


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
    from qtrade.backtest.etf_opening_edge import decision
    from qtrade.execution.etf_participation import BUY_PCT, COMMISSION, SELL_PCT, SLIPPAGE
    from qtrade.execution.research_etf_fills import COMMISSION_MIN, LOT

    entries, calendar, ref = load_inputs()
    if (
        ref["inventory_sha256"] != INVENTORY
        or (len(calendar), len(entries)) != (213, 35)
        or (INITIAL_CASH, LOT, BUY_PCT, SELL_PCT, COMMISSION_MIN) != (100000, 100, 1, 5, 5)
        or str(COMMISSION) != ref["costs"]["commission_per_side"]
        or str(SLIPPAGE) != ref["costs"]["slippage_and_spread_charge_per_side"]
    ):
        raise ValueError("Input or execution drift")
    sources = set(SOURCES).union(
        ref["source_sha256"],
        {
            "scripts/run_etf_opening_edge.py",
            "src/qtrade/strategies/etf_opening_edge.py",
            "src/qtrade/backtest/etf_opening_edge.py",
            "src/qtrade/backtest/metrics.py",
        },
    )
    plan = PLAN.read_bytes()
    out.mkdir(parents=True, exist_ok=False)
    protocol = {
        "schema": "etf_opening_edge_v1",
        "historical_only": True,
        "blind": False,
        "plan": plan.decode(),
        "plan_sha256": sha256(plan).hexdigest(),
        "windows": [asdict(w) for w in WINDOWS],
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
    model_hash = None
    frozen = out / "fit.json"
    for window in WINDOWS:
        print("Historical only:", window.name, flush=True)
        try:
            training = None
            if window.name != "train":
                raw = frozen.read_bytes()
                if sha256(raw).hexdigest() != model_hash:
                    raise ValueError("Training model changed")
                training = json.loads(raw)
            result = evaluate(out, window, entries, calendar, training)
            if window.name == "train":
                _write_new(frozen, result.pop("training"))
                model_hash = sha256(frozen.read_bytes()).hexdigest()
            _write_new(
                out / (window.name + ".json"),
                {"protocol_sha256": token, "model_sha256": model_hash, **result},
            )
            results[window.name] = result
        except Exception as exc:
            _write_new(out / "failure.json", {"stage": window.name, "reason": str(exc)})
            raise
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary = {
        "decision": decision(results["validation"], results["review"]),
        "protocol_sha256": token,
        "model_sha256": model_hash,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "peak_rss_mib": round(rss / (1024**2 if sys.platform == "darwin" else 1024), 1),
    }
    _write_new(out / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
