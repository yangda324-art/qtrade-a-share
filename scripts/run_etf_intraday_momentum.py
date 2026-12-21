"""Offline, frozen ETF morning-to-close replication. Writes only a new run."""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import date, datetime
from hashlib import sha256
from pathlib import Path

from scripts.run_etf_bos_exit_grid import WINDOWS, Window, load_inputs
from scripts.run_etf_bos_prediction import _sessions, _tape
from scripts.run_etf_bos_volume import ROOT, _no_network, _write_new

PLAN = ROOT / "research/etf_intraday_momentum_v1/PLAN.md"
INVENTORY = "ebda6edb256bec38fc8893b5c2fbeab8a721d5edae68a595ed1d2d5983f2186d"
SOURCES = (
    "scripts/run_etf_intraday_momentum.py",
    "scripts/run_etf_bos_prediction.py",
    "scripts/run_etf_bos_exit_grid.py",
    "scripts/collect_etf_t0_cohort.py",
    "scripts/run_etf_bos_cohort.py",
    "scripts/run_etf_bos_current_costs.py",
    "src/qtrade/strategies/etf_intraday_momentum.py",
    "src/qtrade/backtest/etf_intraday_momentum.py",
    "src/qtrade/backtest/etf_momentum_stats.py",
    "src/qtrade/backtest/etf_bos_participation.py",
    "src/qtrade/execution/etf_participation.py",
    "src/qtrade/data/research_etf_flow.py",
)


def evaluate(
    out: Path, window: Window, entries: list[dict], calendar: tuple[str, ...], training: dict | None
) -> dict:
    import numpy as np

    from qtrade.backtest.etf_bos import INITIAL_CASH, _reference_bands, verify_daily_bands
    from qtrade.backtest.etf_bos_participation import Basket, UnresolvedExit
    from qtrade.backtest.etf_intraday_momentum import exit_reserve, replay_day
    from qtrade.backtest.etf_momentum_stats import daily_mean, study
    from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI
    from qtrade.strategies.etf_intraday_momentum import ARMS, LOOKBACK, Opening, change_bp, observe

    first, end = window.bounds(calendar, 1)
    start = max(first, LOOKBACK)
    days = calendar[start:end]
    times = tuple(
        datetime.combine(date.fromisoformat(d), t, SHANGHAI) for d in days for t in BAR_ENDS
    )
    baskets = {a: Basket(times) for a in ARMS}
    failed: dict[str, dict] = {}
    signals = Counter()
    observations = []
    discrepancies = {}
    for entry in entries:
        symbol = entry["symbol"]
        sessions = _sessions(entry, calendar[:end])[start - LOOKBACK :]
        if flags := verify_daily_bands(tuple(b for session in sessions for b in session)):
            discrepancies[symbol] = [d for d in flags if d >= days[0]]
        cash = dict.fromkeys(ARMS, INITIAL_CASH)
        openings = []
        volumes = []
        for i, bars in enumerate(sessions):
            current = Opening.measure(bars[:6])
            if i >= LOOKBACK:
                prev = sessions[i - 1]
                signal = observe(prev[-1].close, current, openings[-LOOKBACK:])
                band = _reference_bands(prev[-2:])[0]
                ceiling = exit_reserve(volumes[-LOOKBACK:])
                for arm, active in signal.decisions().items():
                    signals[arm] += int(active)
                    if arm in failed:
                        continue
                    try:
                        ledger = replay_day(bars, band, cash[arm], ceiling, active=active)
                    except UnresolvedExit as exc:
                        failed[arm] = {
                            "symbol": symbol,
                            "reason": str(exc),
                            "trade": exc.trade,
                            "remaining": exc.remaining,
                        }
                        continue
                    cash[arm] = ledger.cash
                    baskets[arm].add(symbol, (i - LOOKBACK) * len(BAR_ENDS), bars, ledger)
                observations.append(
                    {
                        "symbol": symbol,
                        "name": entry["name"],
                        "group": entry["group"],
                        "day": days[i - LOOKBACK],
                        **asdict(signal),
                        "tail_bp": change_bp(bars[-7].close, bars[-1].close),
                    }
                )
            openings.append(current)
            volumes.append(bars[-2].volume + bars[-1].volume)
    symbols = [e["symbol"] for e in entries]
    stats = study(observations, symbols, days, training)
    accounts = {}
    changes = {}
    for arm, basket in baskets.items():
        tape = _tape(out, window.name + "_" + arm, basket.trades)
        if arm in failed:
            accounts[arm] = {"invalid": failed[arm], "partial_tape": tape}
            continue
        if len(basket.trades) + sum(basket.skips.values()) != signals[arm]:
            raise ValueError("Missing historical orders")
        report = basket.report(len(entries))
        changes[arm] = np.diff([float(x) for _, x in report["daily_equity"]])
        buys = sum(t["entry"]["notional"] for t in basket.trades)
        accounts[arm] = {
            **report,
            "signals": signals[arm],
            "tape": tape,
            "buy_notional": buys,
            "days_traded": len({t["entry_end"].date() for t in basket.trades}),
            "net_bp_on_buys": float(10000 * report["net"] / buys) if buys else None,
            "daily_mean_net": daily_mean(changes[arm]),
        }
    delta = None
    if "joint" in changes and "momentum" in changes:
        delta = daily_mean(changes["joint"] - changes["momentum"])
    return {
        "stats": stats,
        "accounts": accounts,
        "daily_joint_minus_momentum": delta,
        "observations": _tape(out, window.name + "_panel", observations),
        "band_discrepancies": discrepancies,
    }


def decision(validation: dict, review: dict) -> dict:
    def lower_positive(metric: dict) -> bool:
        return metric["ci95"] is not None and metric["ci95"][0] > 0

    forecast = True
    execution = True
    for row in (validation, review):
        stats = row["stats"]
        forecast &= all(
            x["value"] is not None and x["value"] > 0
            for x in (stats["r2"]["extended"], stats["relative_gain"])
        )
        joint = row["accounts"]["joint"]
        base = row["accounts"]["momentum"]
        execution &= (
            "invalid" not in joint and "invalid" not in base and joint["net"] > max(0, base["net"])
        )
    return {
        "predictive_improvement": forecast and lower_positive(review["stats"]["relative_gain"]),
        "trading_improvement": execution
        and lower_positive(review["accounts"]["joint"]["daily_mean_net"])
        and lower_positive(review["daily_joint_minus_momentum"]),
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
    resource.setrlimit(resource.RLIMIT_CPU, (150, 150))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024**2, 16 * 1024**2))
    sys.addaudithook(_no_network)
    started = time.monotonic()

    from qtrade.backtest.etf_bos import INITIAL_CASH
    from qtrade.execution.etf_participation import BUY_PCT, COMMISSION, SELL_PCT, SLIPPAGE
    from qtrade.execution.research_etf_fills import COMMISSION_MIN, LOT

    entries, calendar, reference = load_inputs()
    if (
        reference["inventory_sha256"] != INVENTORY
        or len(calendar) != 213
        or INITIAL_CASH != 100000
        or (LOT, BUY_PCT, SELL_PCT) != (100, 1, 5)
        or str(COMMISSION) != reference["costs"]["commission_per_side"]
        or str(SLIPPAGE) != reference["costs"]["slippage_and_spread_charge_per_side"]
        or COMMISSION_MIN != 5
    ):
        raise ValueError("Universe, calendar, execution or cost drift")
    out.mkdir(parents=True, exist_ok=False)
    plan = PLAN.read_bytes()
    protocol = {
        "schema": "etf_intraday_momentum_v1",
        "historical_only": True,
        "blind": False,
        "plan": plan.decode(),
        "plan_sha256": sha256(plan).hexdigest(),
        "windows": [asdict(w) for w in WINDOWS],
        "inputs": {
            k: reference[k]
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
        "source_sha256": {
            s: sha256((ROOT / s).read_bytes()).hexdigest()
            for s in sorted(set(SOURCES).union(reference["source_sha256"]))
        },
    }
    _write_new(out / "protocol.json", protocol)
    token = sha256((out / "protocol.json").read_bytes()).hexdigest()
    results = {}
    model_hash = None
    for window in WINDOWS:
        print(f"Historical only: {window.name} to {window.end}", flush=True)
        try:
            training = None
            frozen = out / "fit.json"
            if window.name != "train":
                raw = frozen.read_bytes()
                if sha256(raw).hexdigest() != model_hash:
                    raise ValueError("Training coefficients changed")
                training = json.loads(raw)
            result = evaluate(out, window, entries, calendar, training)
            if window.name == "train":
                _write_new(frozen, result["stats"].pop("training"))
                model_hash = sha256(frozen.read_bytes()).hexdigest()
            _write_new(
                out / (window.name + ".json"),
                {"protocol_sha256": token, "model_sha256": model_hash, **result},
            )
            results[window.name] = result
        except Exception as exc:
            _write_new(out / "failure.json", {"stage": window.name, "reason": str(exc)})
            raise
    usage = resource.getrusage(resource.RUSAGE_SELF)
    summary = {
        "decision": decision(results["validation"], results["review"]),
        "protocol_sha256": token,
        "model_sha256": model_hash,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "peak_rss_mib": round(usage.ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024), 1),
    }
    _write_new(out / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
