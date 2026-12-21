"""Historical paired ETF risk budgets. Both forecast checks must pass first."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from datetime import date, datetime
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from scripts.run_etf_bos_exit_grid import REVIEW, VALIDATION, Window, load_inputs
from scripts.run_etf_bos_prediction import _sessions, _tape
from scripts.run_etf_bos_volume import ROOT, _write_new
from scripts.run_etf_persistence import PLAN, checked, frozen, limits, usage

if TYPE_CHECKING:
    import numpy as np

PROTOCOL = "f64796f9ea54e2adeecf71ae00a232ce2a1f3dbe88ab2892af97b5c849f3041a"
STAGES = (VALIDATION, REVIEW)


def approved(source: Path, days: tuple[str, ...], model: dict) -> tuple[dict, dict]:
    import numpy as np

    from qtrade.backtest.etf_persistence import fraction, score

    protocol = json.loads(checked(source / "protocol.json", PROTOCOL))
    summary = json.loads((source / "summary.json").read_bytes())
    if (
        protocol["plan"] != PLAN.read_text(encoding="utf-8")
        or protocol["frozen"] != model
        or summary["protocol_sha256"] != PROTOCOL
    ):
        raise ValueError("Expected the frozen volatility study")
    for path, digest in protocol["source_sha256"].items():
        checked(ROOT / path, digest)
    schedule, hashes = {}, {}
    for window in STAGES:
        row = summary["stages"].get(window.name)
        if not row or not row["passed"]:
            raise ValueError("Both prediction windows must pass before sizing")
        hashes[window.name] = row["tape"]["sha256"]
        tape = json.loads(
            gzip.decompress(checked(source / (window.name + ".json.gz"), hashes[window.name]))
        )
        dates = days[slice(*window.bounds(days, 1))]
        if [r["day"] for r in tape] != list(dates):
            raise ValueError("Unexpected forecast dates")
        h, b, z = (np.array([r[k] for r in tape]) for k in ("h", "b", "z"))
        if h.shape != (len(dates), 35) or not score(z, h, b, dates, window.name)["passed"]:
            raise ValueError("Prediction gate failed on replay")
        schedule[window.name] = fraction(h, b)
    return schedule, hashes


def simulate_period(
    out: Path,
    entries: list[dict],
    calendar: tuple[str, ...],
    window: Window,
    static: list[float],
    dynamic: np.ndarray,
) -> dict:
    from qtrade.backtest.etf_bos import INITIAL_CASH, _reference_bands, verify_daily_bands
    from qtrade.backtest.etf_bos_participation import Basket
    from qtrade.backtest.etf_intraday_momentum import exit_reserve
    from qtrade.backtest.etf_risk_budget import ARMS, SELL, comparison, simulate, summarize
    from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI
    from qtrade.strategies.etf_intraday_momentum import LOOKBACK

    first, end = window.bounds(calendar, 1)
    days = calendar[first:end]
    times = tuple(
        datetime.combine(date.fromisoformat(d), c, SHANGHAI) for d in days for c in BAR_ENDS
    )
    baskets = {k: Basket(times) for k in ARMS}
    flags = {}
    for j, e in enumerate(entries):
        series = _sessions(e, calendar[:end])[first - LOOKBACK :]
        deviations = verify_daily_bands(tuple(b for sess in series for b in sess))
        if relevant := [d for d in deviations if d >= days[0]]:
            flags[e["symbol"]] = relevant
        cash = dict.fromkeys(ARMS, INITIAL_CASH)
        for i, bars in enumerate(series[LOOKBACK:]):
            prior = series[i : i + LOOKBACK]
            band = _reference_bands(prior[-1][-2:])[0]
            ceiling = exit_reserve([p[SELL].volume + p[SELL + 1].volume for p in prior])
            scales = {"full": 1.0, "static": static[j], "dynamic": float(dynamic[i, j])}
            for key, basket in baskets.items():
                ledger = simulate(bars, band, cash[key], ceiling, scales[key])
                cash[key] = ledger.cash
                basket.add(e["symbol"], i * len(BAR_ENDS), bars, ledger)
    accounts = {}
    for key, basket in baskets.items():
        accounts[key] = {
            **summarize(basket, len(entries)),
            "tape": _tape(out, window.name + "_" + key, basket.trades),
        }
    return {"accounts": accounts, "improvements": comparison(accounts), "band_flags": flags}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    limits()
    started = time.monotonic()
    entries, days, ref = load_inputs()
    model = frozen(entries, days, ref)
    schedule, hashes = approved(args.predictions, days, model)
    sources = (
        "scripts/run_etf_risk_budget.py",
        "src/qtrade/backtest/etf_risk_budget.py",
        "src/qtrade/backtest/metrics.py",
        "src/qtrade/execution/research_etf_fills.py",
        "src/qtrade/backtest/etf_bos.py",
    )
    protocol = {
        "schema": "etf_risk_budget_v1",
        "historical_only": True,
        "forecasts": PROTOCOL,
        "prediction_tapes": hashes,
        "source_sha256": {p: sha256((ROOT / p).read_bytes()).hexdigest() for p in sources},
        "costs": ref["costs"],
        "capital": ref["capital"],
        "plan": PLAN.read_text(encoding="utf-8"),
    }
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    _write_new(out / "protocol.json", protocol)
    results = {}
    for w in STAGES:
        try:
            results[w.name] = simulate_period(
                out, entries, days, w, model["static"], schedule[w.name]
            )
        except Exception as exc:
            _write_new(out / "failure.json", {"window": w.name, "reason": str(exc)})
            raise
        print(w.name, results[w.name]["improvements"], flush=True)
    passed = all(all(r["improvements"].values()) for r in results.values())
    run = {
        **usage(started),
        "passed": passed,
        "protocol_sha256": sha256((out / "protocol.json").read_bytes()).hexdigest(),
    }
    _write_new(out / "summary.json", {**run, "windows": results})
    print(run)


if __name__ == "__main__":
    main()
