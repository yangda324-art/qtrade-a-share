"""Frozen offline study of high timing, downside volume and asymmetric market beta."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from scripts.study_batch_swing import (
    FILES,
    ROOT,
    _write_new,
    accounts,
    archive,
    checked,
    fingerprint,
    limits,
    load_panel,
    usage,
)

PIN = "3ba371ced7b3aa095dbc7833bff96484c1873e3a6d4406fc10d2026fd9f67649"


def gated_accounts(out: Path, stats: dict, plans: dict, inputs: tuple) -> dict:
    from qtrade.backtest.signal_alpha import admitted_plans

    eligible = admitted_plans(stats, plans)
    if not eligible:
        return dict(replayed=False, keep=[], reason="prediction_gate")
    import numpy as np

    from qtrade.backtest.low_vol_robustness import matched_path
    from qtrade.backtest.swing_study import verify
    from scripts.study_low_vol_robustness import ledger_at

    caps, tape, events, endings, calendar = inputs
    actions = verify(events, calendar)
    results = accounts(out, eligible, tape, events, endings, calendar)
    keep = []
    for key in eligible["2023"]:
        for year in eligible:
            obj = results[year][key]
            obj["passed"] = False
            if "invalid" in obj:
                continue
            ledger = ledger_at(out, year + "_" + key, obj, eligible[year][key])
            path = matched_path(ledger, caps, tape, actions, endings)
            net = float(np.prod([1 + p["strategy"] for p in path]) - 1)
            if [p["date"] for p in path] != [
                d for d in calendar if d[:4] == year
            ] or not np.isclose(net, obj["return"], rtol=0, atol=1e-10):
                raise ValueError("Unreconciled account path")
            nav = np.cumprod([1.0, *(1 + p["benchmark"] for p in path)])
            bench = float(nav[-1] - 1)
            dd = float(np.max(1 - nav / np.maximum.accumulate(nav)))
            obj.update(
                matched_gross=bench,
                matched_drawdown=dd,
                excess=net - bench,
                passed=net > max(0.0, bench) and obj["drawdown"] <= dd,
            )
        if all(results[y][key]["passed"] for y in eligible):
            keep.append(key)
    return dict(replayed=True, accounts=results, keep=keep)


def run(out: Path) -> None:
    limits()
    started = time.monotonic()
    from qtrade.backtest.signal_alpha import diagnostics, factor_panel
    from qtrade.data.research_smc_inputs import SOURCES
    from scripts.study_low_vol_robustness import MARKET
    from scripts.study_size_diversification import PINS

    checked(ROOT / "research/ashare_signals_v1/PLAN.md", PIN)
    files = FILES + [
        "scripts/study_signal_alpha.py",
        "src/qtrade/backtest/signal_alpha.py",
        "src/qtrade/strategies/research_signal_alpha.py",
        "src/qtrade/strategies/research_volatility.py",
        "src/qtrade/backtest/volatility_alpha.py",
        "src/qtrade/backtest/turnover_alpha.py",
        "src/qtrade/backtest/monthly_selection.py",
        "src/qtrade/backtest/low_vol_robustness.py",
    ]
    out.mkdir(parents=True, exist_ok=False)
    _write_new(
        out / "protocol.json",
        dict(
            historical_only=True,
            blind=False,
            cutoff="2024-12-31",
            plan=PIN,
            market=MARKET,
            panel=PINS["snapshots.json.gz"],
            code=fingerprint(files),
        ),
    )
    inputs = load_panel()
    series = json.loads(checked(ROOT / SOURCES["benchmarks"], MARKET))["series"]["sh000300"]
    market = {r["date"]: float(r["close"]) for r in series}
    if len(series) != len(market) or len(series) != 1212:
        raise ValueError("Incomplete or duplicated market data")
    records, plans = factor_panel(*inputs, market)
    stats = diagnostics(records)
    _write_new(
        out / "forecasts.json",
        dict(prediction=stats, plans=plans, sha256=archive(out / "periods.json.gz", records)),
    )
    print("Locked predictions", stats["gates"], usage(started), flush=True)
    result = gated_accounts(out, stats, plans, inputs)
    result["usage"] = usage(started)
    _write_new(out / "summary.json", result)
    print("Accounts replayed:", result["replayed"], result["usage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
