"""Offline, immutable train and review artifacts for the high-recency volume study."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from collections import defaultdict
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

PIN = "e7f2c518360e2cee90592cca09ed52f0a7ce9577df5dbaa77d00051125e3ed79"
PRIOR = "abbd841a0c2f7af2820f307e945178914a4653cfffd43ff8d3db7740c9189773"


def gated_accounts(out: Path, stats: dict, plans: dict, inputs: tuple) -> dict:
    from qtrade.backtest.peak_volume import admitted_plans

    schedules = admitted_plans(stats, plans)
    if not schedules:
        return dict(replayed=False, keep=[], reason="prediction_gate")
    from math import isclose, prod

    from qtrade.backtest.low_vol_robustness import matched_path
    from qtrade.backtest.swing_study import verify
    from scripts.study_low_vol_robustness import ledger_at

    caps, tape, events, endings, calendar = inputs
    actions = verify(events, calendar)
    results = accounts(out, schedules, tape, events, endings, calendar)
    checks = {}
    for year, arms in results.items():
        for k, a in arms.items():
            if "invalid" in a:
                continue
            ledger = ledger_at(out, year + "_" + k, a, schedules[year][k])
            path = matched_path(ledger, caps, tape, actions, endings)
            if [p["date"] for p in path] != [d for d in calendar if d[:4] == year] or not isclose(
                prod(1 + p["strategy"] for p in path) - 1, a["return"], abs_tol=1e-10
            ):
                raise ValueError("Benchmark path mismatch")
            a["matched_gross"] = prod(1 + p["benchmark"] for p in path) - 1
        for k, refs in (("add", ["base"]), ("interaction", ["base", "add"])):
            if not stats[k]:
                continue
            b = arms[k]
            checks.setdefault(k, {})[year] = (
                all("invalid" not in arms[j] and arms[j]["sharpe"] is not None for j in [k, *refs])
                and b["return"] > max(0, b["matched_gross"])
                and all(
                    b["return"] > arms[j]["return"]
                    and b["drawdown"] <= arms[j]["drawdown"]
                    and b["sharpe"] >= arms[j]["sharpe"]
                    for j in refs
                )
            )
    keep = [k for k, v in checks.items() if set(v) == set(schedules) and all(v.values())]
    return dict(replayed=True, accounts=results, checks=checks, keep=keep)


def run(out: Path) -> None:
    limits()
    started = time.monotonic()
    from qtrade.backtest.peak_volume import diagnostics, stage_panel
    from qtrade.backtest.swing_study import verify
    from qtrade.backtest.turnover_alpha import YEARS
    from qtrade.data.research_smc_inputs import SOURCES
    from qtrade.strategies.research_peak_volume import COLS, fit
    from scripts.study_low_vol_robustness import MARKET
    from scripts.study_size_diversification import PINS

    checked(ROOT / "research/ashare_peak_volume_v1/PLAN.md", PIN)
    previous = json.loads(
        gzip.decompress(checked(ROOT / "data/research/ashare_signals_v1/periods.json.gz", PRIOR))
    )
    files = FILES + [
        "scripts/study_peak_volume.py",
        "src/qtrade/backtest/peak_volume.py",
        "src/qtrade/strategies/research_peak_volume.py",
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
            previous=PRIOR,
            market=MARKET,
            panel=PINS["snapshots.json.gz"],
            code=fingerprint(files),
            feature_order=COLS,
        ),
    )
    inputs = load_panel()
    caps, tape, events, endings, calendar = inputs
    index = json.loads(checked(ROOT / SOURCES["benchmarks"], MARKET))["series"]["sh000300"]
    if [row["date"] for row in index] != calendar or len(calendar) != 1212:
        raise ValueError("Unexpected market calendar")
    actions = verify(events, calendar)
    terms = defaultdict(list)
    for e in events:
        terms[e["code"]].append(e)
    panel = (
        caps,
        calendar,
        tape,
        {r["date"]: float(r["close"]) for r in index},
        actions,
        terms,
        endings,
    )
    train, _ = stage_panel("dev", previous["dev"], *panel)
    beta = fit(train)
    _write_new(
        out / "training.json", dict(beta=beta, sha256=archive(out / "training.json.gz", train))
    )
    print("Training locked", beta, usage(started), flush=True)
    records, plans = {}, {}
    for year in YEARS:
        records[year], plans[year] = stage_panel(year, previous[year], *panel, beta=beta)
    stats = diagnostics(records)
    _write_new(
        out / "forecasts.json",
        dict(prediction=stats, plans=plans, sha256=archive(out / "periods.json.gz", records)),
    )
    print("Locked predictions", stats["pairs"], usage(started), flush=True)
    result = gated_accounts(out, stats, plans, inputs)
    result["usage"] = usage(started)
    _write_new(out / "summary.json", result)
    print("Accounts replayed:", result["replayed"], result["usage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
