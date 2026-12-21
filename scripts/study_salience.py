"""Offline, one-direction stock return salience study."""

from __future__ import annotations

import argparse
import gzip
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

PLAN = "3dfc5319f7a33dce64e4fd0edc229326a6c1641480488148ecfa261caee43e34"
SOURCE = "9319418ad39862cbb7c0851f4851a75123f8cd05db5c9671d115d2d81708f37c"
LABELS = "abbd841a0c2f7af2820f307e945178914a4653cfffd43ff8d3db7740c9189773"
BASE = ROOT / "data/research/ashare_signals_v1"


def gated_accounts(out: Path, stats: dict, schedules: dict, inputs: tuple) -> dict:
    from qtrade.backtest.salience import admitted_plans

    plans = admitted_plans(stats, schedules)
    if not plans:
        return dict(replayed=False, keep=False, reason="prediction_gate")

    import numpy as np

    from qtrade.backtest.low_vol_robustness import matched_path
    from qtrade.backtest.swing_study import verify
    from scripts.study_low_vol_robustness import ledger_at

    caps, tape, events, endings, calendar = inputs
    actions = verify(events, calendar)
    results = accounts(out, plans, tape, events, endings, calendar)
    for year, plan in plans.items():
        a = results[year]["salience"]
        a["passed"] = False
        if "invalid" in a:
            continue
        ledger = ledger_at(out, year + "_salience", a, plan["salience"])
        path = matched_path(ledger, caps, tape, actions, endings)
        net = float(np.prod([1 + p["strategy"] for p in path]) - 1)
        if [p["date"] for p in path] != [d for d in calendar if d[:4] == year] or not np.isclose(
            net, a["return"], rtol=0, atol=1e-10
        ):
            raise ValueError("Unreconciled salience ledger")
        nav = np.cumprod([1.0, *(1 + p["benchmark"] for p in path)])
        bench = float(nav[-1] - 1)
        dd = float(np.max(1 - nav / np.maximum.accumulate(nav)))
        a.update(
            matched_gross=bench,
            matched_drawdown=dd,
            excess=net - bench,
            passed=net > max(0.0, bench) and a["drawdown"] <= dd,
        )
    return dict(
        replayed=True, accounts=results, keep=all(results[y]["salience"]["passed"] for y in plans)
    )


def run(out: Path) -> None:
    limits()
    started = time.monotonic()
    from qtrade.backtest.salience import diagnostics, evaluate, select
    from qtrade.data.research_smc_inputs import SOURCES
    from scripts.study_low_vol_robustness import MARKET
    from scripts.study_size_diversification import PINS

    checked(ROOT / "research/ashare_salience_v1/PLAN.md", PLAN)
    old = json.loads(checked(BASE / "protocol.json", SOURCE))
    files = FILES + [
        "scripts/study_salience.py",
        "src/qtrade/backtest/salience.py",
        "src/qtrade/strategies/research_salience.py",
        "src/qtrade/strategies/research_signal_alpha.py",
        "src/qtrade/strategies/research_volatility.py",
        "src/qtrade/backtest/turnover_alpha.py",
        "src/qtrade/backtest/monthly_selection.py",
        "src/qtrade/backtest/low_vol_robustness.py",
    ]
    code = fingerprint(files)
    if (
        old["cutoff"] != "2024-12-31"
        or old["historical_only"] is not True
        or old["panel"] != PINS["snapshots.json.gz"]
        or old["market"] != MARKET
        or any(code[k] != old["code"][k] for k in code.keys() & old["code"].keys())
    ):
        raise ValueError("Changed study inputs or implementation")
    if out.exists():
        raise FileExistsError(out)
    inputs = load_panel()
    caps, tape, events, _, calendar = inputs
    series = json.loads(checked(ROOT / SOURCES["benchmarks"], MARKET))["series"]["sh000300"]
    if [r["date"] for r in series] != calendar:
        raise ValueError("Market series mismatch")
    market = {r["date"]: float(r["close"]) for r in series}
    samples, schedules = select(caps, tape, events, calendar, market)
    out.mkdir(parents=True, exist_ok=False)
    _write_new(
        out / "protocol.json",
        dict(
            historical_only=True,
            blind=False,
            cutoff=old["cutoff"],
            plan=PLAN,
            source=SOURCE,
            labels=LABELS,
            market=MARKET,
            panel=old["panel"],
            code=code,
        ),
    )
    _write_new(out / "schedules.json", schedules)
    locked = archive(
        out / "selections.json.gz",
        {k: {d: row[-1] for d, row in rows.items()} for k, rows in samples.items()},
    )
    print("Selections locked", locked, usage(started), flush=True)
    labels = json.loads(gzip.decompress(checked(BASE / "periods.json.gz", LABELS)))
    records = evaluate(samples, labels)
    del labels, samples
    stats = diagnostics(records)
    _write_new(
        out / "prediction.json",
        dict(
            **stats,
            selections_sha256=locked,
            periods_sha256=archive(out / "periods.json.gz", records),
        ),
    )
    print("Gate", stats["checks"], stats["test"], flush=True)
    result = gated_accounts(out, stats, schedules, inputs)
    result["usage"] = usage(started)
    _write_new(out / "summary.json", result)
    print("Accounts replayed:", result["replayed"], result["usage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
