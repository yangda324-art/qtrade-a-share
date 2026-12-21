"""Offline comparison of two prespecified nonlinear methods with the original OLS."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from math import isclose, prod
from pathlib import Path

from scripts.study_batch_swing import (
    FILES,
    FORECAST,
    PREVIOUS,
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

PIN = "962181ef9e9c150399da4e5a4bbffb1b734c406789ee8eb79a686ca50407cc24"


def gated_accounts(out: Path, stats: dict, plans: dict, inputs: tuple, events: list) -> dict:
    from qtrade.backtest.nonlinear_alpha import admitted_plans

    accepted = admitted_plans(stats, plans)
    if not accepted:
        return dict(replayed=False, adopt=[], reason="prediction_gate")
    from qtrade.backtest.low_vol_robustness import matched_path
    from scripts.study_low_vol_robustness import ledger_at

    caps, calendar, tape, actions, _, endings = inputs
    results = accounts(out, accepted, tape, events, endings, calendar)
    checks = {}
    for year, models in results.items():
        for k, account in models.items():
            if "invalid" in account:
                continue
            ledger = ledger_at(out, year + "_" + k, account, accepted[year][k])
            path = matched_path(ledger, caps, tape, actions, endings)
            if [r["date"] for r in path] != [d for d in calendar if d[:4] == year] or not isclose(
                prod(1 + p["strategy"] for p in path) - 1, account["return"], abs_tol=1e-10
            ):
                raise ValueError("Invalid matched benchmark path")
            account["matched_gross"] = prod(1 + p["benchmark"] for p in path) - 1
        base = models["base"]
        for k, b in models.items():
            if k != "base":
                checks.setdefault(k, {})[year] = (
                    all("invalid" not in a and a["sharpe"] is not None for a in (base, b))
                    and b["return"] > max(0, base["return"])
                    and b["drawdown"] <= base["drawdown"]
                    and b["sharpe"] >= base["sharpe"]
                )
    return dict(
        replayed=True,
        accounts=results,
        checks=checks,
        adopt=[k for k, c in checks.items() if set(c) == set(accepted) and all(c.values())],
    )


def run(out: Path) -> None:
    limits()
    started = time.monotonic()
    import numpy as np
    import pandas as pd
    import sklearn

    from qtrade.backtest.nonlinear_alpha import diagnostics, review, train_panel
    from qtrade.backtest.swing_study import verify
    from qtrade.backtest.turnover_alpha import YEARS
    from qtrade.strategies.research_nonlinear import fit
    from scripts.study_size_diversification import PINS

    checked(ROOT / "research/ashare_nonlinear_v1/PLAN.md", PIN)
    files = FILES + [
        "scripts/study_nonlinear_alpha.py",
        "src/qtrade/backtest/nonlinear_alpha.py",
        "src/qtrade/strategies/research_nonlinear.py",
        "src/qtrade/strategies/research_turnover.py",
        "src/qtrade/strategies/research_volatility.py",
        "src/qtrade/backtest/turnover_alpha.py",
        "src/qtrade/backtest/residual_path.py",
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
            code=fingerprint(files),
            panel=PINS["snapshots.json.gz"],
            reference=FORECAST,
            versions=dict(numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__),
        ),
    )
    caps, tape, events, endings, calendar = load_panel()
    actions = verify(events, calendar)
    terms = defaultdict(list)
    for event in events:
        terms[event["code"]].append(event)
    inputs = (caps, calendar, tape, actions, terms, endings)
    models, evidence = fit(train_panel(*inputs))
    _write_new(out / "training.json", evidence)
    print("Training locked", usage(started), flush=True)
    reference = json.loads(checked(PREVIOUS / "forecasts.json", FORECAST))["plans"]
    records, plans = {}, {}
    for year in YEARS:
        records[year], plans[year] = review(year, models, *inputs)
        if plans[year]["base"] != reference[year]["base"]:
            raise ValueError("Historical OLS schedule mismatch")
    stats = diagnostics(records)
    _write_new(
        out / "forecasts.json",
        dict(plans=plans, prediction=stats, sha256=archive(out / "periods.json.gz", records)),
    )
    print("Locked predictions", stats["comparisons"], flush=True)
    result = gated_accounts(out, stats, plans, inputs, events)
    result["usage"] = usage(started)
    _write_new(out / "summary.json", result)
    print("Accounts replayed:", result["replayed"], result["usage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
