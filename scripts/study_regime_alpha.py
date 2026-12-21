"""Read-only historical inputs; paired account replays require the locked prediction gate."""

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

PIN = "89320132160866bf5a8da5a6d80ba8ebf75a1198d91bcb66d5c2bf67fc9b0384"


def gated_accounts(out: Path, prediction: dict, plans: dict, inputs: tuple, events: list) -> dict:
    if not prediction["prediction_pass"]:
        return dict(replayed=False, adopt=False, reason="prediction_gate")
    from qtrade.backtest.low_vol_robustness import matched_path
    from scripts.study_low_vol_robustness import ledger_at

    caps, calendar, tape, _, actions, endings, _ = inputs
    results = accounts(out, plans, tape, events, endings, calendar)
    checks = {}
    for year, models in results.items():
        for k, a in models.items():
            if "invalid" in a:
                continue
            ledger = ledger_at(out, year + "_" + k, a, plans[year][k])
            path = matched_path(ledger, caps, tape, actions, endings)
            if [r["date"] for r in path] != [d for d in calendar if d[:4] == year] or not isclose(
                prod(1 + p["strategy"] for p in path) - 1, a["return"], abs_tol=1e-10
            ):
                raise ValueError("Invalid matched account path")
            a["matched_gross"] = prod(1 + p["benchmark"] for p in path) - 1
        a, b = models["base"], models["conditional"]
        checks[year] = (
            all("invalid" not in item and item["sharpe"] is not None for item in (a, b))
            and b["return"] > max(0, a["return"])
            and b["drawdown"] <= a["drawdown"]
            and b["sharpe"] >= a["sharpe"]
        )
    return dict(
        replayed=True,
        accounts=results,
        checks=checks,
        adopt=set(checks) == {"2023", "2024"} and all(checks.values()),
    )


def run(out: Path) -> None:
    limits()
    started = time.monotonic()
    from qtrade.backtest.regime_alpha import diagnostics, stage_panel
    from qtrade.backtest.swing_study import verify
    from qtrade.backtest.turnover_alpha import YEARS
    from qtrade.data.research_smc_inputs import SOURCES
    from qtrade.strategies.research_regime import fit
    from scripts.study_low_vol_robustness import MARKET
    from scripts.study_size_diversification import PINS

    checked(ROOT / "research/ashare_regime_v1/PLAN.md", PIN)
    files = FILES + [
        "scripts/study_regime_alpha.py",
        "src/qtrade/backtest/regime_alpha.py",
        "src/qtrade/strategies/research_regime.py",
        "src/qtrade/strategies/research_turnover.py",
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
            reference=FORECAST,
            code=fingerprint(files),
        ),
    )
    caps, tape, events, endings, calendar = load_panel()
    index = json.loads(checked(ROOT / SOURCES["benchmarks"], MARKET))["series"]["sh000300"]
    if [r["date"] for r in index] != calendar or len(calendar) != 1212:
        raise ValueError("Index and historical calendar do not match")
    market = {r["date"]: float(r["close"]) for r in index}
    actions = verify(events, calendar)
    terms = defaultdict(list)
    for event in events:
        terms[event["code"]].append(event)
    inputs = (caps, calendar, tape, terms, actions, endings, market)
    train, _ = stage_panel("train", *inputs)
    model = fit(train)
    _write_new(
        out / "training.json", dict(model=model, sha256=archive(out / "training.json.gz", train))
    )
    print("Training locked", usage(started), flush=True)

    reference = json.loads(checked(PREVIOUS / "forecasts.json", FORECAST))["plans"]
    records, plans = {}, {}
    for y in YEARS:
        records[y], plans[y] = stage_panel(y, *inputs, model=model)
        if plans[y]["base"] != reference[y]["base"]:
            raise ValueError(f"Historical base targets changed: {y}")
    prediction = diagnostics(records, model)
    _write_new(
        out / "forecasts.json",
        dict(plans=plans, prediction=prediction, sha256=archive(out / "periods.json.gz", records)),
    )
    print("Locked predictions", prediction["checks"], flush=True)
    result = gated_accounts(out, prediction, plans, inputs, events)
    result["usage"] = usage(started)
    _write_new(out / "summary.json", result)
    print("Accounts replayed:", result["replayed"], result["usage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
