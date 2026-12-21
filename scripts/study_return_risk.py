"""Offline study: select once in development, then compare four sealed accounts."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from scripts.study_batch_swing import (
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
from scripts.study_low_vol_robustness import BASE, INPUTS, LOCK, MARKET, YEARS, ledger_at

PIN = "7ae9c8e8ff90aab36741278d85aa58a5eb4d8cf4473e4c3a440086bd394d54ff"
PRIOR = "b3067a6e4557bdf954f3978254c37e4476e76c5b094018576e18f66ccc2e0aa8"


def run(out: Path) -> None:
    limits()
    start = time.monotonic()

    from qtrade.backtest.low_vol_robustness import matched_path
    from qtrade.backtest.return_risk import ARMS, compare, diagnostics, select, stage_panel
    from qtrade.backtest.swing_study import verify
    from qtrade.data.research_smc_inputs import SOURCES as DATA

    checked(ROOT / "research/ashare_return_risk_v1/PLAN.md", PIN)
    old = json.loads(
        checked(ROOT / "data/research/ashare_low_vol_robustness_v1/protocol.json", PRIOR)
    )
    if (
        old["plan"] != LOCK
        or old["previous"] != INPUTS
        or old["code"] != fingerprint(list(old["code"]))
    ):
        raise ValueError("Changed legacy execution or risk code")
    reference = json.loads(checked(BASE / "forecasts.json", INPUTS["forecasts.json"]))["plans"]
    files = [
        *old["code"],
        "scripts/study_return_risk.py",
        "src/qtrade/backtest/return_risk.py",
        "src/qtrade/strategies/research_return_risk.py",
        "src/qtrade/strategies/research_turnover.py",
    ]
    out.mkdir(parents=True, exist_ok=False)
    _write_new(
        out / "protocol.json",
        dict(
            historical_only=True,
            blind=False,
            cutoff="2024-12-31",
            market=MARKET,
            plan=PIN,
            prior=PRIOR,
            code=fingerprint(files),
        ),
    )
    caps, tape, events, endings, calendar = load_panel()
    index = json.loads(checked(ROOT / DATA["benchmarks"], MARKET))["series"]["sh000300"]
    market = {r["date"]: float(r["close"]) for r in index}
    if list(market) != calendar or len(index) != len(market):
        raise ValueError("Changed market series")
    actions = verify(events, calendar)
    terms = defaultdict(list)
    for e in events:
        terms[e["code"]].append(e)
    inputs = (caps, calendar, tape, terms, actions, endings, market)
    dev, _ = stage_panel("dev", *inputs)
    selection = select(dev)
    _write_new(
        out / "training.json",
        dict(**selection, training_sha256=archive(out / "training.json.gz", dev)),
    )
    print("Locked", selection, usage(start), flush=True)
    plans, records = {}, {"dev": dev}
    for year in YEARS:
        records[year], plans[year] = stage_panel(
            year, *inputs, winner=selection["winner"], reference=reference[year]["unique_total"]
        )
    stats = diagnostics(records)
    _write_new(
        out / "forecasts.json",
        dict(
            prediction=stats,
            plans=plans,
            periods_sha256=archive(out / "periods.json.gz", {y: records[y] for y in YEARS}),
        ),
    )
    results = accounts(out, plans, tape, events, endings, calendar)
    paths = {y: {} for y in YEARS}
    for year in YEARS:
        for k in ARMS:
            a = results[year][k]
            if "invalid" in a:
                continue
            ledger = ledger_at(out, year + "_" + k, a, plans[year][k])
            track = matched_path(ledger, caps, tape, actions, endings)
            if [r["date"] for r in track] != [d for d in calendar if d[:4] == year]:
                raise ValueError("Incomplete historical account")
            paths[year][k] = track
    verdict = compare(stats, results, paths)
    _write_new(
        out / "summary.json",
        dict(
            accounts=results,
            decision=verdict,
            paths_sha256=archive(out / "paths.json.gz", paths),
            usage=usage(start),
        ),
    )
    print(stats["interval"], verdict, usage(start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
