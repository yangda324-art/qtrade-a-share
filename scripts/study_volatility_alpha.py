"""Run the locked, offline 200-stock low-risk study in a fresh directory."""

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
from scripts.study_residual_path import MARKET

PLAN = ROOT / "research/ashare_volatility_v1/PLAN.md"
PIN = "d23190eaa3624c3bc8e07d212d60b9f11fc34197225e79a731dd2162d2e5c20f"
ALLOCATION = "2b9b0b594ff3025c8ef6357805d2f4c43b036333d7b0c29e2edd9a915cbd498f"
SOURCES = [
    *FILES,
    "scripts/study_volatility_alpha.py",
    "scripts/study_size_diversification.py",
    "scripts/study_size_transfer.py",
    "src/qtrade/strategies/research_volatility.py",
    "src/qtrade/backtest/volatility_alpha.py",
    "src/qtrade/backtest/turnover_alpha.py",
    "src/qtrade/backtest/monthly_selection.py",
]


def run(out: Path) -> None:
    limits()
    start = time.monotonic()
    from qtrade.backtest.volatility_alpha import diagnostics, factor_panel, verdict
    from qtrade.data.research_smc_inputs import SOURCES as DATA

    checked(PLAN, PIN)
    prior = ROOT / "data/research/ashare_residual_path_v1/allocation"
    audit = json.loads(checked(prior / "summary.json", ALLOCATION))
    protocol = json.loads((prior / "protocol.json").read_bytes())
    if not audit["passed"] or protocol["code"] != fingerprint(FILES):
        raise ValueError("Batch allocation not verified")
    out.mkdir(parents=True, exist_ok=False)
    _write_new(
        out / "protocol.json",
        dict(
            plan=PIN,
            historical_only=True,
            blind=False,
            code=fingerprint(SOURCES),
            allocation=ALLOCATION,
            market=MARKET,
            cutoff="2024-12-31",
        ),
    )
    caps, tape, events, endings, calendar = load_panel()
    index = json.loads(checked(ROOT / DATA["benchmarks"], MARKET))["series"]["sh000300"]
    market = {r["date"]: float(r["close"]) for r in index}
    if len(market) != len(index):
        raise ValueError("Duplicate market session")
    records, plans = factor_panel(caps, tape, events, endings, calendar, market)
    stats = diagnostics(records)
    digest = archive(out / "periods.json.gz", records)
    _write_new(out / "forecasts.json", dict(prediction=stats, periods_sha256=digest, plans=plans))
    print("Six rankings frozen", usage(start), flush=True)
    results = accounts(out, plans, tape, events, endings, calendar)
    decision = verdict(stats, results)
    _write_new(out / "summary.json", dict(accounts=results, decision=decision, usage=usage(start)))
    print(decision, usage(start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
