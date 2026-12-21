"""Check the allocation experiment, freeze historical targets, then execute six accounts."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from scripts.study_batch_swing import (
    FILES,
    FORECAST,
    PIN,
    PLAN,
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

MARKET = "32e31685c73b747e2b4ab5f7f7edd16eb21ec501504ce7f764c5a8855491747f"
SOURCES = [
    *FILES,
    "scripts/study_residual_path.py",
    "src/qtrade/strategies/research_residual_path.py",
    "src/qtrade/backtest/residual_path.py",
    "src/qtrade/backtest/turnover_alpha.py",
    "src/qtrade/backtest/monthly_selection.py",
]


def run(root: Path) -> None:
    limits()
    start = time.monotonic()
    from qtrade.backtest.residual_path import YEARS, diagnostics, factor_panel, verdict
    from qtrade.data.research_smc_inputs import SOURCES as DATA

    checked(PLAN, PIN)
    first = root / "allocation"
    previous = json.loads((first / "protocol.json").read_bytes())
    results = json.loads((first / "summary.json").read_bytes())
    if (
        previous["code"] != fingerprint(FILES)
        or previous["plan"] != PIN
        or previous["schedules_sha256"] != FORECAST
        or not results["passed"]
    ):
        raise ValueError("Allocation check required with identical execution")
    references = {}
    for year in YEARS:
        for k in ("base", "interaction"):
            key = year + "_" + k
            result = results["accounts"][year][k]
            if not result["reverse_matched"] or "invalid" in result:
                raise ValueError(f"Unverified allocation: {key}")
            checked(first / f"{key}.json.gz", result["ledger_sha256"])
            references[key] = result["ledger_sha256"]
    out = root / "study"
    out.mkdir(exist_ok=False)
    _write_new(
        out / "protocol.json",
        dict(
            plan=PIN,
            historical_only=True,
            blind=False,
            code=fingerprint(SOURCES),
            allocation=references,
            market=MARKET,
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
    print("Fixed ranks sealed", usage(start), flush=True)
    results = accounts(out, plans, tape, events, endings, calendar)
    decision = verdict(stats, results)
    _write_new(out / "summary.json", dict(accounts=results, decision=decision, usage=usage(start)))
    print(decision, usage(start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)
