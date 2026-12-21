"""Offline price delay experiment. Lock overlap and ranks before opening labels."""

from __future__ import annotations

import argparse
import gzip
import json
import time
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

PLAN = "1d5431bb365e87498836959bfeec0ed64376548d2f10a7c163b24593118947cc"
PRIOR = "538327993eea4018fe1aeb613017e4d4083cd7c6da2745f7558496d2b92c6a0b"


def gated_accounts(out: Path, stats: dict, schedules: dict, inputs: tuple) -> dict:
    if not stats["passed"]:
        return dict(replayed=False, keep=False, reason="research_gate")
    import numpy as np

    from qtrade.backtest.low_vol_robustness import matched_path
    from qtrade.backtest.swing_study import verify
    from scripts.study_low_vol_robustness import ledger_at

    caps, tape, events, endings, calendar = inputs
    actions = verify(events, calendar)
    plans = {y: {"delay": schedules[y]} for y in ("2023", "2024")}
    results = accounts(out, plans, tape, events, endings, calendar)
    for year in plans:
        a = results[year]["delay"]
        a["passed"] = False
        if "invalid" in a:
            continue
        ledger = ledger_at(out, year + "_delay", a, schedules[year])
        path = matched_path(ledger, caps, tape, actions, endings)
        net = float(np.prod([1 + p["strategy"] for p in path]) - 1)
        if [p["date"] for p in path] != [d for d in calendar if d[:4] == year] or not np.isclose(
            net, a["return"], rtol=0, atol=1e-10
        ):
            raise ValueError("Unreconciled delay portfolio")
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
        replayed=True, accounts=results, keep=all(results[y]["delay"]["passed"] for y in plans)
    )


def run(out: Path) -> None:
    limits()
    started = time.monotonic()
    from qtrade.backtest.price_delay import assess, overlap, select
    from qtrade.data.research_smc_inputs import SOURCES
    from scripts.study_low_vol_robustness import MARKET
    from scripts.study_size_diversification import PINS

    checked(ROOT / "research/ashare_price_delay_v1/PLAN.md", PLAN)
    old = json.loads(checked(ROOT / "data/research/ashare_salience_v1/protocol.json", PRIOR))
    if (
        old["cutoff"] != "2024-12-31"
        or old["historical_only"] is not True
        or old["panel"] != PINS["snapshots.json.gz"]
        or old["market"] != MARKET
        or fingerprint(list(old["code"])) != old["code"]
    ):
        raise ValueError("Changed historical protocol or code")
    if out.exists():
        raise FileExistsError(out)
    code = fingerprint(
        [
            "scripts/study_price_delay.py",
            "src/qtrade/strategies/research_price_delay.py",
            "src/qtrade/backtest/price_delay.py",
            "scripts/study_low_vol_robustness.py",
        ]
    )
    inputs = load_panel()
    caps, tape, events, _, calendar = inputs
    series = json.loads(checked(ROOT / SOURCES["benchmarks"], MARKET))["series"]["sh000300"]
    if [r["date"] for r in series] != calendar:
        raise ValueError("Changed historical index")
    market = {r["date"]: float(r["close"]) for r in series}
    samples, schedules, audits = select(caps, tape, events, calendar, market)
    distinct = overlap(audits)
    out.mkdir(parents=True, exist_ok=False)
    _write_new(
        out / "protocol.json",
        dict(
            historical_only=True,
            blind=False,
            cutoff=old["cutoff"],
            plan=PLAN,
            previous=PRIOR,
            labels=old["labels"],
            market=MARKET,
            panel=old["panel"],
            code=old["code"] | code,
        ),
    )
    _write_new(out / "schedules.json", schedules)
    locked = archive(out / "formation.json.gz", audits)
    _write_new(out / "overlap.json", dict(**distinct, formation_sha256=locked))
    del audits
    print("Overlap locked", distinct["passed"], locked, usage(started), flush=True)
    labels = json.loads(
        gzip.decompress(
            checked(ROOT / "data/research/ashare_signals_v1/periods.json.gz", old["labels"])
        )
    )
    records, stats = assess(samples, labels, distinct)
    del labels, samples
    _write_new(
        out / "prediction.json",
        dict(
            **stats,
            formation_sha256=locked,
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
