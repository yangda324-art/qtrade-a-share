"""Reconcile the original accounts, then test disjoint cohorts, offline and serially."""

from __future__ import annotations

import argparse
import gzip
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
from scripts.study_volatility_alpha import MARKET, PIN, PLAN, SOURCES

BASE = ROOT / "data/research/ashare_volatility_v1"
LOCK = "37a699a33e5dcf6ba70d1abacb012dbde540af5cf2bc544aae7a782e78ea40f7"
INPUTS = {
    "protocol.json": "17e0f12e2b133fb6968bc42a14f1bb1fb41fb39a17cfc7f6b0fa31b5930245e5",
    "forecasts.json": "5e0239dc7dd6c928bafb88b1e860581963b64f3496c8f248dbb24fbea75efafa",
    "summary.json": "5bbcd8454088aa598505060e9504572f6300b202d9f59a1114ddf001f52bb94f",
}
YEARS = ("2023", "2024")


def ledger_at(folder: Path, name: str, metrics: dict, fixed: dict) -> dict:
    if "invalid" in metrics or not metrics["reverse_matched"]:
        raise ValueError(f"Unsettled factor account: {name}")
    data = checked(folder / (name + ".json.gz"), metrics["ledger_sha256"])
    ledger = json.loads(gzip.decompress(data))["ledger"]
    if ledger["schedule"] != fixed:
        raise ValueError("Different ledger schedule")
    return ledger


def run(out: Path) -> None:
    limits()
    start = time.monotonic()
    import numpy as np

    from qtrade.backtest.low_vol_robustness import (
        ARM,
        CONTROLS,
        benchmark_stats,
        matched_path,
        paired_blocks,
        random_schedule,
        signal_schedule,
    )
    from qtrade.backtest.swing_study import verify
    from qtrade.data.research_smc_inputs import SOURCES as DATA
    from scripts.collect_size_transfer import BASE as COHORT
    from scripts.collect_size_transfer import LOCK as MEMBERS

    checked(ROOT / "research/ashare_low_vol_robustness_v1/PLAN.md", LOCK)
    checked(PLAN, PIN)
    prior = {n: json.loads(checked(BASE / n, h)) for n, h in INPUTS.items()}
    protocol = prior["protocol.json"]
    if protocol["code"] != fingerprint(SOURCES) or protocol["plan"] != PIN:
        raise ValueError("Changed historical model")
    ref = prior["forecasts.json"]["plans"]
    previous = prior["summary.json"]["accounts"]
    cohort = json.loads(checked(COHORT / "cohort.json", MEMBERS))
    first, extra = (set(cohort[k]) for k in ("excluded_codes", "collection_order"))
    if len(first) != 100 or len(extra) != 100 or first & extra:
        raise ValueError("Two disjoint historical pools required")
    out.mkdir(parents=True, exist_ok=False)
    _write_new(
        out / "protocol.json",
        dict(
            plan=LOCK,
            previous=INPUTS,
            cohort=MEMBERS,
            historical_only=True,
            blind=False,
            code=fingerprint(
                [
                    *SOURCES,
                    "src/qtrade/backtest/low_vol_robustness.py",
                    "scripts/study_low_vol_robustness.py",
                ]
            ),
        ),
    )
    caps, tape, events, endings, calendar = load_panel()
    index = json.loads(checked(ROOT / DATA["benchmarks"], MARKET))["series"]["sh000300"]
    market = {r["date"]: float(r["close"]) for r in index}
    if (
        list(market) != calendar
        or len(index) != len(calendar)
        or any(not set(v) <= first | extra for v in caps.values())
    ):
        raise ValueError("Changed population or index")
    actions = verify(events, calendar)
    terms = defaultdict(list)
    for e in events:
        terms[e["code"]].append(e)
    results = {}
    for pool, names in (("combined", first | extra), ("original", first), ("expanded", extra)):
        folder = out / pool
        folder.mkdir()
        full = pool == "combined"
        eligible = {d: {c: v for c, v in snap.items() if c in names} for d, snap in caps.items()}
        plans, fixed, periods = {}, {}, {}
        for y in YEARS:
            fixed[y], periods[y] = signal_schedule(
                eligible, tape, terms, actions, endings, calendar, market, ref[y][ARM], full=full
            )
            plans[y] = {} if full else {ARM: fixed[y]}
            for key in CONTROLS:
                plans[y][key] = random_schedule(pool, key, eligible, fixed[y])
        _write_new(folder / "targets.json", dict(fixed=fixed, replays=plans, periods=periods))
        reports = accounts(folder, plans, tape, events, endings, calendar)
        paths, details = {}, {}
        for y in YEARS:
            if full:
                reports[y][ARM] = previous[y][ARM]
            a = reports[y][ARM]
            ledger = ledger_at(BASE if full else folder, y + "_" + ARM, a, fixed[y])
            paths[y] = matched_path(ledger, eligible, tape, actions, endings)
            if [p["date"] for p in paths[y]] != [d for d in calendar if d[:4] == y]:
                raise ValueError("Incomplete NAV path")
            details[y] = benchmark_stats(paths[y], a, {k: reports[y][k] for k in CONTROLS})
            for f in ("partial", "eligible", "lift"):
                details[y][f] = float(np.mean([v[f] for v in periods[y].values()]))
        results[pool] = dict(
            annual=details,
            paths_sha256=archive(folder / "paths.json.gz", paths),
            passed=all(v["passed"] for v in details.values()),
        )
        if full:
            results[pool]["inference"] = paired_blocks(paths)
        _write_new(folder / "summary.json", dict(accounts=reports, matched=results[pool]))
        print(pool, "matched", results[pool]["passed"], usage(start), flush=True)
    cross = results["original"]["passed"] and results["expanded"]["passed"]
    supported = results["combined"]["inference"]["supported"]
    checks = dict(full=results["combined"]["passed"], supported=supported, transfer=cross)
    _write_new(
        out / "summary.json",
        dict(results=results, checks=checks, robust=all(checks.values()), usage=usage(start)),
    )
    print(checks, usage(start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
