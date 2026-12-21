"""Offline paired horizon study. Verify old scores and lock dates before reading returns."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

from scripts.study_batch_swing import (
    ROOT,
    _write_new,
    archive,
    checked,
    fingerprint,
    limits,
    load_panel,
    usage,
)

PLAN = "764d22348977d4cc906d6e2d3e1cec93326654833dc7189755784cf2292daa35"
DATA = ROOT / "data/research"
PRIOR = DATA / "ashare_cost_overhang_v1"
PINS = dict(
    protocol="0d89b7893c2f759ac0ec4dd7583e5d81dc89ed6892c49012eef92660e6a80bc5",
    formation="5a7eafab6377ef175d714f7d910afb8051d5b8444b701fa09ae084a02c133c5e",
    costs="aad3422aaea33cc95c12456e1514a5bbdaa20841b829eb407fa7a51613725174",
    selection="c893438afdc037c8f06fd2d3058ea48f79bfc50ab9de780236bcaf2dc41792c3",
)


def read(path: Path, pin: str) -> dict:
    return json.loads(gzip.decompress(checked(path, pin)))


def schedule(manifest: dict, calendar: list[str], factor: str) -> dict:
    from qtrade.backtest.factor_horizons import PRIMARY, YEARS

    h = PRIMARY[factor]
    plans = {}
    for year in YEARS:
        rows = manifest[year]
        plan = {
            d: r["factors"][factor]["target"]
            for d, r in sorted(rows.items())
            if h in r["nonoverlap"]
        }
        last_exit = rows[max(plan)]["exits"][str(h)]
        plan[calendar[calendar.index(last_exit) - 1]] = []
        plans[year] = plan
    return plans


def replay(out: Path, stats: dict, plans: dict, universe: dict, inputs: tuple) -> dict:
    from scripts.study_cost_overhang import gated_accounts as cost_accounts
    from scripts.study_price_delay import gated_accounts as delay_accounts

    results = {}
    for k, verdict in stats.items():
        if not verdict["passed"]:
            results[k] = dict(replayed=False, keep=False, reason="prediction_gate")
        elif k == "d1":
            results[k] = delay_accounts(out, verdict, plans[k], inputs)
        elif k == "cgo":
            results[k] = cost_accounts(out, verdict, plans[k], universe, inputs)
        else:
            raise ValueError("Unknown primary")
    return results


def run(out: Path) -> None:
    limits()
    started = time.monotonic()
    from qtrade.backtest.factor_horizons import PRIMARY, evaluate, lock, summarize
    from scripts.study_size_diversification import PINS as panel_pins

    if out.exists():
        raise FileExistsError(out)
    checked(ROOT / "research/ashare_horizons_v1/PLAN.md", PLAN)
    old = json.loads(checked(PRIOR / "protocol.json", PINS["protocol"]))
    if (
        old["cutoff"] != "2024-12-31"
        or old["historical_only"] is not True
        or old["panel"] != panel_pins["snapshots.json.gz"]
        or fingerprint(list(old["code"])) != old["code"]
    ):
        raise ValueError("Source drift")
    code = fingerprint(
        ["scripts/study_factor_horizons.py", "src/qtrade/backtest/factor_horizons.py"]
    )
    prior = read(DATA / "ashare_price_delay_v1/formation.json.gz", PINS["formation"])
    costs = read(PRIOR / "costs.json.gz", PINS["costs"])
    selection = read(PRIOR / "selection.json.gz", PINS["selection"])
    inputs = load_panel()
    caps, tape, events, endings, calendar = inputs
    samples, manifest = lock(prior, costs, selection, caps, calendar)
    del prior, costs
    plans = {k: schedule(manifest, calendar, k) for k in PRIMARY}
    out.mkdir(parents=True, exist_ok=False)
    locked = archive(out / "lock.json.gz", dict(dates=manifest, plans=plans))
    _write_new(
        out / "protocol.json",
        dict(
            plan=PLAN,
            sources=PINS,
            panel=old["panel"],
            historical_only=True,
            blind=False,
            cutoff=old["cutoff"],
            labels=old["labels"],
            code=old["code"] | code,
            lock_sha256=locked,
        ),
    )
    print("Locked", locked, {k: len(g) for k, g in samples.items()}, usage(started), flush=True)
    labels = read(DATA / "ashare_signals_v1/periods.json.gz", old["labels"])
    periods, audit = evaluate(samples, labels, tape, events, endings)
    del labels, samples
    digest = archive(out / "periods.json.gz", periods)
    stats = {k: summarize(periods, k) for k in PRIMARY}
    _write_new(
        out / "prediction.json",
        dict(factors=stats, audit=audit, periods_sha256=digest, lock_sha256=locked),
    )
    print("Passed:", {k: s["passed"] for k, s in stats.items()}, flush=True)
    result = replay(out, stats, plans, selection["universe"], inputs)
    summary = dict(results=result, usage=usage(started))
    _write_new(out / "summary.json", summary)
    print(summary["usage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
