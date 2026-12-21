"""Run the frozen, offline 2021 discovery and 2022 replication once."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from qtrade.backtest.batch_swing import batch_replay
from qtrade.backtest.factor_screen import discover, observations, replicate
from qtrade.backtest.low_vol_robustness import matched_path
from qtrade.backtest.turnover_alpha import _labels
from qtrade.strategies.research_factor_library import features
from scripts.study_broker_factors import (
    CAL,
    CAP,
    ROOT,
    YEARS,
    _write_new,
    archive,
    basket,
    checked,
    combined,
    fingerprint,
    grid,
    history,
    limits,
    performance,
    rights_exposed,
    schedule,
    settle_year,
    usage,
)

PLAN = "4ffd1a08799d98720c83340ea43c583f861d072186933b4951150dbc623476e1"
FILES = [
    "scripts/study_factor_screen.py",
    "src/qtrade/backtest/factor_screen.py",
    "src/qtrade/strategies/research_factor_library.py",
    "scripts/study_broker_factors.py",
    "src/qtrade/strategies/research_broker_factors.py",
    "scripts/study_margin_dev.py",
    "src/qtrade/strategies/research_signal_alpha.py",
    "src/qtrade/backtest/turnover_alpha.py",
    "src/qtrade/backtest/monthly_selection.py",
    "src/qtrade/backtest/batch_swing.py",
    "src/qtrade/backtest/low_vol_robustness.py",
    "src/qtrade/execution/historical_swing.py",
    "src/qtrade/risk/research_rules.py",
]


def stage(
    dates: list,
    days: list,
    caps: dict,
    tape: dict,
    terms: dict,
    actions: dict,
    endings: dict,
    locked: dict | None = None,
) -> tuple[dict, dict]:
    frames, stats = {}, {}
    for t in dates[:-1:2]:
        i = days.index(t)
        window = days[i - 240 : i + 1]
        horizon = days[i : i + 22]
        if len(horizon) != 22 or horizon[-1][:4] != t[:4]:
            raise ValueError("Label crosses the year boundary")
        x = features(window, caps[t], tape, actions)
        if x.shape[1] != 167:
            raise ValueError("Changed factor count")
        if locked is not None:
            x = x[list(locked)]
        frames[t] = x
        future, _, _ = _labels(list(x.index), horizon, tape, terms, endings)
        stats[t] = observations(x, future, caps[t])
    return frames, stats


def write_table(path: Path, training: dict, validation: dict) -> None:
    fields = ("min_n", "ic", "partial", "icir", "positive", "spread", "lift", "passed")
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "factor",
                "source",
                "status",
                "sign",
                "maxT_p",
                *[f"{y}_{k}" for y in YEARS for k in fields],
                "validation_p",
                "holm_p",
            ]
        )
        for k, a in training.items():
            b = validation.get(k, {})
            writer.writerow(
                [
                    k,
                    a["source"],
                    a["status"],
                    a.get("direction"),
                    a.get("max_p"),
                    *[r.get(field) for r in (a, b) for field in fields],
                    b.get("p"),
                    b.get("holm"),
                ]
            )


def replay(
    key: str,
    sign: int,
    panels: dict,
    metrics: dict,
    days: list,
    caps: dict,
    tape: dict,
    events: list,
    actions: dict,
    endings: dict,
    out: Path,
    hashes: dict,
) -> dict:
    accounts, path_all, ics = [], [], []
    for y in YEARS:
        dates = grid(days, caps, y)
        scores = {t: f[[key]].dropna() * sign for t, f in panels[y].items()}
        plan = basket(dates, scores, key)
        trading = [d for d in days if d[:4] == y]
        active = [e for e in events if e["record_date"] <= trading[-1]]
        prefix = days[: days.index(trading[-1]) + 1]
        raw, ledger = batch_replay(tape, active, endings, prefix, trading, plan)
        name = y + "_" + key
        obj = dict(stats=raw, ledger=ledger)
        if rights_exposed(ledger["journal"]):
            raw["invalid"] = "unmodeled_paid_rights"
        if "invalid" in raw:
            hashes[name] = archive(out / f"{name}.json.gz", obj)
            return dict(invalid=raw["invalid"], year=y, annual=accounts)
        a = settle_year(obj, trading, tape, set(actions))
        # The common eligible index changes at signal dates, not on retries.
        schedule20 = {t: plan[t] for t in dates[::2]}
        eligible = {t: list(x.index) for t, x in panels[y].items()}
        path = matched_path(ledger | {"schedule": schedule20}, eligible, tape, actions, endings)
        if not np.isclose(
            performance([p["strategy"] for p in path])["cumulative"],
            a["return"],
            rtol=0,
            atol=1e-10,
        ):
            raise ValueError("Inconsistent net wealth")
        a["benchmark"] = performance([p["benchmark"] for p in path])
        ic = [sign * metrics[y][t][key]["ic"] for t in dates[:-1:2]]
        a["signed_ic"] = float(np.mean(ic))
        accounts.append(a)
        ics.extend(ic)
        path_all.extend(path)
        hashes[name] = archive(out / f"{name}.json.gz", obj | dict(path=path))
    return dict(annual=accounts, combined=combined(accounts, path_all, ics))


def run(out: Path) -> None:
    limits()
    start = time.monotonic()
    checked(ROOT / "research/ashare_factor_screen_v1/PLAN.md", PLAN)
    out.mkdir(parents=True, exist_ok=False)
    _write_new(
        out / "protocol.json",
        dict(plan=PLAN, code=fingerprint(FILES), calendar=CAL, caps=CAP, blind=False),
    )
    days, caps, _ = schedule()
    tape, events, actions, endings, _, _ = history(days)
    terms = defaultdict(list)
    for e in events:
        terms[e["code"]].append(e)
    frames, metrics, hashes = {}, {}, {}
    args = (days, caps, tape, terms, actions, endings)
    frames["2021"], metrics["2021"] = stage(grid(days, caps, "2021"), *args)
    training, selected = discover(frames["2021"], metrics["2021"])
    hashes["training"] = archive(
        out / "training.json.gz", dict(rows=metrics["2021"], summary=training)
    )
    lock = out / "lock.json"
    _write_new(lock, dict(factors=selected, training=hashes["training"], plan=PLAN))
    selected = json.loads(lock.read_bytes())["factors"]
    print("2021 locked:", selected, flush=True)
    validation = {}
    if selected:
        frames["2022"], metrics["2022"] = stage(grid(days, caps, "2022"), *args, locked=selected)
        validation = replicate(selected, metrics["2022"])
        hashes["replication"] = archive(
            out / "replication.json.gz", dict(rows=metrics["2022"], summary=validation)
        )
    write_table(out / "screen.csv", training, validation)
    approved = {k: selected[k] for k, r in validation.items() if r["passed"]}
    _write_new(out / "approved.json", dict(factors=approved, replication=hashes.get("replication")))
    print("2022 eligible for cost replay:", approved, flush=True)
    accounts = {}
    for k, sign in approved.items():
        result = replay(
            k, sign, frames, metrics, days, caps, tape, events, actions, endings, out, hashes
        )
        result["retain"] = bool(
            result.get("combined", {}).get("candidate") and validation[k]["supported"]
        )
        accounts[k] = result
        print(k, result.get("invalid", "settled"), flush=True)
    counts = {y: sum(len(f) for f in frames[y].values()) for y in frames}
    _write_new(
        out / "summary.json",
        dict(
            training=training,
            selected=selected,
            validation=validation,
            accounts=accounts,
            observations=counts,
            sha256=hashes,
            usage=usage(start),
        ),
    )
    print(usage(start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
