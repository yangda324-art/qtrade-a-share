"""Screen the fixed second catalog locally, before any account replay."""

from __future__ import annotations

import argparse
import csv
import io
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from qtrade.backtest.public_alpha_screen import deduplicate, select, validate
from qtrade.data.research_cost_basis import listed_history
from qtrade.strategies.research_broker_factors import cross_section
from qtrade.strategies.research_public_alphas import public_features
from scripts.study_factor_screen import (
    CAL,
    CAP,
    FILES,
    ROOT,
    _labels,
    _write_new,
    archive,
    checked,
    features,
    fingerprint,
    grid,
    history,
    limits,
    observations,
    replay,
    schedule,
    usage,
    write_table,
)

SOURCE = ROOT / "research/ashare_factor_screen_v2"
PLAN = "ea3350a2f5b7aeb324b1cea86c58549160f66dc86d5da22c6e231ab6f2ec6939"
CATALOG = "1b02906bbcc139b7cd86ea3526afad6eaaf031951f1e8d9b031e8613ccd24f14"
PRIOR = "3fbabb8c9b8cb4ae3bfb3f1c1ee9a6087bf985f15bba49feda5e293c19e582c1"


def catalog() -> dict:
    records = csv.DictReader(io.StringIO(checked(SOURCE / "catalog.csv", CATALOG).decode()))
    return {r["id"]: r["source"] for r in records if r["disposition"] == "compute"}


def share_panel(days: list[str]) -> dict:
    from hashlib import sha256

    from scripts.collect_size_transfer import OUT, PILOT, batches, equity_rows, get, requirements
    from scripts.run_size_portfolios import PINS, SIZE, inputs, read_batch, share_events
    from scripts.run_size_portfolios import batches as old_batches

    # Only equity archives: do not enter the old review account or load its returns.
    names, dates = inputs()
    pins = json.loads(checked(SIZE / "analysis/audit.json", PINS["size_audit"]))["raw_sha256"]
    equity = {}
    for i, cs in enumerate(old_batches(names)):
        key = f"shares/batch_{i:02}"
        data = read_batch(SIZE / key, cs, dates, True)
        if sha256(data).hexdigest() != pins[key]:
            raise ValueError("Changed share archive")
        equity.update(share_events(data, cs, dates))
    needs = requirements()
    equity.update(equity_rows(get(OUT / "equity", "pilot"), PILOT))
    for key, batch in batches([c for c in needs if needs[c] and c not in PILOT], 3):
        equity.update(equity_rows(get(OUT / "equity", key), batch))
    if len(equity) != 198 or days[-1] != "2022-12-30":
        raise ValueError("Expected fixed development history")
    return {
        c: dict(
            zip(
                days,
                listed_history(
                    days,
                    [e for e in records if e["notice"] <= days[-1] and e["effective"] <= days[-1]],
                    days[-1],
                ),
                strict=True,
            )
        )
        for c, records in equity.items()
    }


def form(
    year: str,
    days: list,
    caps: dict,
    tape: dict,
    actions: dict,
    shares: dict,
    sources: dict,
    locked: dict | None = None,
) -> tuple[dict, dict]:
    if (year == "2021") != (locked is None):
        raise ValueError("Cannot evaluate an unlocked list")
    panels, previous = {}, {}
    for t in grid(days, caps, year)[:-1:2]:
        i = days.index(t)
        window = days[i - 240 : i + 1]
        if locked is None:
            previous[t] = features(window, caps[t], tape, actions)
            names = list(previous[t].index)
        else:
            names = list(cross_section(window, caps[t], tape, actions)[0].index)
        x = public_features(window, names, caps[t], tape, actions, shares)
        if set(x) != set(sources):
            raise ValueError("Catalog mismatch")
        panels[t] = x[list(sources if locked is None else locked)]
    return panels, previous


def measure(
    panels: dict, keys: list, days: list, caps: dict, tape: dict, terms: dict, endings: dict
) -> dict:
    result = {}
    for t, x in panels.items():
        i = days.index(t)
        horizon = days[i : i + 22]
        if len(horizon) != 22 or horizon[-1][:4] != t[:4]:
            raise ValueError("Annual endpoint crossed")
        future, _, _ = _labels(list(x.index), horizon, tape, terms, endings)
        result[t] = observations(x[keys], future, caps[t])
    return result


def run(out: Path) -> None:
    limits()
    start = time.monotonic()
    checked(SOURCE / "PLAN.md", PLAN)
    sources = catalog()
    out.mkdir(parents=True, exist_ok=False)
    files = FILES + [
        "scripts/study_public_alphas.py",
        "src/qtrade/strategies/research_public_alphas.py",
        "src/qtrade/backtest/public_alpha_screen.py",
        "src/qtrade/data/research_cost_basis.py",
    ]
    _write_new(
        out / "protocol.json",
        dict(
            plan=PLAN,
            catalog=CATALOG,
            prior=PRIOR,
            calendar=CAL,
            caps=CAP,
            code=fingerprint(files),
            blind=False,
        ),
    )
    days, caps, _ = schedule()
    tape, events, actions, endings, _, _ = history(days)
    shares = share_panel(days)
    terms = defaultdict(list)
    for e in events:
        terms[e["code"]].append(e)
    panels, stats, hashes = {}, {}, {}
    args = days, caps, tape, actions, shares, sources
    labels = days, caps, tape, terms, endings
    panels["2021"], old = form("2021", *args)
    decisions, corr = deduplicate(panels["2021"], old)
    del old
    _write_new(out / "dedup.json", decisions)
    eligible = [k for k, v in decisions.items() if v["status"] == "test"]
    print("deduplicated", len(eligible), usage(start), flush=True)
    stats["2021"] = measure(panels["2021"], eligible, *labels)
    training, chosen = select(decisions, corr, stats["2021"], sources)
    hashes["training"] = archive(
        out / "training.json.gz", dict(rows=stats["2021"], summary=training)
    )
    _write_new(out / "lock.json", dict(factors=chosen, training=hashes["training"], plan=PLAN))
    locked = json.loads((out / "lock.json").read_bytes())["factors"]
    print("2021 lock", locked, usage(start), flush=True)
    validation = {}
    if locked:
        panels["2022"], _ = form("2022", *args, locked=locked)
        stats["2022"] = measure(panels["2022"], list(locked), *labels)
        prior = json.loads(
            checked(ROOT / "data/research/ashare_factor_screen_v1/summary.json", PRIOR)
        )
        validation = validate(locked, stats["2022"], prior["validation"])
        hashes["replication"] = archive(
            out / "replication.json.gz", dict(rows=stats["2022"], summary=validation)
        )
    approved = {k: locked[k] for k, r in validation.items() if r["passed"]}
    _write_new(out / "approved.json", dict(factors=approved, validation=validation))
    write_table(out / "screen.csv", training, validation)
    print("2022 passed", approved, usage(start), flush=True)
    accounts = {}
    for k, sign in approved.items():
        obj = replay(
            k, sign, panels, stats, days, caps, tape, events, actions, endings, out, hashes
        )
        obj["retain"] = bool(
            obj.get("combined", {}).get("candidate") and validation[k]["across_rounds"]
        )
        accounts[k] = obj
        print(k, obj.get("invalid", "settled"), flush=True)
    counts = {y: sum(map(len, p.values())) for y, p in panels.items()}
    tally = Counter(v["status"].split(":")[0] for v in training.values())
    _write_new(
        out / "summary.json",
        dict(
            training=training,
            selected=locked,
            validation=validation,
            accounts=accounts,
            observations=counts,
            sha256=hashes,
            tally=dict(tally),
            usage=usage(start),
        ),
    )
    print(tally, usage(start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
