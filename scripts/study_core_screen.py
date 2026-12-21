"""Run the locked exposure study, without trading or fetching market data."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import time
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from qtrade.backtest.core_screen import annual, evaluate, prune
from qtrade.backtest.turnover_alpha import _labels
from scripts.study_broker_factors import (
    CAL,
    CAP,
    ROOT,
    _write_new,
    checked,
    fingerprint,
    grid,
    history,
    limits,
    schedule,
    usage,
)

PLAN = "b7302d9e8532f8548130e750e4e7f823185b45dd61e24e054915377026627b31"
ATLAS = ROOT / "data/research/ashare_factor_atlas_v1/atlas.sqlite"
PIN = "2b9ceca2ad86cd153b91a0f716a061c425630c2c73f2b87a31fc7bf6e1dadad4"
FILES = [
    "scripts/study_core_screen.py",
    "src/qtrade/backtest/core_screen.py",
    "src/qtrade/backtest/factor_screen.py",
    "src/qtrade/backtest/turnover_alpha.py",
    "scripts/study_broker_factors.py",
    "scripts/study_margin_dev.py",
]
BASE = ["Price_Chg20D", "Price_Chg120D", "Volatility_60D", "Amount_Mean_20D"]


def selection(db: sqlite3.Connection, out: Path) -> list[str]:
    meta = pd.read_sql_query(
        """SELECT m.factor,m.size,f.min_coverage FROM core_members m
        JOIN factors f ON m.factor=f.factor WHERE m.is_rep=1""",
        db,
        index_col="factor",
    )
    pairs = pd.read_sql_query(
        """SELECT * FROM pairs WHERE year='2021'
        AND a IN (SELECT factor FROM core_members WHERE is_rep=1)
        AND b IN (SELECT factor FROM core_members WHERE is_rep=1)""",
        db,
    )
    names, dropped = prune(meta, pairs)
    remaining = pairs[pairs.a.isin(names) & pairs.b.isin(names)]
    if len(meta) != 163 or remaining.mean_abs_rho.max() >= 0.8:
        raise ValueError("Unresolved conflicts or unexpected universe")
    _write_new(
        out / "pruning.json",
        dict(
            names=names,
            removed=dropped,
            strongest=remaining.nlargest(1, "mean_abs_rho").to_dict("records")[0],
        ),
    )
    return names


def styles(x: pd.DataFrame, caps: dict, t: str) -> pd.DataFrame:
    if any(
        caps[c]["notice"] >= t or caps[c]["effective"] > t or caps[c]["status"] != "ok"
        for c in x.index
    ):
        raise ValueError("Invalid historical shares")
    z = pd.DataFrame(
        {k: [float(caps[c][k]) for c in x.index] for k in ("total", "float")}, index=x.index
    )
    if (z <= 0).any().any() or (x["Amount_Mean_20D"] <= 0).any():
        raise ValueError("Invalid capitalization or amount")
    z[BASE[:3]] = x[BASE[:3]]
    z["activity"] = x["Amount_Mean_20D"] / z["float"]
    return z


def stage(
    db: sqlite3.Connection, year: str, names: list[str], args: tuple
) -> tuple[dict, dict, dict]:
    days, caps, tape, terms, endings, original = args
    if year not in ("2021", "2022") or not names or (year == "2022" and len(names) > 5):
        raise ValueError("Invalid study scope")
    panels, audit, sets = {}, {}, {}
    fields = ",".join(f'"{k}"' for k in sorted(set(names + BASE)))
    for t in grid(days, caps, year)[:-1:2]:
        i = days.index(t)
        window = days[i : i + 22]
        if len(window) != 22 or window[-1][:4] != year:
            raise ValueError("Unexpected label horizon")
        x = pd.read_sql_query(
            f"SELECT code,{fields} FROM exposures WHERE day=? ORDER BY code",
            db,
            params=(t,),
            index_col="code",
        )
        controls = styles(x, caps[t], t)
        y, flags, actions = _labels(list(x.index), window, tape, terms, endings)
        panels[t] = evaluate(x[names], controls, y)
        audit[t] = dict(n=len(y), entry=window[1], exit=window[-1], actions=actions, flags=flags)
        if year == "2022":
            old = x.index.isin(original)
            sets[t] = {
                k: evaluate(x.loc[mask, names], controls.loc[mask], y[mask])
                for k, mask in (("original", old), ("expansion", ~old))
            }
    if sum(r["n"] for r in audit.values()) != {"2021": 1881, "2022": 1935}[year]:
        raise ValueError("Invalid exposure count")
    return panels, audit, sets


def write_results(out: Path, year: str, results: dict, panels: dict, audit: dict) -> None:
    _write_new(out / f"{year}.json", dict(summary=results, dates=audit, observations=panels))
    pd.DataFrame.from_dict(results, orient="index").rename_axis("factor").to_csv(
        out / f"{year}.csv", encoding="utf-8-sig", mode="x", float_format="%.10g"
    )


def run(out: Path) -> None:
    limits()
    started = time.monotonic()
    checked(ROOT / "research/ashare_core_screen_v1/PLAN.md", PLAN)
    with ATLAS.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != PIN:
            raise ValueError("Unexpected factor atlas")
    out.mkdir(parents=True, exist_ok=False)
    _write_new(
        out / "protocol.json",
        dict(plan=PLAN, atlas=PIN, calendar=CAL, caps=CAP, files=fingerprint(FILES)),
    )
    with closing(sqlite3.connect(ATLAS.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        names = selection(db, out)
        days, caps, _ = schedule()
        tape, events, _, endings, _, original = history(days)
        terms = defaultdict(list)
        for event in events:
            terms[event["code"]].append(event)
        args = days, caps, tape, terms, endings, original
        train, dates, _ = stage(db, "2021", names, args)
        summary, picks = annual(train)
        for name, row in summary.items():
            row["selected"] = name in picks
        write_results(out, "2021", summary, train, dates)
        lock = out / "lock.json"
        _write_new(lock, dict(picks=picks, training=fingerprint_local(out / "2021.json")))
        locked = json.loads(lock.read_bytes())["picks"]
        print("Locked", len(names), locked, flush=True)
        approved = []
        if locked:
            review, dates, pools = stage(db, "2022", list(locked), args)
            results, _ = annual(review, locked)
            _write_new(out / "subsets.json", pools)
            for k, r in results.items():
                for sub in ("original", "expansion"):
                    partial = [pools[t][sub][k].get("partial") for t in sorted(pools)]
                    r[sub] = None if None in partial else float(np.mean(partial) * locked[k])
                r["train_adjusted_p"] = summary[k]["adjusted_p"]
                r["approved"] = bool(
                    r["passed"]
                    and summary[k]["passed"]
                    and max(r["train_adjusted_p"], r["adjusted_p"]) <= 0.10
                )
                if r["approved"]:
                    approved.append(k)
            write_results(out, "2022", results, review, dates)
    report = dict(
        remaining=len(names),
        valid=sum("invalid" not in r for r in summary.values()),
        screened=sum(r["passed"] for r in summary.values()),
        approved=approved,
        **usage(started),
    )
    _write_new(out / "summary.json", report)
    print(report)


def fingerprint_local(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
