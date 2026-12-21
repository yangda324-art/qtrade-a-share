"""Offline attribution of one already observed signal. No model fitting or execution."""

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

from qtrade.backtest.factor_screen import block_probabilities, holm
from qtrade.backtest.turnover_alpha import _labels
from qtrade.strategies.research_w036 import WEIGHTS, reconstruct
from scripts.study_core_screen import (
    ATLAS,
    BASE,
    CAL,
    CAP,
    PIN,
    ROOT,
    _write_new,
    checked,
    fingerprint,
    grid,
    history,
    limits,
    schedule,
    styles,
    usage,
)

PLAN = "0bdab08b5e621448ec78a2c10f5d1547c3bbb6912144dc84c84062ca4db168de"
PRIOR = {
    "2021": "cf786fb95ae21bd6d9d7925569b07ebf4e7ce7d3eaf6becfa460484a6f14acef",
    "2022": "c9b2ea0a2e2705754b15266102416175ef956d53cf766b1133ac030471d95cc4",
}
FILES = [
    "scripts/study_w036.py",
    "src/qtrade/strategies/research_w036.py",
    "src/qtrade/strategies/research_public_alphas.py",
    "src/qtrade/strategies/research_signal_alpha.py",
    "scripts/study_core_screen.py",
    "src/qtrade/backtest/factor_screen.py",
    "src/qtrade/backtest/turnover_alpha.py",
]


def partial(x: pd.Series, y: pd.Series, z: pd.DataFrame) -> float:
    if not x.index.equals(y.index) or not x.index.equals(z.index) or not x.index.is_unique:
        raise ValueError("Unaligned observations")
    design = np.column_stack((np.ones(len(x)), z.rank()))
    xy = pd.concat([x, y], axis=1).rank().to_numpy()
    if not np.isfinite(design).all() or not np.isfinite(xy).all():
        raise ValueError("Incomplete observation")
    coef, _, rank, _ = np.linalg.lstsq(design, xy, rcond=None)
    err = xy - design @ coef
    if rank != design.shape[1] or np.linalg.norm(err, axis=0).min() < 1e-9:
        raise ValueError("Unidentifiable coefficient")
    return float(np.corrcoef(err.T)[0, 1])


def attribute(parts: pd.DataFrame, controls: pd.DataFrame, y: pd.Series, prior: dict) -> list[dict]:
    if (
        list(parts) != list(WEIGHTS)
        or not parts.index.equals(y.index)
        or not parts.index.equals(controls.index)
        or controls.shape[1] != 6
    ):
        raise ValueError("Invalid design")
    # Fix the original complete-case sample even when omitting the source of a missing value.
    x = -parts.dropna()
    z = controls.loc[x.index]
    target = y.loc[x.index]
    full = partial(sum(x[k] for k in x), target, z)
    if len(x) != prior["n"] or abs(full + prior["partial"]) > 1e-10:
        raise ValueError("Previous signed IC or denominator changed")
    rows = []
    for k in x:
        rest = x.drop(columns=k)
        reduced = partial(sum(rest[j] for j in rest), target, z)
        rows.append(
            dict(
                term=k,
                n=len(x),
                full=full,
                single=partial(x[k], target, z),
                unique_ic=partial(x[k], target, pd.concat([z, rest], axis=1)),
                omitted=reduced,
                delta=full - reduced,
            )
        )
    return rows


def summarize(panel: pd.DataFrame) -> pd.DataFrame:
    if panel.day.str[:4].nunique() != 1 or set(panel.term) != set(WEIGHTS):
        raise ValueError("Expected one year and all components")
    unique = panel.pivot(index="day", columns="term", values="unique_ic").sort_index()
    probs = block_probabilities(unique.to_numpy(), simultaneous=False)
    pv = dict(zip(unique.columns, probs.tolist(), strict=True))
    adjusted = holm(pv)
    summary = panel.groupby("term")[["full", "single", "unique_ic", "omitted", "delta"]].mean()
    summary["positive"] = (unique > 0).sum()
    summary["without_best"] = (unique.sum() - unique.max()) / 10
    summary["p"] = pd.Series(pv)
    summary["holm"] = pd.Series(adjusted)
    summary["passed"] = (
        (summary.unique_ic >= 0.03)
        & (summary.positive >= 7)
        & (summary.without_best > 0)
        & (summary.delta > 0)
        & (summary.holm <= 0.10)
    )
    return summary


def run(out: Path) -> None:
    limits()
    started = time.monotonic()
    checked(ROOT / "research/ashare_w036_v1/PLAN.md", PLAN)
    with ATLAS.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != PIN:
            raise ValueError("Unexpected atlas")
    out.mkdir(exist_ok=False, parents=True)
    _write_new(
        out / "protocol.json",
        dict(plan=PLAN, prior=PRIOR, atlas=PIN, calendar=CAL, caps=CAP, files=fingerprint(FILES)),
    )
    days, caps, _ = schedule()
    tape, events, actions, endings, index, _ = history(days)
    terms = defaultdict(list)
    for e in events:
        terms[e["code"]].append(e)
    records = []
    with closing(sqlite3.connect(ATLAS.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        for year, pin in PRIOR.items():
            ref = json.loads(
                checked(ROOT / f"data/research/ashare_core_screen_v1/{year}.json", pin)
            )
            if ref["summary"]["W036"]["direction"] != -1:
                raise ValueError("Unexpected orientation")
            for t in grid(days, caps, year)[:-1:2]:
                i = days.index(t)
                if i < 240 or days[i + 21][:4] != year:
                    raise ValueError("Unexpected window")
                fields = ",".join(["W036", *BASE])
                x = pd.read_sql_query(
                    f"SELECT code,{fields} FROM exposures WHERE day=? ORDER BY code",
                    db,
                    params=(t,),
                    index_col="code",
                )
                parts = reconstruct(days[i - 240 : i + 1], x.W036, tape, actions)
                controls = styles(x, caps[t], t)
                y, _, _ = _labels(list(x.index), days[i : i + 22], tape, terms, endings)
                market = index[t] / index[days[i - 20]] - 1
                if not np.isfinite(market):
                    raise ValueError("Missing benchmark")
                for row in attribute(parts, controls, y, ref["observations"][t]["W036"]):
                    records.append(
                        dict(
                            day=t,
                            year=year,
                            market20=market,
                            state="up" if market > 0 else "non_up",
                            **row,
                        )
                    )
    panel = pd.DataFrame(records)
    summary = pd.concat({k: summarize(v) for k, v in panel.groupby("year")}, names=["year", "term"])
    states = panel.groupby(["year", "state", "term"]).agg(
        periods=("day", "size"),
        full=("full", "mean"),
        single=("single", "mean"),
        unique_ic=("unique_ic", "mean"),
        delta=("delta", "mean"),
    )
    stress = panel[(panel.year == "2022") & (~panel.day.str[:7].isin(["2022-08", "2022-09"]))]
    if stress.day.nunique() != 9:
        raise ValueError("Unexpected stress window")
    for name, df in [
        ("dates", panel),
        ("annual", summary.reset_index()),
        ("states", states.reset_index()),
    ]:
        df.to_csv(
            out / f"{name}.csv", index=False, mode="x", float_format="%.12g", encoding="utf-8-sig"
        )
    passed = summary.groupby("term").passed.all()
    report = dict(
        signal_days=panel.day.nunique(),
        observations=int(panel.drop_duplicates("day").n.sum()),
        without_aug_sep_2022=float(stress.full.mean()),
        supported=list(passed.index[passed]),
        **usage(started),
    )
    _write_new(out / "summary.json", report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
