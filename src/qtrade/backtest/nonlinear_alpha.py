"""Date-paired historical comparison; no tuning on either review year."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from qtrade.backtest.residual_path import paired_delta
from qtrade.backtest.turnover_alpha import YEARS, _labels, evaluate_scores
from qtrade.strategies.research_nonlinear import ARMS, CANDIDATES, score
from qtrade.strategies.research_turnover import characteristics


def sections(
    stage: str, caps: dict, calendar: list[str], tape: dict, actions: dict
) -> Iterator[tuple[list[str], pd.DataFrame]]:
    train = stage == "train"
    if (
        stage not in ("train", *YEARS)
        or calendar != sorted(set(calendar))
        or calendar[-1] != "2024-12-31"
    ):
        raise ValueError("Unexpected evaluation calendar")
    if train:
        dates = sorted(d for d in caps if "2021" <= d < "2023" and d != "2022-12-26")
    else:
        dates = sorted(d for d in caps if d[:4] == stage)
    if len(dates) != (48 if train else 23):
        raise ValueError("Incomplete signal dates")
    last_exit = ""
    for d in dates:
        i = calendar.index(d)
        horizon = calendar[i : i + 12]
        if (
            i < 20
            or len(horizon) != 12
            or horizon[1] < last_exit
            or horizon[-1] > ("2022-12-30" if train else stage + "-12-31")
        ):
            raise ValueError("Unpurged or overlapping return label")
        last_exit = horizon[-1]
        days = calendar[i - 20 : i + 1]
        history = {t: tape[t] for t in days}
        raw = pd.DataFrame.from_dict(
            {c: characteristics(c, days, history, actions, caps[d][c]) for c in sorted(caps[d])},
            orient="index",
        )
        yield horizon, raw


def train_panel(
    caps: dict, calendar: list[str], tape: dict, actions: dict, terms: dict, endings: dict
) -> dict:
    train = {}
    for horizon, raw in sections("train", caps, calendar, tape, actions):
        future, _, _ = _labels(raw.index.tolist(), horizon, tape, terms, endings)
        train[horizon[0]] = (horizon[-1], raw, future)
    return train


def review(
    year: str,
    models: dict,
    caps: dict,
    calendar: list[str],
    tape: dict,
    actions: dict,
    terms: dict,
    endings: dict,
) -> tuple[dict, dict]:
    if year not in YEARS:
        raise ValueError("Not an evaluation year")
    plans = {k: {} for k in ARMS}
    records = {}
    for horizon, raw in sections(year, caps, calendar, tape, actions):
        day = horizon[0]
        scores = score(models, raw)
        for k in ARMS:
            plans[k][day] = scores[k].sort_index().nlargest(20).index.tolist()
        future, flags, count = _labels(raw.index.tolist(), horizon, tape, terms, endings)
        row = dict(
            entry=horizon[1],
            exit=horizon[-1],
            eligible=len(raw),
            pool=float(future.mean()),
            actions=count,
            flags=flags,
            returns=future.to_dict(),
        )
        for k in ARMS:
            row[k] = evaluate_scores(scores[k], future)
            row[k]["scores"] = scores[k].to_dict()
            if row[k]["target"] != plans[k][day]:
                raise ValueError("Target drift after evaluation")
        records[day] = row
    for plan in plans.values():
        plan[calendar[calendar.index(max(plan)) + 10]] = []
    return records, plans


def _summary(rows: list[dict]) -> dict:
    stats = dict(
        n=len(rows),
        observations=sum(r["eligible"] for r in rows),
        pool=float(np.mean([r["pool"] for r in rows])),
    )
    for k in ARMS:
        stats[k] = {
            f: float(np.mean([r[k][f] for r in rows])) for f in ("ic", "top", "lift", "spread")
        }
        stats[k]["groups"] = np.mean([r[k]["quintiles"] for r in rows], axis=0).tolist()
        if k != "base":
            for f in ("ic", "top"):
                stats[k]["wins_" + f] = sum(r[k][f] > r["base"][f] for r in rows)
    return stats


def diagnostics(records: dict) -> dict:
    by_year = []
    for year in YEARS:
        if len(records[year]) != 23 or any(d[:4] != year for d in records[year]):
            raise ValueError("Expected 23 paired dates per year")
        by_year.append([records[year][d] for d in sorted(records[year])])
    annual = {y: _summary(rows) for y, rows in zip(YEARS, by_year, strict=True)}
    pooled = _summary(by_year[0] + by_year[1])
    comparisons = {}
    for k in CANDIDATES:
        diffs = {
            f: paired_delta([[r[k][f] - r["base"][f] for r in rows] for rows in by_year])
            for f in ("ic", "top")
        }
        checks = dict(
            positive_each=all(s[k]["ic"] > max(0, s["base"]["ic"]) for s in annual.values()),
            size=diffs["ic"]["mean"] >= 0.005,
            precision=diffs["ic"]["ci975"][0] > 0,
            beats_base=diffs["top"]["mean"] > 0,
            beats_pool=pooled[k]["lift"] > 0,
        )
        comparisons[k] = dict(**diffs, checks=checks, passed=all(checks.values()))
    return dict(annual=annual, pooled=pooled, comparisons=comparisons)


def admitted_plans(stats: dict, plans: dict) -> dict:
    accepted = [k for k in CANDIDATES if stats["comparisons"][k]["passed"]]
    if not accepted:
        return {}
    return {y: {k: plans[y][k] for k in ("base", *accepted)} for y in YEARS}
