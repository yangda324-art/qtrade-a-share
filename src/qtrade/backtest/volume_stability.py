"""Development-only stock rank tests on disjoint ten-session gross returns."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from qtrade.backtest.turnover_alpha import _labels, evaluate_scores, paired_interval
from qtrade.strategies.research_volatility import remove_controls
from qtrade.strategies.research_volume_stability import CONTROLS, residual_score

YEARS = ("2021", "2022")


def windows(days: list[str], caps: dict) -> dict[str, list[str]]:
    if days != sorted(set(days)) or not days or days[-1] != "2022-12-30":
        raise ValueError("Invalid development boundary")
    result = {}
    last = ""
    for t in sorted(caps):
        i = days.index(t)
        h = days[i : i + 12]
        if t[:4] not in YEARS or i < 240 or len(h) != 12 or h[1] < last:
            raise ValueError("Overlapping or incomplete label")
        if h[-1][:4] != t[:4]:
            if t != "2021-12-29":
                raise ValueError("Unexpected cross-year signal")
            continue
        result[t] = h
        last = h[-1]
    if (
        Counter(t[:4] for t in result) != {"2021": 24, "2022": 23}
        or sum(len(caps[t]) for t in result) != 8212
    ):
        raise ValueError("Development sample changed")
    return result


def _partial(x: pd.DataFrame, y: pd.Series) -> float:
    controls = x[list(CONTROLS)].rank()
    return float(residual_score(x).corr(remove_controls(y.rank(), controls)))


def date_metrics(x: pd.DataFrame, y: pd.Series, original: set[str]) -> dict:
    if (
        not x.index.equals(y.index)
        or not x.index.is_unique
        or not np.isfinite(y).all()
        or not np.isfinite(x.values).all()
        or not np.allclose(x["score"], residual_score(x), rtol=0, atol=1e-9)
    ):
        raise ValueError("Unaligned or changed observation")
    ranks = x["stability"].rank()
    controls = x[list(CONTROLS)].rank()
    y_resid = remove_controls(y.rank(), controls)
    score = x["score"]
    first = x.index.isin(original)
    return dict(
        n=len(y),
        pool=float(y.mean()),
        raw_ic=float(ranks.corr(y.rank())),
        partial=float(score.corr(y_resid)),
        retained=float(score.var() / ranks.var()),
        overlap=controls.corrwith(ranks).abs().to_dict(),
        original=_partial(x.loc[first], y.loc[first]),
        expansion=_partial(x.loc[~first], y.loc[~first]),
        **evaluate_scores(score, y),
    )


def evaluate(
    locked: dict, schedule: dict, tape: dict, events: list, endings: dict, original: set[str]
) -> dict:
    if sorted(locked) != sorted(schedule):
        raise ValueError("Incomplete locked schedule")
    terms = defaultdict(list)
    for event in events:
        terms[event["code"]].append(event)
    records = {}
    for t, h in schedule.items():
        item = locked[t]
        x = pd.DataFrame(**item["panel"])
        y, flags, actions = _labels(x.index.tolist(), h, tape, terms, endings)
        metrics = date_metrics(x, y, original)
        if metrics["target"] != item["target"]:
            raise ValueError("Selection changed after lock")
        records[t] = dict(
            entry=h[1], exit=h[-1], flags=flags, actions=actions, future=y.to_dict(), **metrics
        )
    return records


def summarize(records: dict) -> dict:
    rows = [[records[t] for t in sorted(records) if t.startswith(year)] for year in YEARS]
    if list(map(len, rows)) != [24, 23] or len(records) != 47:
        raise ValueError("Need 47 development periods")
    keys = (
        "raw_ic",
        "ic",
        "partial",
        "retained",
        "pool",
        "top",
        "lift",
        "spread",
        "quintiles",
        "original",
        "expansion",
    )
    annual = {}
    for year, group in zip(YEARS, rows, strict=True):
        annual[year] = {k: np.mean([r[k] for r in group], axis=0).tolist() for k in keys}
    pooled = {k: np.mean([a[k] for a in annual.values()], axis=0).tolist() for k in keys}
    overlap = {
        k: float(np.mean([np.mean([r["overlap"][k] for r in group]) for group in rows]))
        for k in CONTROLS
    }
    intervals = {
        k: paired_interval(*[[r[k] for r in group] for group in rows])["ci95"]
        for k in ("partial", "lift")
    }
    checks = dict(
        retained=pooled["retained"] >= 0.50,
        floor=pooled["partial"] >= 0.01,
        interval=intervals["partial"][0] > 0,
        annual_partial=all(a["partial"] > 0 for a in annual.values()),
        annual_ic=all(a["ic"] > 0 for a in annual.values()),
        annual_lift=all(a["lift"] > 0 for a in annual.values()),
    )
    return dict(
        passed=all(checks.values()),
        checks=checks,
        annual=annual,
        pooled=pooled,
        ci95=intervals,
        mean_abs_overlap=overlap,
        flags=dict(sum((Counter(r["flags"]) for r in records.values()), Counter())),
        actions=sum(r["actions"] for r in records.values()),
        positive_ic=sum(r["partial"] > 0 for r in records.values()),
        positive_lift=sum(r["lift"] > 0 for r in records.values()),
    )
