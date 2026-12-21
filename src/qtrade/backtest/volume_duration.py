"""Development diagnostics for duration of unusually high share volume."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from qtrade.backtest.turnover_alpha import evaluate_scores, paired_interval
from qtrade.backtest.volume_stability import YEARS
from qtrade.strategies.research_volatility import remove_controls
from qtrade.strategies.research_volume_duration import FULL, LEVEL


def check_sample(locked: dict) -> None:
    counts = Counter()
    names = 0
    for item in locked.values():
        x = pd.DataFrame(**item["panel"])
        names += len(item["universe"])
        if len(x) < 60 or not x.index.is_unique or not x.index.isin(item["universe"]).all():
            raise ValueError("Event membership changed")
        counts.update(x.duration)
    if (len(locked), names, sum(counts.values()), counts[1], counts[2], counts[5]) != (
        47,
        8212,
        4857,
        2455,
        934,
        739,
    ):
        raise ValueError("Incorrect development coverage")


def date_metrics(item: dict, future: pd.Series) -> dict:
    if (
        list(future.index) != item["universe"]
        or not future.index.is_unique
        or not np.isfinite(future).all()
    ):
        raise ValueError("Incomplete or reordered label")
    x = pd.DataFrame(**item["panel"])
    y = future.loc[x.index]
    ranks = (-x.duration).rank()
    results = dict(
        pool=float(future.mean()),
        event_mean=float(y.mean()),
        n=len(x),
        raw_ic=float(ranks.corr(y.rank())),
    )
    for key, cols in (("level", LEVEL), ("partial", FULL)):
        controls = x[list(cols)].rank()
        residual = remove_controls(ranks, controls)
        label = remove_controls(y.rank(), controls)
        results[key] = float(residual.corr(label))
        if key == "partial":
            if not np.allclose(residual, x.score, atol=1e-10, rtol=0):
                raise ValueError("Score changed after lock")
            results["retained"] = float(residual.var() / ranks.var())
    for name, mask in (
        ("short", x.duration == 1),
        ("middle", x.duration == 2),
        ("long", x.duration >= 3),
    ):
        if not mask.any():
            raise ValueError("Missing duration group")
        results[name] = float(y[mask].mean())
        results[name + "_n"] = int(mask.sum())
    results["gap"] = results["short"] - results["long"]
    if not np.isfinite(list(results.values())).all():
        raise ValueError("Invalid date statistics")
    selection = evaluate_scores(x.score, y)
    if selection["target"] != item["target"]:
        raise ValueError("Top 20 changed after lock")
    return results | selection


def evaluate(locked: dict, labels: dict, horizons: dict) -> dict:
    if not set(locked) == set(labels) == set(horizons):
        raise ValueError("Inconsistent dates")
    records = {}
    for t, h in horizons.items():
        old = labels[t]
        if (h[1], h[-1]) != (old["entry"], old["exit"]):
            raise ValueError("Return horizon changed")
        records[t] = date_metrics(locked[t], pd.Series(old["future"], dtype=float))
    return records


def summarize(records: dict) -> dict:
    groups = [[records[d] for d in sorted(records) if d.startswith(y)] for y in YEARS]
    if len(records) != 47 or list(map(len, groups)) != [24, 23]:
        raise ValueError("Unexpected annual counts")
    keys = (
        "raw_ic",
        "level",
        "partial",
        "retained",
        "short",
        "middle",
        "long",
        "gap",
        "pool",
        "event_mean",
        "ic",
        "top",
        "lift",
    )
    annual = {
        y: {k: float(np.mean([row[k] for row in rows])) for k in keys}
        for y, rows in zip(YEARS, groups, strict=True)
    }
    pooled = {k: float(np.mean([a[k] for a in annual.values()])) for k in keys}
    ci = {
        k: paired_interval(*[[row[k] for row in rows] for rows in groups])["ci95"]
        for k in ("partial", "gap", "lift", "level")
    }
    checks = {
        k + "_annual": all(a[k] > 0 for a in annual.values())
        for k in ("partial", "gap", "ic", "lift")
    }
    checks.update(
        floor=pooled["partial"] >= 0.01,
        partial_interval=ci["partial"][0] > 0,
        gap_interval=ci["gap"][0] > 0,
    )
    return dict(
        passed=all(checks.values()),
        checks=checks,
        annual=annual,
        pooled=pooled,
        ci95=ci,
        positive={k: sum(r[k] > 0 for r in records.values()) for k in ci},
        counts={k: sum(r[k + "_n"] for r in records.values()) for k in ("short", "middle", "long")},
    )
