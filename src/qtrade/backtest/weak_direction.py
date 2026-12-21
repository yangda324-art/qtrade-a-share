"""Paired, date-level group differences and incremental rank IC. No orders."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.backtest.turnover_alpha import paired_interval
from qtrade.backtest.volume_stability import YEARS
from qtrade.strategies.research_volatility import remove_controls
from qtrade.strategies.research_weak_direction import (
    CELLS,
    CORE,
    MAIN,
    WIDE,
    design,
    interaction,
)


def check_sample(locked: dict) -> None:
    if len(locked) != 47:
        raise ValueError("Incomplete development sample")
    for year, counts in zip(YEARS, ((24, 21), (23, 16)), strict=True):
        dates = [r for t, r in locked.items() if t.startswith(year)]
        if (len(dates), sum(r["thick"] for r in dates)) != counts:
            raise ValueError("Unexpected annual coverage")
    rows = list(locked.values())
    if (
        sum(len(r["universe"]) for r in rows) != 8212
        or sum(r["flat"] for r in rows) != 78
        or sum(r["flat_high"] for r in rows) != 15
        or [sum(r["counts"][c] for r in rows) for c in CELLS] != [1558, 1877, 745, 607]
        or sum(sum(r["counts"].values()) for r in rows if r["thick"]) != 4171
    ):
        raise ValueError("Historical membership changed")


def date_metrics(item: dict, future: pd.Series) -> dict:
    if (
        list(future.index) != item["universe"]
        or not future.index.is_unique
        or not np.isfinite(future).all()
    ):
        raise ValueError("Unaligned or incomplete label")
    x = pd.DataFrame(**item["panel"])
    y = future.loc[x.index]
    pool = float(future.mean())
    values = {}
    for i, name in enumerate(CELLS):
        sample = y[x.cell == i]
        if not len(sample) or len(sample) != item["counts"][name]:
            raise ValueError("Changed cell membership")
        values[name] = float(sample.mean()) - pool

    high = values["high_down"] - values["high_up"]
    normal = values["normal_down"] - values["normal_up"]
    values.update(
        high_gap=high,
        normal_gap=normal,
        difference=high - normal,
        pool=pool,
        up_effect=values["high_up"] - values["normal_up"],
        down_effect=values["high_down"] - values["normal_down"],
    )
    for key, controls in (("basic", MAIN), ("partial", CORE), ("expanded", WIDE)):
        if key == "expanded" and not item["thick"]:
            continue
        score = interaction(x, controls)
        if key != "basic":
            saved = x["score" if key == "partial" else "wide_score"]
            if not np.allclose(saved, score, atol=1e-10, rtol=0):
                raise ValueError("Locked rank score changed")
            score = saved
        residual = remove_controls(y.rank(), design(x, controls))
        values[key] = float(score.corr(residual))
    if not np.isfinite(list(values.values())).all():
        raise ValueError("Invalid date statistic")
    return values


def evaluate(locked: dict, labels: dict, horizons: dict) -> dict:
    if not set(locked) == set(horizons) == set(labels):
        raise ValueError("Changed dates")
    records = {}
    last = ""
    for t in sorted(locked):
        h, row = horizons[t], labels[t]
        if (
            len(h) != 12
            or h[0] != t
            or h != sorted(set(h))
            or h[1] < last
            or t[:4] not in YEARS
            or h[-1][:4] != t[:4]
            or (h[1], h[-1]) != (row["entry"], row["exit"])
        ):
            raise ValueError("Invalid return horizon")
        last = h[-1]
        records[t] = date_metrics(locked[t], pd.Series(row["future"], dtype=float))
    return records


def summarize(records: dict) -> dict:
    annual = [[records[t] for t in sorted(records) if t.startswith(y)] for y in YEARS]
    thick = [[r for r in group if "expanded" in r] for group in annual]
    if (
        len(records) != 47
        or list(map(len, annual)) != [24, 23]
        or list(map(len, thick)) != [21, 16]
    ):
        raise ValueError("Unexpected period counts")

    def means(groups: list[list[dict]], keys: tuple[str, ...]) -> dict:
        yearly = {
            y: {k: float(np.mean([r[k] for r in group])) for k in keys}
            for y, group in zip(YEARS, groups, strict=True)
        }
        pooled = {k: float(np.mean([v[k] for v in yearly.values()])) for k in keys}
        return {**yearly, "pooled": pooled}

    keys = (
        *CELLS,
        "pool",
        "normal_gap",
        "high_gap",
        "difference",
        "up_effect",
        "down_effect",
        "basic",
        "partial",
    )
    all_dates = means(annual, keys)
    robust = means(thick, (*keys, "expanded"))
    ci = {
        k: paired_interval(*[[r[k] for r in group] for group in annual])["ci95"]
        for k in ("partial", "high_gap", "normal_gap", "difference")
    }
    checks = {
        k + "_both_years": all(all_dates[y][k] > 0 for y in YEARS)
        for k in ("partial", "high_gap", "difference")
    }
    checks.update(
        floor=all_dates["pooled"]["partial"] >= 0.01,
        partial_interval=ci["partial"][0] > 0,
        difference_interval=ci["difference"][0] > 0,
        robust=robust["pooled"]["expanded"] > 0 and robust["pooled"]["difference"] > 0,
    )
    positive = {k: sum(r[k] > 0 for r in records.values()) for k in ci}
    return dict(
        passed=all(checks.values()),
        checks=checks,
        full=all_dates,
        robust=robust,
        positive=positive,
        ci95=ci,
    )
