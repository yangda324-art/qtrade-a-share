"""Paired development comparison; the training year is never a vote."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.backtest.baseline_diagnosis import YEARS, masks
from qtrade.backtest.baseline_robustness import (
    SIZES,
    decide,
    panel_stats,
    stratified,
    stress,
    summarize,
)

METRICS = ["ic", "partial", "lift", "spread"]


def locked_pair(base: dict[str, float]) -> dict[str, dict[str, float]]:
    omitted = masks(base)["squares"]
    return {"base": dict(base), "simple": {k: v for k, v in base.items() if k not in omitted}}


def geometry(x: pd.DataFrame) -> dict:
    corr = x.corr().to_numpy()
    if np.linalg.matrix_rank(corr) != len(corr):
        raise ValueError("Singular input matrix")
    return dict(
        condition=float(np.linalg.cond(x.to_numpy())),
        **dict(zip(x.columns, np.diag(np.linalg.inv(corr)), strict=True)),
    )


def evaluate(frame: pd.DataFrame, original: set[str]) -> dict:
    old = frame.index.isin(original)
    return {
        "all": panel_stats(frame),
        "original": panel_stats(frame.loc[old]),
        "expansion": panel_stats(frame.loc[~old]),
        **{"matched_" + key: stratified(frame, key)[0] for key in SIZES},
    }


def compare(full: pd.DataFrame, simple: pd.DataFrame, reference: pd.DataFrame) -> tuple:
    """Each row represents one signal date. Check against Phase 3 before drawing conclusions."""
    if (
        not full.index.is_unique
        or not full.index.equals(simple.index)
        or not full.index.equals(reference.index)
        or not full.n.equals(simple.n)
    ):
        raise ValueError("Mismatched dates or sample counts")
    diff = simple[METRICS] - full[METRICS]
    observed = np.column_stack([full.ic, simple.ic, -diff.to_numpy()])
    expected = reference[
        ["full_ic", "without_ic", "delta", "partial_delta", "lift_delta", "spread_delta"]
    ].to_numpy()
    if not np.allclose(observed, expected, rtol=0, atol=1e-10):
        raise ValueError("Phase 3 replication failed")
    omit = full.sort_values("ic", kind="stable").tail(3).index
    if set(omit) != set(reference.index[reference.excluded]):
        raise ValueError("Deletion dates changed")
    kept = ~diff.index.isin(omit)
    changes = diff.mean()
    result = dict(
        delta=changes.to_dict(),
        wins=(diff > 0).sum().to_dict(),
        fixed_top3_removed=sorted(omit),
        common_trim={
            k: f.loc[kept, METRICS].mean().to_dict()
            for k, f in (("base", full), ("simple", simple))
        },
        relative=dict(
            ic=bool(changes.ic > 0), partial=bool(changes.partial > 0), lift=bool(changes.lift >= 0)
        ),
    )
    return diff.assign(excluded=~kept), result


def yearly(panels: dict[str, pd.DataFrame], year: str) -> tuple:
    if set(panels) != {"all", "original", "expansion", "matched_float", "matched_total"}:
        raise ValueError("Incomplete review panels")
    for name, f in panels.items():
        if not f.day.equals(panels["all"].day):
            raise ValueError(f"Unaligned panel {name}")
    summary = pd.DataFrame.from_dict(
        {k: summarize(f, year=year) for k, f in panels.items()}, orient="index"
    )
    drops = stress({k: panels[k] for k in ("all", "original", "expansion")}, year=year)
    verdict = decide(panels["all"], summary, drops, year=year)
    return summary.rename_axis("scope").reset_index(), drops, verdict


def eligible(years: dict) -> bool:
    """Fail closed for missing checks. No averaging across years or recruitment of training data."""
    if set(years) != set(YEARS):
        return False
    for report in years.values():
        simple = report["simple"]
        if simple["passed"] is not True or simple["checks"] != dict.fromkeys(
            ("time", "size", "pools", "groups"), True
        ):
            return False
        if report["relative"] != {"ic": True, "partial": True, "lift": True}:
            return False
    return True
