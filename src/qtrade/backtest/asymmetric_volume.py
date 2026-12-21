"""Incremental rank tests, matched model contrasts and a descriptive volume/price split."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.backtest.turnover_alpha import evaluate_scores, paired_interval
from qtrade.backtest.volume_stability import YEARS
from qtrade.strategies.research_asymmetric_volume import BASE, FULL, MODELS
from qtrade.strategies.research_volatility import remove_controls

CELLS = ("normal_weak", "normal_strong", "high_weak", "high_strong")


def date_metrics(x: pd.DataFrame, y: pd.Series) -> dict:
    if (
        not x.index.equals(y.index)
        or not y.index.is_unique
        or not np.isfinite(y).all()
        or not np.isfinite(x.to_numpy(dtype=float)).all()
    ):
        raise ValueError("Incomplete or unaligned label")
    base = x[list(BASE)].rank()
    full = x[list(FULL)].rank()
    label = y.rank()
    y_base = remove_controls(label, base)
    y_full = remove_controls(label, full)
    metrics = {}
    for model in MODELS:
        ranks = x[model].rank()
        residual = remove_controls(ranks, base)
        metrics[model] = float(residual.corr(y_base))
        metrics[model + "_mse"] = float(x[model + "_mse"].mean())
    # Only the asymmetric model is tested beyond the two simpler surprises.
    raw = x.asymmetric.rank()
    score = x["score"]
    if not np.allclose(score, remove_controls(raw, full), atol=1e-9, rtol=0):
        raise ValueError("Changed selection score")
    metrics.update(
        raw_ic=float(raw.corr(label)),
        partial=float(score.corr(y_full)),
        retained_base=float(remove_controls(raw, base).var() / raw.var()),
        retained_full=float(score.var() / raw.var()),
        pool=float(y.mean()),
        **evaluate_scores(score, y),
    )
    groups = 2 * x.high_volume.astype(int) + x.strong_move.astype(int)
    for i, cell in enumerate(CELLS):
        group = y[groups == i]
        if group.empty:
            raise ValueError("Missing volume/price group")
        metrics[cell] = float(group.mean() - y.mean())
        metrics[cell + "_n"] = len(group)
    metrics["weak_minus_strong"] = metrics["high_weak"] - metrics["high_strong"]
    metrics["asym_gain"] = metrics["asymmetric"] - metrics["symmetric"]
    return metrics


def evaluate(locked: dict, labels: dict, horizons: dict) -> dict:
    if not set(locked) == set(labels) == set(horizons):
        raise ValueError("Incomplete development panel")
    records = {}
    for t, h in horizons.items():
        old = labels[t]
        if (old["entry"], old["exit"]) != (h[1], h[-1]):
            raise ValueError("Label window changed")
        x = pd.DataFrame(**locked[t]["panel"])
        y = pd.Series(old["future"], dtype=float)
        metrics = date_metrics(x, y)
        if metrics["target"] != locked[t]["target"]:
            raise ValueError("Changed top 20")
        records[t] = dict(entry=h[1], exit=h[-1], **metrics)
    return records


def summarize(records: dict) -> dict:
    rows = [[records[t] for t in sorted(records) if t.startswith(year)] for year in YEARS]
    if list(map(len, rows)) != [24, 23] or len(records) != 47:
        raise ValueError("Need 47 development periods")
    keys = (
        *MODELS,
        *(m + "_mse" for m in MODELS),
        "raw_ic",
        "partial",
        "retained_base",
        "retained_full",
        "ic",
        "top",
        "pool",
        "lift",
        "quintiles",
        "spread",
        *CELLS,
        "weak_minus_strong",
        "asym_gain",
    )
    annual = {
        year: {k: np.mean([r[k] for r in group], axis=0).tolist() for k in keys}
        for year, group in zip(YEARS, rows, strict=True)
    }
    pooled = {k: np.mean([a[k] for a in annual.values()], axis=0).tolist() for k in keys}
    if any(not np.isfinite(value).all() for value in pooled.values()):
        raise ValueError("Undefined metric")
    ci = {
        k: paired_interval(*[[r[k] for r in group] for group in rows])["ci95"]
        for k in (*MODELS, "asym_gain", "partial", "lift", "weak_minus_strong")
    }
    checks = dict(
        annual_base=all(a["asymmetric"] > 0 for a in annual.values()),
        floor=pooled["partial"] >= 0.01,
        interval=ci["partial"][0] > 0,
        annual_partial=all(a["partial"] > 0 for a in annual.values()),
        annual_ic=all(a["ic"] > 0 for a in annual.values()),
        annual_lift=all(a["lift"] > 0 for a in annual.values()),
    )
    return dict(
        passed=all(checks.values()),
        checks=checks,
        annual=annual,
        pooled=pooled,
        ci95=ci,
        counts={k: sum(r[k + "_n"] for r in records.values()) for k in CELLS},
        positive_partial=sum(r["partial"] > 0 for r in records.values()),
        positive_lift=sum(r["lift"] > 0 for r in records.values()),
    )
