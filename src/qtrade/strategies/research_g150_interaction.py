"""Phase 24 point-in-time G150 decomposition and two date-balanced ridge models."""

from __future__ import annotations

import numpy as np
import pandas as pd

ARMS = ("G150", "level", "shock", "residual", "main", "cross")
FEATURES = (*ARMS[:4], "price", "shock_x_price")
PENALTY = 0.10


def standard(v: np.ndarray) -> np.ndarray:
    sd = v.std(axis=0)
    if not np.isfinite(v).all() or np.any(sd <= 1e-12):
        raise ValueError("Incomplete or constant exposure")
    return (v - v.mean(axis=0)) / sd


def residual(
    log_a: np.ndarray, log_m: np.ndarray, log_cap: np.ndarray, industry: np.ndarray
) -> np.ndarray:
    """Within-industry projection, equivalent to adding industry fixed effects."""
    yxx = np.column_stack((log_a, log_m, log_cap))
    groups, labels = pd.factorize(industry)
    if len(groups) != len(yxx) or (groups < 0).any():
        raise ValueError("Unassigned industry")
    sums = np.zeros((len(labels), 3))
    np.add.at(sums, groups, yxx)
    centered = yxx - (sums / np.bincount(groups)[:, None])[groups]
    y, x = centered[:, 0], centered[:, 1:]
    return y - x @ np.linalg.lstsq(x, y, rcond=None)[0]


def features(
    bars: np.ndarray, cash: np.ndarray, ratio: np.ndarray, cap: np.ndarray, industry: np.ndarray
) -> tuple:
    n = len(cap)
    if bars.shape != (n, 21, 9) or cash.shape != (n,) or ratio.shape != (n,):
        raise ValueError("Need 20 previous days plus signal close")
    last = bars[:, -1]
    amount = bars[:, :, 6]
    if (
        (bars[:, :, 7] != 1).any()
        or (amount <= 0).any()
        or (bars[:, -2:, 3] <= 0).any()
        or (cap <= 0).any()
        or (last[:, 5] <= 0).any()
        or (ratio < 1).any()
        or (cash < 0).any()
    ):
        raise ValueError("Invalid price, activity, shares, or distribution")
    today = amount[:, -1]
    past = amount[:, :-1].mean(axis=1)
    gross = (last[:, 3] * ratio + cash) / bars[:, -2, 3] - 1
    raw = (last[:, 1] + last[:, 2] + last[:, 3]) / 3 * last[:, 5]
    values = np.column_stack(
        (
            -raw,
            -np.log(past),
            -np.log(today / past),
            -residual(np.log(today), np.log(past), np.log(cap), industry),
            gross,
        )
    )
    if not np.isfinite(values).all():
        raise ValueError("Invalid raw factor")
    x = standard(pd.DataFrame(values).rank().to_numpy())
    return np.column_stack((x, standard(x[:, 2] * x[:, 4]))), today / past, gross


def fit(grams: np.ndarray) -> dict:
    if (
        grams.ndim != 3
        or grams.shape[1:] != (7, 7)
        or not len(grams)
        or not np.isfinite(grams).all()
    ):
        raise ValueError("Incomplete moments")
    gram = grams.mean(axis=0)
    fitted = {}
    for name, k in (("main", 5), ("cross", 6)):
        system = gram[:k, :k] + PENALTY * np.eye(k)
        weights = np.linalg.solve(system, gram[:k, -1])
        np.testing.assert_allclose(system @ weights, gram[:k, -1], atol=1e-10)
        fitted[name] = weights.tolist()
    return fitted


def predict(x: np.ndarray, model: dict) -> np.ndarray:
    return np.column_stack((x[:, :4], x[:, :5] @ model["main"], x @ model["cross"]))
