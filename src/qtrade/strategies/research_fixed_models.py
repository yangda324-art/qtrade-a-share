"""Date-balanced rank regressions for an already chosen feature panel."""

from __future__ import annotations

import warnings
from itertools import product

import numpy as np
import pandas as pd

from qtrade.backtest.development_screen import exposures, unit
from qtrade.strategies.research_regularization import GRID

MODELS = ("equal", "ols", "ridge", "elastic")
PENALTIES = {
    "ols": GRID["ols"],
    "ridge": GRID["ridge"],
    "elastic": tuple(product([a for a, _ in GRID["elastic"]], [b for _, b in GRID["ridge"]])),
}


def matrix(ranks: np.ndarray) -> np.ndarray:
    """Zero denotes missing. Work without any target availability information."""
    if ranks.ndim != 2 or not len(ranks) or np.any(~ranks.any(axis=1)):
        raise ValueError("Require a nonempty scoreable universe")
    return exposures(ranks)[0] * np.sqrt(len(ranks))


def gram(x: np.ndarray, gross: np.ndarray) -> np.ndarray:
    """Sufficient statistics for one date, with total weight one."""
    ok = np.isfinite(gross)
    if len(x) != len(gross) or ok.sum() < 20 or not np.isfinite(x).all():
        raise ValueError("Invalid training section")
    ranks = pd.Series(gross[ok]).rank().to_numpy()
    if not ranks.std():
        raise ValueError("Constant training target")
    y = (ranks - ranks.mean()) / ranks.std()
    xy = np.column_stack((x[ok], y))
    return (xy.T @ xy) / len(xy)


def fit_grid(history: np.ndarray) -> dict:
    """Factor the mean augmented Gram matrix into a small equivalent least-squares problem."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import ElasticNet, Ridge

    if history.ndim != 3 or not len(history) or history.shape[1] != history.shape[2]:
        raise ValueError("Bad training Gram matrices")
    g = history.mean(axis=0)
    eigen, vectors = np.linalg.eigh(g)
    if eigen.min() < -1e-9 or not np.isfinite(eigen).all():
        raise ValueError("Invalid second moments")
    # S.T @ S = mean([X y].T @ [X y] / n) up to numerical precision.
    eigen[eigen < eigen.max() * np.finfo(float).eps * len(g)] = 0
    small = np.sqrt(eigen)[:, None] * vectors.T
    x, y = small[:, :-1], small[:, -1]
    fits = {}
    for model, grid in PENALTIES.items():
        for a, b in grid:
            if model == "ols":
                w = np.linalg.lstsq(x, y, rcond=None)[0]
            elif model == "ridge":
                w = Ridge(alpha=b, fit_intercept=False, solver="svd").fit(x, y).coef_
            else:
                # sklearn normalizes squared error by the compressed sample count.
                solver = ElasticNet(
                    alpha=(a + b) / len(y),
                    l1_ratio=a / (a + b),
                    fit_intercept=False,
                    tol=1e-11,
                    max_iter=30000,
                    selection="cyclic",
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    w = solver.fit(x, y).coef_
            grad = g[:-1, :-1] @ w - g[:-1, -1] + b * w
            error = np.where(w != 0, abs(grad + a * np.sign(w)), np.maximum(abs(grad) - a, 0)).max()
            if not np.isfinite(error) or error > 1e-8:
                raise ValueError("Model optimality check failed")
            fits[model, a, b] = (w, float(error))
    return fits


def rank_ic(scores: np.ndarray, gross: np.ndarray) -> np.ndarray:
    """One ordinary Spearman correlation per column on the observed outcome subset."""
    ok = np.isfinite(gross)
    ranked = pd.DataFrame(np.column_stack([scores[ok], gross[ok]])).rank().to_numpy()
    if len(ranked) < 20 or not ranked[:, -1].std():
        raise ValueError("No scoring universe")
    normalized = unit(ranked - ranked.mean(axis=0))
    ic = normalized[:, -1] @ normalized[:, :-1]
    ic[~normalized[:, :-1].any(axis=0)] = np.nan
    return ic


def choose(history: dict, folds: list) -> tuple[dict, list]:
    """Read only completed inner quarters; prefer stronger shrinkage for near ties."""
    selected = {"equal": ("equal", 0.0, 0.0), "ols": ("ols", 0.0, 0.0)}
    rows = []
    for model in ("ridge", "elastic"):
        options = {}
        for a, b in PENALTIES[model]:
            key = (model, a, b)
            values = [history[tuple(test)][key] for _, test in folds]
            value = float(np.mean(values))
            rows.append(dict(model=model, a=a, b=b, inner_ic=value, quarters=len(values)))
            if np.isfinite(value):
                options[key] = value
        if not options:
            raise ValueError("No valid inner scores for " + model)
        limit = max(options.values()) - 0.002
        selected[model] = max(k for k, v in options.items() if v >= limit)
    for row in rows:
        row["selected"] = selected[row["model"]] == (row["model"], row["a"], row["b"])
    return selected, rows


def bucket(scores: np.ndarray, start: float, stop: float) -> np.ndarray:
    """Equal-weight rank interval from the top, splitting boundary ties pro rata."""
    if not 0 <= start < stop <= 1 or not np.isfinite(scores).all():
        raise ValueError("Invalid score interval")
    n = len(scores)
    _, inverse, count = np.unique(-scores, return_inverse=True, return_counts=True)
    end = count.cumsum()
    mass = np.minimum(end, n * stop) - np.maximum(end - count, n * start)
    return (np.maximum(mass, 0) / count)[inverse] / (n * (stop - start))


def headroom(w: np.ndarray, gross: np.ndarray) -> tuple[float, float]:
    """Return in the bucket and fraction of its original weight with known labels."""
    ok = np.isfinite(gross)
    covered = float(w[ok].sum())
    if covered <= 0:
        raise ValueError("Missing all labels in a bucket")
    return float(w[ok] @ gross[ok] / covered), covered
