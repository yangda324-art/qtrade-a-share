"""Purged rolling calendars and a pure-L1 comparator on the existing model scale."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from qtrade.strategies import research_fixed_models as fm
from qtrade.strategies.research_regularization import GRID

MODELS = ("equal", "ols", "ridge", "lasso", "elastic")


def split(clock: pd.DataFrame, period: str) -> tuple[np.ndarray, np.ndarray, list]:
    """Outer block includes all signal dates. Inner validation requires within-quarter maturity."""
    q = pd.Period(period, freq="Q")
    if (
        not all(c.is_monotonic_increasing and c.is_unique for c in (clock.signal, clock.exit))
        or not (clock.signal < clock.exit).all()
    ):
        raise ValueError("Invalid label calendar")
    signals = pd.to_datetime(clock.signal).dt.to_period("Q")
    exits = pd.to_datetime(clock.exit).dt.to_period("Q")
    train = np.flatnonzero(exits < q)
    test = np.flatnonzero(signals == q)
    if not len(test) or not len(train):
        raise ValueError("Empty outer fold")
    inner = []
    for target in signals.iloc[train].unique()[1:][-4:]:
        fit = np.flatnonzero(exits < target)
        val = np.flatnonzero((signals == target) & (exits == target))
        if len(val) <= 4 or not len(fit) or fit[-1] >= val[0] or val[-1] > train[-1]:
            raise ValueError("Bad inner fold")
        inner.append((fit, val))
    if len(inner) < 3:
        raise ValueError("Not enough completed quarters")
    return train, test, inner


def fit(gram: np.ndarray, selected: tuple | None = None) -> dict:
    """Use the Phase 3 estimators, plus Lasso on the identical date-balanced moments."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import Lasso

    fits = fm.fit_grid(gram[None])
    values, vectors = np.linalg.eigh(gram)
    values[values < values.max() * np.finfo(float).eps * len(gram)] = 0
    small = np.sqrt(values)[:, None] * vectors.T
    for a, b in GRID["lasso"]:
        key = ("lasso", a, b)
        if selected is not None and key != selected:
            continue
        solver = Lasso(
            alpha=a / len(small), fit_intercept=False, tol=1e-11, max_iter=50000, selection="cyclic"
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            w = solver.fit(small[:, :-1], small[:, -1]).coef_
        grad = gram[:-1, :-1] @ w - gram[:-1, -1]
        err = np.where(w != 0, abs(grad + a * np.sign(w)), np.maximum(abs(grad) - a, 0)).max()
        if not np.isfinite(err) or err > 1e-8:
            raise ValueError("Lasso optimality check failed")
        fits[key] = (w, float(err))
    return fits


def choose(history: dict, folds: list) -> tuple:
    """Tune once on the historical development folds, never on the comparison years."""
    selected, rows = fm.choose(history, folds)
    options = {}
    for a, b in GRID["lasso"]:
        key = ("lasso", a, b)
        score = float(np.mean([history[tuple(test)][key] for _, test in folds]))
        if np.isfinite(score):
            options[key] = score
        rows.append(dict(model="lasso", a=a, b=b, inner_ic=score, quarters=len(folds)))
    if not options:
        raise ValueError("No usable Lasso penalty")
    selected["lasso"] = max(k for k, v in options.items() if v >= max(options.values()) - 0.002)
    for row in rows:
        row["selected"] = selected[row["model"]] == (row["model"], row["a"], row["b"])
    return selected, rows
