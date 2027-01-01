"""Label-only change to the frozen, date-balanced 136-column regression."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

PENALTIES = {"ols": (0.0, 0.0), "ridge": (0.0, 0.40), "elastic": (0.02, 0.40)}


def design(codes: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Pre-outcome exchange board x within-board size quintile, plus both size ranks."""
    if (
        size.shape != (len(codes), 2)
        or not np.isfinite(size).all()
        or len(set(codes)) != len(codes)
    ):
        raise ValueError("Bad point-in-time size universe")
    cell = np.full(len(codes), -1)
    for b, prefix in enumerate([("sh.60", "sz.00"), ("sz.30",), ("sh.688",)]):
        ix = np.array([i for i, c in enumerate(codes) if c.startswith(prefix)], dtype=int)
        if len(ix):
            order = pd.Series(size[ix, 0]).rank(method="average").to_numpy()
            cell[ix] = b * 5 + ((order - 1) * 5 / len(ix)).astype(int)
    if (cell < 0).any():
        raise ValueError("Unsupported board")
    return np.column_stack((np.eye(15)[cell], size))


def targets(z: np.ndarray, gross: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use ex-post cross-sectional returns only for labels, never scoring or membership."""
    ok = np.isfinite(gross)
    if len(gross) != len(z) or ok.sum() < 20 or not np.isfinite(z).all():
        raise ValueError("Missing historical labels or controls")
    u, s, _ = np.linalg.svd(z[ok], full_matrices=False)
    q = u[:, s > 1e-9]
    e = gross[ok] - q @ (q.T @ gross[ok])
    if e.std() < 1e-12:
        raise ValueError("No residual return variation")
    rank = pd.Series(e).rank().to_numpy()
    y = rank - q @ (q.T @ rank)
    if y.std() < 1e-10:
        raise ValueError("No residual rank variation")
    y /= y.std()
    if np.max(np.abs(q.T @ np.column_stack((e, y)))) > 1e-8:
        raise ValueError("Unremoved control exposure")
    residual = np.full(len(gross), np.nan)
    residual[ok] = e
    return residual, y


def moments(x: np.ndarray, z: np.ndarray, gross: np.ndarray) -> np.ndarray:
    _, y = targets(z, gross)
    xy = np.column_stack((x[np.isfinite(gross)], y))
    if not np.isfinite(xy).all():
        raise ValueError("Missing input")
    return xy.T @ xy / len(xy)


def fit(g: np.ndarray) -> tuple[dict, dict]:
    """Fixed penalties only. As in Phase 3B, compress the training panel before fitting."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import ElasticNet, Ridge

    values, vectors = np.linalg.eigh(g)
    if values.min() < -1e-9 or not np.isfinite(values).all():
        raise ValueError("Invalid Gram matrix")
    values[values < values.max() * np.finfo(float).eps * len(g)] = 0
    small = np.sqrt(values)[:, None] * vectors.T
    x, y = small[:, :-1], small[:, -1]
    weights, errors = {}, {}
    for name, (a, b) in PENALTIES.items():
        if a:
            model = ElasticNet(
                alpha=(a + b) / len(y),
                l1_ratio=a / (a + b),
                fit_intercept=False,
                max_iter=30000,
                tol=1e-11,
                selection="cyclic",
            )
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                w = model.fit(x, y).coef_
        elif b:
            w = Ridge(alpha=b, fit_intercept=False, solver="svd").fit(x, y).coef_
        else:
            w = np.linalg.lstsq(x, y, rcond=None)[0]
        grad = g[:-1, :-1] @ w - g[:-1, -1] + b * w
        error = float(
            np.where(w != 0, abs(grad + a * np.sign(w)), np.maximum(abs(grad) - a, 0)).max()
        )
        if not np.isfinite(error) or error > 1e-8:
            raise ValueError("Fit failed stationarity check")
        weights[name] = w
        errors[name] = error
    return weights, errors


def membership(codes: np.ndarray, scores: np.ndarray) -> np.ndarray:
    if len(scores) < 20 or not np.isfinite(scores).all():
        raise ValueError("Insufficient scores")
    if np.ptp(scores) < 1e-12:
        return np.array([], dtype=int)
    return np.lexsort((codes, -scores))[:20]
