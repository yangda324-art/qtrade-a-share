"""Purged development diagnostics on daily ranks, not executable portfolio returns."""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from qtrade.backtest.factor_clustering import cut, linkage


def unit(x: np.ndarray) -> np.ndarray:
    norm = np.sqrt((x * x).sum(axis=0))
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 1e-9)


def exposures(ranks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Twice midrank minus twice its mean. A missing name gets zero exposure."""
    valid = ranks > 0
    counts = valid.sum(axis=0)
    x = np.where(valid, ranks.astype(float) - counts - 1, 0.0)
    return unit(x), counts / len(x)


def groups(similarities: np.ndarray, eligible: np.ndarray) -> tuple:
    ids = np.flatnonzero(eligible)
    if not len(ids):
        raise ValueError("No usable factor")
    labels = np.zeros(len(eligible), dtype=int)
    tree = linkage(similarities[np.ix_(ids, ids)])
    for i, group in enumerate(cut(tree, 0.15), 1):
        labels[ids[group]] = i
    related = (labels[:, None] == labels) | (similarities >= 0.85)
    left, right = np.where(np.triu(related & eligible[:, None] & eligible, 1))
    return labels, left, right


def controls(frame: pd.DataFrame) -> np.ndarray:
    board = frame.code.str[:5]
    dummies = pd.get_dummies(board, drop_first=True, dtype=float)
    return np.column_stack([np.ones(len(frame)), dummies, frame[["total", "float"]]])


def scores(x: np.ndarray, controls: np.ndarray, gross: np.ndarray) -> tuple:
    """Score on observed labels only; never use their availability in signal ranks."""
    ok = np.isfinite(gross)
    y = pd.Series(gross[ok]).rank().to_numpy()
    z = np.column_stack((x[ok], y))
    z -= z.mean(axis=0)
    z = unit(z)
    raw = z[:, -1] @ z[:, :-1]
    u, s, _ = np.linalg.svd(controls[ok], full_matrices=False)
    q = u[:, s > 1e-9]
    z = unit(z - q @ (q.T @ z))
    if not np.any(z[:, -1]):
        raise ValueError("No independent target variation")
    return raw, z[:, -1] @ z[:, :-1], z[:, :-1]


def tails(ranks: np.ndarray, high: bool) -> np.ndarray:
    """Equal-weight outer fifth; split cutoff ties equally, without stock-code sorting."""
    a = ranks.astype(np.float32)
    n = (a > 0).sum(axis=0)
    if high:
        a *= -1
    a[a == 0] = np.inf
    k = np.maximum(1, n // 5)
    # kth differs by column when coverage differs.
    bound = np.partition(a, np.unique(k - 1), axis=0)[k - 1, np.arange(len(k))]
    w = (a < bound).astype(np.float32)
    tied = (a == bound) & np.isfinite(a)
    portion = (k - w.sum(axis=0)) / np.maximum(1, tied.sum(axis=0))
    w += tied * portion.astype(np.float32)
    w /= k
    return w


def partial(a: np.ndarray, b: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Correlation of A and the target after both are projected off B."""
    den = (1 - rho**2) * (1 - b**2)
    return np.divide(
        a - rho * b,
        np.sqrt(np.maximum(0.0, den)),
        out=np.zeros_like(a),
        where=(1 - rho**2 > 1e-6) & (den > 1e-12),
    )


def combine(a: np.ndarray, b: np.ndarray, rho: np.ndarray, folds: list) -> np.ndarray:
    """Two-score OLS on equal-date historical cross moments; no validation re-fit."""
    out = np.zeros_like(a)
    for train, test in folds:
        aa, bb, r = (x[train].mean(axis=0) for x in (a, b, rho))
        # Common determinant cancels in the out-of-fold correlation.
        u, v = aa - r * bb, bb - r * aa
        # Equal split along the identified axis for a collinear training pair.
        singular = 1 - r * r <= 1e-6
        u[singular] = (aa + np.sign(r) * bb)[singular]
        v[singular] = (bb + np.sign(r) * aa)[singular]
        var = u * u + v * v + 2 * u * v * rho[test]
        out[test] = np.divide(
            u * a[test] + v * b[test],
            np.sqrt(np.maximum(0.0, var)),
            where=var > 1e-20,
            out=np.zeros_like(var),
        )
    return out


def adjusted_p(series: np.ndarray, folds: list) -> np.ndarray:
    """One-sided, joint sign randomization, preserving dependence across hypotheses."""
    sums = np.stack(
        [series[block].sum(axis=0) for _, test in folds for block in (test[:4], test[4:])]
    )
    signs = np.array(list(product((-1.0, 1.0), repeat=len(sums))))
    sims = signs @ unit(sums)
    best = sims.max(axis=1)
    return (best[:, None] >= sims[-1] - 1e-12).mean(axis=0)


def diagnostics(series: np.ndarray, folds: list) -> pd.DataFrame:
    """OOF moments. HAC lags are on the original five-session clock, not compressed."""
    ids = np.concatenate([val for _, val in folds])
    values = series[ids]
    mu = values.mean(axis=0)
    z = np.zeros_like(series)
    z[ids] = values - mu
    long_var = (z * z).sum(axis=0)
    for lag in (1, 2, 3):
        long_var += 2 * (1 - lag / 4) * (z[lag:] * z[:-lag]).sum(axis=0)
    sd = values.std(axis=0, ddof=1)
    se = np.sqrt(np.maximum(0.0, long_var)) / len(ids)
    q = np.stack([series[test].mean(axis=0) for _, test in folds])
    c = np.stack([series[ids[ids % 4 == i]].mean(axis=0) for i in range(4)])
    return pd.DataFrame(
        dict(
            ic=mu,
            icir=np.divide(mu, sd, out=np.full_like(mu, np.nan), where=sd > 1e-10),
            hac_se=se,
            positive_quarters=(q > 0).sum(axis=0),
            positive_cohorts=(c > 0).sum(axis=0),
            **{f"q{i + 1}": v for i, v in enumerate(q)},
            **{f"cohort{i}": v for i, v in enumerate(c)},
        )
    )
