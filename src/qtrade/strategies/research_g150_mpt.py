"""Long-only, bounded risk allocations for a fixed point-in-time roster."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.covariance import ledoit_wolf

ARMS = ("equal", "inverse", "minimum")
LOW, HIGH, CAP = 0.02, 0.06, 0.8


def returns(panel, day: str, codes: list[str], notices: dict) -> tuple:
    j = panel.dates.index(day)
    if j < 120 or len(set(codes)) != 20 or len(codes) != 20:
        raise ValueError("Incomplete 120-day roster")
    ids = [panel.codes.index(code) for code in codes]
    span = (ids, slice(j - 119, j + 1))
    dates = panel.dates[j - 119 : j + 1]
    x = panel.bars[ids, j - 120 : j + 1]
    valid = (x[:, :, 7] == 1) & (x[:, :, 3] > 0) & (x[:, :, 5] > 0) & (x[:, :, 6] > 0)
    valid &= np.isfinite(x[:, :, [3, 5, 6]]).all(axis=2)
    cash, ratio = panel.cash[span], panel.multiplier[span]
    bad = panel.anomalies[span].copy()
    actions = (cash != 0) | (ratio != 1)
    for i, t in zip(*np.where(actions), strict=True):
        notice = notices.get((codes[i], dates[t]))
        if not notice or notice > dates[t]:
            bad[i, t] = True
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = (x[:, 1:, 3] * ratio + cash) / x[:, :-1, 3] - 1
    invalid = ~valid[:, 1:] | ~valid[:, :-1] | bad | ~np.isfinite(raw) | (abs(raw) > 0.35)
    raw[invalid] = np.nan
    return raw.T, dict(
        start=dates[0],
        end=dates[-1],
        actions=int(actions.sum()),
        alerts=int(bad.sum()),
        missing=int(invalid.sum()),
        min_count=int((~invalid).sum(1).min()),
        largest=float(np.nanmax(abs(raw))) if np.isfinite(raw).any() else None,
    )


def inverse(vol: np.ndarray) -> np.ndarray:
    # Bisection solves sum(clip(scale/sigma)) = CAP, not a parameter search.
    lo, hi = 0.0, HIGH * vol.max()
    for _ in range(64):
        scale = (lo + hi) / 2
        if np.clip(scale / vol, LOW, HIGH).sum() < CAP:
            lo = scale
        else:
            hi = scale
    return np.clip(hi / vol, LOW, HIGH)


def minimum(cov: np.ndarray) -> np.ndarray:
    # Scale the objective to avoid premature convergence on daily variance units.
    c = cov / np.trace(cov) * len(cov)
    opt = minimize(
        lambda w: w @ c @ w,
        np.full(20, 0.04),
        jac=lambda w: 2 * c @ w,
        bounds=[(LOW, HIGH)] * 20,
        method="SLSQP",
        constraints={
            "type": "eq",
            "fun": lambda w: w.sum() - CAP,
            "jac": lambda w: np.ones_like(w),
        },
        options={"ftol": 1e-13, "maxiter": 300},
    )
    w = opt.x
    grad = c @ w
    # Moving weight from any reducible name to any expandable one must not help.
    if not opt.success or grad[w > LOW + 1e-8].max() > grad[w < HIGH - 1e-8].min() + 1e-5:
        raise ValueError("Minimum variance failed the optimality check")
    return w


def estimate(raw: np.ndarray) -> tuple:
    if raw.shape != (120, 20):
        raise ValueError("Expected 120 by 20")
    equal = np.full(20, 0.04)
    n = np.isfinite(raw).sum(axis=0)
    fallback = {k: equal.copy() for k in ARMS}, None, dict(fallback=True)
    if n.min() < 90:
        return fallback
    z = np.nan_to_num(raw - np.nanmean(raw, axis=0)) * np.sqrt(120 / n)
    vol = z.std(axis=0)
    if vol.min() <= 1e-12:
        return fallback
    cov, shrink = ledoit_wolf(z, assume_centered=True)
    eig = np.linalg.eigvalsh(cov)
    if not np.isfinite(eig).all() or eig.min() <= 0:
        raise ValueError("Non-positive covariance")
    weights = dict(equal=equal, inverse=inverse(vol), minimum=minimum(cov))
    for w in weights.values():
        if (
            not np.isfinite(w).all()
            or abs(w.sum() - CAP) > 1e-9
            or w.min() < LOW - 1e-9
            or w.max() > HIGH + 1e-9
        ):
            raise ValueError("Invalid allocation")
    common = raw[np.isfinite(raw).all(axis=1)]
    corr = np.corrcoef(common.T)[np.triu_indices(20, 1)] if len(common) > 1 else np.array([])
    corr = corr[np.isfinite(corr)]
    info = dict(
        fallback=False,
        shrink=float(shrink),
        min_eigen=float(eig.min()),
        condition=float(eig.max() / eig.min()),
        common_days=len(common),
        correlation=float(corr.mean()) if len(corr) else None,
        max_correlation=float(corr.max()) if len(corr) else None,
    )
    for key, w in weights.items():
        info[key + "_risk"] = float(np.sqrt(252 * (w @ cov @ w)))
    return weights, cov, info
