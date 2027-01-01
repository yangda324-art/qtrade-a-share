"""Two long-only sleeves, first weight is G150. No fitting or trading side effects."""

from __future__ import annotations

import numpy as np

METHODS = ("equal", "inverse", "gmv", "msr", "mvo")
LOW, HIGH = 0.20, 0.80
GAMMA = 4.0


def moments(pair: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(pair, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or len(x) < 3 or not np.isfinite(x).all() or np.any(x <= -1):
        raise ValueError("Expected paired finite net returns")
    raw = x.mean(axis=0) * 252
    return raw, (raw + raw.mean()) / 2, np.cov(x.T, ddof=1) * 252


def point(weight: float, mu: np.ndarray, cov: np.ndarray) -> dict:
    w = np.array([weight, 1 - weight])
    mean = float(w @ mu)
    var = float(w @ cov @ w)
    return dict(mean=mean, vol=var**0.5, sharpe=mean / var**0.5, utility=mean - GAMMA * var / 2)


def solve(mu: np.ndarray, cov: np.ndarray, bounds: tuple[float, float] = (LOW, HIGH)) -> dict:
    """Compare boundaries and the single stationary point of the Sharpe ratio."""
    lo, hi = bounds
    mu, cov = np.asarray(mu, dtype=float), np.asarray(cov, dtype=float)
    if (
        not 0 <= lo < hi <= 1
        or mu.shape != (2,)
        or cov.shape != (2, 2)
        or not np.isfinite(mu).all()
        or not np.isfinite(cov).all()
        or not np.allclose(cov, cov.T, atol=1e-14, rtol=0)
        or np.linalg.eigvalsh(cov)[0] <= 1e-14
    ):
        raise ValueError("Invalid mean, covariance or bounds")
    a, b, c = cov[0, 0], cov[1, 1], cov[0, 1]
    spread = a + b - 2 * c
    minimum = (b - c) / spread
    # Tangency portfolio can be infeasible or a minimum if expected returns are negative.
    numerator = mu[0] * b - mu[1] * c
    denominator = mu[0] * (b - c) + mu[1] * (a - c)
    candidates = [lo, hi]
    if denominator and lo < numerator / denominator < hi:
        candidates.append(numerator / denominator)
    best = max(candidates, key=lambda x: point(x, mu, cov)["sharpe"])
    weights = dict(
        equal=0.5,
        inverse=np.sqrt(b) / (np.sqrt(a) + np.sqrt(b)),
        gmv=minimum,
        msr=best,
        mvo=minimum + (mu[0] - mu[1]) / (GAMMA * spread),
    )
    return {k: float(np.clip(v, lo, hi)) for k, v in weights.items()}


def bootstrap(pair: np.ndarray) -> dict:
    """Resample both series on the same 20-day circular blocks."""
    rng = np.random.default_rng(35)
    n = len(pair)
    samples = []
    for _ in range(1000):
        start = rng.integers(0, n, size=(n + 19) // 20)
        idx = ((start[:, None] + np.arange(20)) % n).ravel()[:n]
        raw, mu, cov = moments(pair[idx])
        result = solve(mu, cov)
        samples.append([float(raw[0] - raw[1]), *[result[k] for k in METHODS]])
    out = {}
    for key, series in zip(("raw_spread", *METHODS), np.asarray(samples).T, strict=True):
        entry = dict(
            zip(
                ("p05", "median", "p95"),
                np.quantile(series, [0.05, 0.5, 0.95]).tolist(),
                strict=True,
            )
        )
        if key == "raw_spread":
            entry["nonpositive"] = float((series <= 0).mean())
        else:
            entry.update(low=float((series == LOW).mean()), high=float((series == HIGH).mean()))
        out[key] = entry
    return out
