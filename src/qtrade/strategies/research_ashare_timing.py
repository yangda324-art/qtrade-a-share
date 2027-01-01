"""A single prespecified stress score, computed entirely from dated history."""

from __future__ import annotations

import numpy as np
import pandas as pd

FACTORS = ("weak_trend", "weak_breadth", "volatility", "downside", "selling", "correlation")


def average_correlation(returns: np.ndarray) -> float:
    """Mean off-diagonal correlation without constructing an N by N matrix."""
    centered = returns - returns.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(centered, axis=1)
    varied = norm > 1e-12
    n = int(varied.sum())
    if n < 2:
        raise ValueError("Insufficient nonconstant price paths")
    total = (centered[varied] / norm[varied, None]).sum(axis=0)
    return float((total @ total - n) / (n * (n - 1)))


def market_state(
    close: np.ndarray, cash: np.ndarray, multiplier: np.ndarray, amount: np.ndarray
) -> dict[str, float]:
    """As-of close t, 26 closes and 25 sessions of distributions and turnover."""
    n = len(close)
    if close.shape != (n, 26) or any(a.shape != (n, 25) for a in (cash, multiplier, amount)):
        raise ValueError("Expected aligned 25-session windows")
    if (
        not all(np.isfinite(a).all() for a in (close, cash, multiplier, amount))
        or (amount <= 0).any()
        or (close <= 0).any()
        or (multiplier < 1).any()
        or (cash < 0).any()
    ):
        raise ValueError("Unknown market observation")
    linked = (close[:, 1:] * multiplier + cash) / close[:, :-1]
    path = linked[:, -20:].cumprod(axis=1)
    changes = linked[:, -20:] - 1
    market = changes.mean(axis=0)
    relative = amount[:, -5:] / amount[:, :20].mean(axis=1, keepdims=True)
    pressure = (-np.sign(changes[:, -5:]) * relative).mean(axis=1)
    return dict(
        weak_trend=float(1 - path[:, -1].mean()),
        weak_breadth=float(np.mean(path[:, -1] < path.mean(axis=1))),
        volatility=float(market.std(ddof=1)),
        downside=float(np.sqrt(np.mean(np.minimum(market, 0) ** 2))),
        selling=float(np.median(pressure)),
        correlation=average_correlation(changes),
    )


def stress_score(development: pd.DataFrame, evaluation: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Apply development-only mid-ECDFs. Labels and test distributions play no role."""
    if development.empty or evaluation.empty or development.exit.max() >= evaluation.signal.min():
        raise ValueError("Purged development period required")
    x = development[list(FACTORS)].to_numpy(float)
    z = evaluation[list(FACTORS)].to_numpy(float)
    if not np.isfinite(x).all() or not np.isfinite(z).all():
        raise ValueError("Missing market state")
    ranked = []
    for ref, values in zip(x.T, np.vstack((x, z)).T, strict=True):
        ref = np.sort(ref)
        ranked.append(
            (np.searchsorted(ref, values) + np.searchsorted(ref, values, "right")) / (2 * len(ref))
        )
    score = np.mean(ranked, axis=0)
    threshold = float(np.quantile(score[: len(x)], 2 / 3))
    out = evaluation[["signal", "entry", "exit", "cohort", "scheduled", *FACTORS]].copy()
    out["score"] = score[len(x) :]
    out["alarm"] = out.score >= threshold
    return out, threshold
