"""Frozen low-risk signals. Feature construction uses no forward labels."""

from __future__ import annotations

import numpy as np
import pandas as pd

FACTORS = ("total", "downside", "idio")
SIZE = ("cap", "float_cap")
ARMS = (*FACTORS, *("unique_" + k for k in FACTORS))


def low_risk(returns: np.ndarray, market: np.ndarray) -> np.ndarray:
    """Time by name in, name by signal out. Larger scores mean less risk."""
    if (
        returns.ndim != 2
        or returns.shape[0] != 60
        or market.shape != (60,)
        or not np.isfinite(returns).all()
        or not np.isfinite(market).all()
    ):
        raise ValueError("Expected 60 finite daily returns")
    m = market - market.mean()
    if m @ m <= 1e-16:
        raise ValueError("No market variation")
    residual = returns - returns.mean(axis=0) - np.outer(m, m @ returns / (m @ m))
    downside = np.sqrt(np.mean(np.minimum(returns, 0) ** 2, axis=0))
    return -np.column_stack((returns.std(axis=0, ddof=1), downside, residual.std(axis=0, ddof=1)))


def remove_controls(values: pd.Series, controls: pd.DataFrame) -> pd.Series:
    """OLS projection with intercept; inputs are already ranked and aligned."""
    if not values.index.equals(controls.index) or not values.index.is_unique:
        raise ValueError("Unaligned names")
    x = np.column_stack((np.ones(len(values)), controls))
    y = values.to_numpy(dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Incomplete ranks")
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    if rank != x.shape[1] or resid.std() < 1e-10:
        raise ValueError("Degenerate partial ranks")
    return pd.Series(resid, index=values.index)


def cross_section(
    days: list[str], history: dict, market: dict, actions: dict, caps: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the six tradable scores and the ranks needed for partial IC."""
    if len(days) != 61 or sorted(set(days)) != days or len(caps) < 30:
        raise ValueError("Invalid history or eligible pool")
    codes = sorted(caps)
    for c in codes:
        cap = caps[c]
        if cap["status"] != "ok" or cap["notice"] >= days[-1] or cap["effective"] > days[-1]:
            raise ValueError("Unavailable size controls")
    sizes = np.array([[caps[c]["total"], caps[c]["float"]] for c in codes], dtype=float)
    index = np.array([market[d] for d in days], dtype=float)
    prices = np.array([[history[d][c]["close"] for c in codes] for d in days], dtype=float)
    if any(not np.isfinite(a).all() or (a <= 0).any() for a in (prices, index, sizes)):
        raise ValueError("Invalid prices or sizes")
    # Adjust only the single ex-date link, never the denominator of the next day.
    proceeds = prices[1:].copy()
    for i, d in enumerate(days[1:]):
        for j, c in enumerate(codes):
            event = actions.get((c, d))
            if event:
                if event["announcement_date"] > d:
                    raise ValueError("Unpublished ex-date terms")
                proceeds[i, j] = prices[i + 1, j] * float(event["share_multiplier"]) + float(
                    event["cash_per_share_before_tax"]
                )
            elif not abs(history[d][c]["preclose"] - prices[i, j]) <= 0.011:
                raise ValueError(f"Unresolved reference change {c} {d}")
    direct = low_risk(proceeds / prices[:-1] - 1, index[1:] / index[:-1] - 1)
    ranks = pd.DataFrame(
        np.column_stack((direct, sizes)), index=codes, columns=(*FACTORS, *SIZE)
    ).rank()
    scores = ranks[list(FACTORS)].copy()
    for k in FACTORS:
        scores["unique_" + k] = remove_controls(ranks[k], ranks.drop(columns=k))
    return scores, ranks
