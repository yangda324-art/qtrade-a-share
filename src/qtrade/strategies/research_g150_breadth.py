"""Phase 22: one preregistered, lagged, market-wide budget rule."""

from __future__ import annotations

import numpy as np


def trailing(panel, ids: np.ndarray, signal: str, notices: dict) -> np.ndarray:
    """Compound the 20 gross close-to-close legs ending at the signal, not beyond."""
    j = panel.dates.index(signal)
    if j < 20 or len(ids) == 0 or len(np.unique(ids)) != len(ids):
        raise ValueError("Need a unique universe with history")
    span = (ids, slice(j - 19, j + 1))
    raw = panel.bars[ids, j - 20 : j + 1]
    close = raw[:, :, 3]
    cash, ratio = panel.cash[span], panel.multiplier[span]
    if (
        panel.anomalies[span].any()
        or not np.isfinite(close).all()
        or (close <= 0).any()
        or (raw[:, 1:, 7] != 1).any()
        or (ratio < 1).any()
        or (cash < 0).any()
    ):
        raise ValueError("Unverified close, suspension or corporate action")
    for i, t in zip(*np.where((cash != 0) | (ratio != 1)), strict=True):
        d = panel.dates[j - 19 + t]
        known = notices.get((panel.codes[ids[i]], d))
        if not known or known > d:
            raise ValueError("Unpublished terms")
    result = np.prod((close[:, 1:] * ratio + cash) / close[:, :-1], axis=1) - 1
    if not np.isfinite(result).all():
        raise ValueError("No ex-post filtering of observations")
    return result


def budget(returns: np.ndarray) -> dict:
    if returns.ndim != 1 or not len(returns) or not np.isfinite(returns).all():
        raise ValueError("Incomplete breadth")
    n = len(returns)
    # Exclude floating-point dust when a flat price path compounds back to one.
    down = int(np.count_nonzero(returns < -1e-12))
    alert = 4 * down >= 3 * n
    return dict(
        n=n,
        down=down,
        fraction=down / n,
        alert=alert,
        cap=0.6 if alert else 0.8,
        weight=0.03 if alert else 0.04,
    )
