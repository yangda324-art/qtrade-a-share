"""Fixed daily market-model adaptation of residual momentum and path persistence."""

from __future__ import annotations

import numpy as np
import pandas as pd

ARMS = ("raw", "residual", "quality")


def path_scores(returns: np.ndarray, market: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows are dates; no refit over the 100 formation returns or last 20 skipped dates."""
    if (
        returns.ndim != 2
        or returns.shape[0] != 220
        or market.shape != (220,)
        or not np.isfinite(returns).all()
        or not np.isfinite(market).all()
    ):
        raise ValueError("Expected 120 calibration and 100 formation observations")
    design = np.column_stack((np.ones(220), market))
    coefficients, _, rank, _ = np.linalg.lstsq(design[:120], returns[:120], rcond=None)
    if rank != 2:
        raise ValueError("Market has no variation")
    raw = returns[120:]
    residual = raw - design[120:] @ coefficients
    sd = np.stack([raw.std(axis=0, ddof=1), residual.std(axis=0, ddof=1)])
    if (sd < 1e-12).any():
        raise ValueError("Undefined momentum on a flat path")
    a, b = np.stack([raw.mean(axis=0), residual.mean(axis=0)]) / sd
    persistence = np.sign(b) * np.sign(residual).mean(axis=0)
    return np.column_stack((a, b, b * (1 + persistence))), persistence


def cross_section(
    days: list[str],
    history: dict,
    market: dict,
    actions: dict,
    caps: dict,
) -> tuple[pd.DataFrame, pd.Series]:
    if len(days) != 241 or sorted(set(days)) != days or len(caps) < 30:
        raise ValueError("Invalid history or eligible pool")
    codes = sorted(caps)
    for c in codes:
        cap = caps[c]
        if cap["status"] != "ok" or cap["notice"] >= days[-1] or cap["effective"] > days[-1]:
            raise ValueError("Size controls not yet available")
    # Only the controls and eligibility use the signal date. The last price
    # in the formation period is the close 20 trading sessions before it.
    usable = days[:-20]
    index = np.array([market[d] for d in usable], dtype=float)
    prices = np.array([[history[d][c]["close"] for c in codes] for d in usable], dtype=float)
    if (prices <= 0).any() or (index <= 0).any():
        raise ValueError("Missing historical prices")
    adjusted = prices[1:].copy()
    for i, day in enumerate(usable[1:]):
        rows = history[day]
        for j, c in enumerate(codes):
            event = actions.get((c, day))
            if event:
                if event["announcement_date"] > day:
                    raise ValueError("Unpublished ex-date terms")
                adjusted[i, j] = prices[i + 1, j] * float(event["share_multiplier"]) + float(
                    event["cash_per_share_before_tax"]
                )
            elif abs(rows[c]["preclose"] - prices[i, j]) > 0.011:
                raise ValueError(f"Unresolved reference change {c} {day}")
    scores, persistence = path_scores(adjusted / prices[:-1] - 1, index[1:] / index[:-1] - 1)
    y = pd.DataFrame(scores, index=codes, columns=ARMS).rank().to_numpy()
    sizes = pd.DataFrame([[float(caps[c][f]) for f in ("total", "float")] for c in codes])
    x = np.column_stack((np.ones(len(codes)), sizes.rank()))
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank < 3 or not np.isfinite(sizes.to_numpy()).all():
        raise ValueError("Undefined size controls")
    return pd.DataFrame(y - x @ beta, index=codes, columns=ARMS), pd.Series(
        persistence, index=codes
    )
