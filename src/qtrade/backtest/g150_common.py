"""Ex-post decomposition of invested notional. Never used to score a security."""

from __future__ import annotations

from math import comb

import numpy as np
import pandas as pd

GROUPS = ("industry", "size", "liquidity", "board")
COMPONENTS = ("market", *GROUPS, "remaining", "cost")


def rank_block(x: pd.Series) -> np.ndarray:
    if not np.isfinite(x).all():
        raise ValueError("Missing style inputs")
    p = (x.rank() - 0.5) / len(x)
    return np.column_stack([p, pd.get_dummies((10 * p).astype(int), dtype=float, drop_first=True)])


def explain(
    frame: pd.DataFrame,
    returns: np.ndarray,
    invested: np.ndarray,
    *,
    weighted: bool = False,
    impact: bool = False,
) -> pd.DataFrame:
    """Columns represent trading legs. Average all 24 orders without refitting permutations."""
    if returns.shape != invested.shape or returns.ndim != 2 or len(frame) != len(returns):
        raise ValueError("Unaligned universe")
    if (
        not np.isfinite(returns).all()
        or not np.isfinite(invested).all()
        or np.any(invested < 0)
        or not frame.index.is_unique
    ):
        raise ValueError("Invalid marks or duplicate tickers")
    w = frame.total.to_numpy(dtype=float) if weighted else np.ones(len(frame))
    if not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError("Invalid market weights")
    w = w / w.sum()
    market = w @ returns
    y = returns - market
    root = np.sqrt(w[:, None])
    blocks = [
        pd.get_dummies(frame.industry, drop_first=True, dtype=float).to_numpy(),
        rank_block(frame.total),
        rank_block(frame.impact if impact else frame.amount),
        pd.get_dummies(frame.board, drop_first=True, dtype=float).to_numpy(),
    ]
    blocks = [b - w @ b for b in blocks]
    count = len(blocks)
    fitted = {0: np.zeros(returns.shape[1])}
    for mask in range(1, 1 << count):
        x = np.column_stack([b for j, b in enumerate(blocks) if mask & (1 << j)])
        coef = np.linalg.lstsq(root * x, root * y, rcond=None)[0]
        fitted[mask] = np.sum((x @ coef) * invested, axis=0)
    result = {"market": market * invested.sum(axis=0)}
    for i, key in enumerate(GROUPS):
        bit = 1 << i
        result[key] = sum(
            (fitted[mask | bit] - value) / (count * comb(count - 1, mask.bit_count()))
            for mask, value in fitted.items()
            if not (mask & bit)
        )
    result["remaining"] = np.sum(y * invested, axis=0) - fitted[(1 << count) - 1]
    out = pd.DataFrame(result)
    np.testing.assert_allclose(
        out.sum(axis=1), np.sum(returns * invested, axis=0), rtol=0, atol=1e-5
    )
    return out


def market_dominates(summary: pd.DataFrame) -> bool:
    locked = summary.loc[summary.method.isin(["amount", "impact"])]
    if (
        set(zip(locked.period, locked.method, strict=True))
        != {(p, m) for p in ("feb", "ytd") for m in ("amount", "impact")}
        or len(locked) != 4
    ):
        raise ValueError("Missing episode or sensitivity")
    return bool(((locked.market < 0) & (locked.market < locked[list(GROUPS)].min(axis=1))).all())
