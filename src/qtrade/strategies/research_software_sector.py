"""Sector-local transforms of already archived factor ranks, with no target inputs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.strategies.research_neutral_target import PENALTIES


def local_ranks(ranks: np.ndarray) -> np.ndarray:
    """Preserve ties and the archive's zero missing sentinel in twice-midrank units."""
    if ranks.ndim != 2 or not len(ranks) or len(ranks) * 2 > np.iinfo(np.uint16).max:
        raise ValueError("Invalid rank section")
    frame = pd.DataFrame(ranks)
    return (2 * frame.where(frame > 0).rank(method="average")).fillna(0).to_numpy(np.uint16)


def size_controls(size: np.ndarray) -> np.ndarray:
    if size.ndim != 2 or size.shape[1] != 2 or not np.isfinite(size).all():
        raise ValueError("Missing size information")
    order = pd.DataFrame(size).rank(method="average").to_numpy()
    return (order - order.mean(axis=0)) / np.maximum(order.std(axis=0), 1e-12)


def ridge(gram: np.ndarray) -> tuple[np.ndarray, float]:
    """Solve only the previously fixed Ridge objective, without a model search."""
    n = len(gram) - 1
    if n < 1 or gram.shape != (n + 1, n + 1) or not np.isfinite(gram).all():
        raise ValueError("Invalid training moments")
    a = gram[:-1, :-1] + PENALTIES["ridge"][1] * np.eye(n)
    b = gram[:-1, -1]
    w = np.linalg.solve(a, b)
    error = float(np.max(np.abs(a @ w - b)))
    if not np.isfinite(error) or error > 1e-8:
        raise ValueError("Ridge stationarity check failed")
    return w, error
