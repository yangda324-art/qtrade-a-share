"""One as-of cross-section of financing debt relative to float and trading capacity."""

from __future__ import annotations

import numpy as np
import pandas as pd

CONTROLS = [
    "total",
    "floating",
    "amount60",
    "turnover",
    "ret20",
    "vol20",
    "beta120",
    "ret5",
    "signal_return",
    "debt_change",
    "b1",
    "divergence",
]


def formation(prior: pd.DataFrame, old: dict, latest: dict) -> pd.DataFrame:
    if not prior.index.is_unique or prior.empty:
        raise ValueError("Invalid original sample")
    x = prior.rename(columns={"score": "divergence"}).copy()
    for table, col, expected in [(old, "debt0", "buy0"), (latest, "debt", "buy1")]:
        if not set(x.index) <= table.keys():
            raise ValueError("Unmatched financing balance")
        x[col], buy = np.array([table[c] for c in x.index], dtype=float).T
        if not np.array_equal(buy, x[expected]):
            raise ValueError("Inconsistent financing purchase")
    if (x[["debt0", "debt", "floating", "amount60"]] <= 0).any().any():
        raise ValueError("Nonpositive debt or scale")
    x["turnover"] = x.amount60 / x.floating
    x["debt_change"] = x.debt / x.debt0 - 1
    x["burden"] = x.debt / x.floating
    x["days"] = x.debt / x.amount60
    x["crowding"] = (x.burden.rank(pct=True) + x.days.rank(pct=True)) / 2
    locked = x[["sh", *CONTROLS, "debt", "burden", "days", "crowding"]]
    if not np.isfinite(locked.to_numpy()).all():
        raise ValueError("Incomplete financing panel")
    return locked
