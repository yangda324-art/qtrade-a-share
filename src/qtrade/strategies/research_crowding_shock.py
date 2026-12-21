"""As-of crowding before the signal day's Amihud shock, without forward labels."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.strategies.research_leverage import CONTROLS
from qtrade.strategies.research_signal_alpha import historical_arrays

ADJUST = [
    *CONTROLS,
    "sh",
    "crowd",
    "shock",
    "excess",
    "surge",
    "high",
    "hit",
    "normal_impact",
    "abs_return",
    "amount_ratio",
]


def exposure(
    x: pd.DataFrame, previous_float: np.ndarray, amounts: np.ndarray, returns: np.ndarray
) -> pd.DataFrame:
    """Rows of history end on the signal; every denominator uses strictly earlier rows."""
    n = len(x)
    if (
        not n
        or not x.index.is_unique
        or amounts.shape != (61, n)
        or returns.shape != (21, n)
        or previous_float.shape != (n,)
    ):
        raise ValueError("Unexpected price or turnover panel")
    for v in (previous_float, amounts, x.debt.to_numpy()):
        if not np.isfinite(v).all() or (v <= 0).any():
            raise ValueError("Invalid scale or debt")
    if not np.isfinite(returns).all():
        raise ValueError("Missing daily return")
    z = x.loc[:, [*CONTROLS, "sh", "debt"]].copy()
    z["burden_pre"] = x.debt / previous_float
    z["days_pre"] = x.debt / amounts[:-1].mean(axis=0)
    z["crowd"] = (z.burden_pre.rank(pct=True) + z.days_pre.rank(pct=True)) / 2
    absolute = np.abs(returns)
    absolute[absolute < 1e-12] = 0
    impact = absolute / amounts[-21:]
    z["normal_impact"] = impact[:-1].mean(axis=0)
    if (z.normal_impact <= 0).any():
        raise ValueError("Zero impact baseline")
    z["abs_return"] = absolute[-1]
    z["amount_ratio"] = amounts[-1] / amounts[-21:-1].mean(axis=0)
    z["shock"] = impact[-1] / z.normal_impact
    z["excess"] = (z.crowd - z.crowd.median()).clip(lower=0)
    z["surge"] = np.log(z.shock.clip(lower=1))
    z["high"] = (z.excess > 0).astype(int)
    z["hit"] = (z.surge > 0).astype(int)
    z["interaction"] = z.excess * z.surge
    if not np.isfinite(z.to_numpy()).all():
        raise ValueError("Incomplete formation inputs")
    return z


def formation(
    days: list[str], prior: pd.DataFrame, caps: dict, tape: dict, actions: dict
) -> tuple[pd.DataFrame, list[str]]:
    if len(days) != 241 or days[-1] >= "2023" or days != sorted(set(days)):
        raise ValueError("Bad signal window")
    prev = days[-2]
    excluded = [c for c in prior.index if caps[c]["notice"] >= prev or caps[c]["effective"] > prev]
    x = prior.drop(excluded)
    names = x.index.tolist()
    amt = np.array([[tape[d][c]["amount"] for c in names] for d in days[-61:]], dtype=float)
    returns, _ = historical_arrays(days, names, tape, actions)
    if not np.allclose(returns[-1], x.signal_return, rtol=0, atol=1e-12) or not np.allclose(
        amt[1:].mean(axis=0), x.amount60, rtol=1e-12
    ):
        raise ValueError("History does not match prior snapshot")
    previous_float = np.array([float(caps[c]["listed"]) * tape[prev][c]["close"] for c in names])
    return exposure(x, previous_float, amt, returns[-21:]), excluded
