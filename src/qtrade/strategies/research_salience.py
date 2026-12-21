"""Return salience at the signal close, without forward labels."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.strategies.research_signal_alpha import FACTORS, features, historical_arrays
from qtrade.strategies.research_volatility import remove_controls


def negative_salience(returns: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """One number per stock: equal-weighted return minus attention-weighted return."""
    if (
        returns.ndim != 2
        or returns.shape[0] != 20
        or reference.shape != (20,)
        or not np.isfinite(returns).all()
        or not np.isfinite(reference).all()
        or (returns <= -1).any()
        or (reference <= -1).any()
    ):
        raise ValueError("Expected 20 finite daily simple returns")
    m = reference[:, None]
    contrast = np.abs(returns - m) / (np.abs(returns) + np.abs(m) + 0.1)
    ranks = pd.DataFrame(contrast).rank(axis=0, ascending=False, method="average").to_numpy()
    weights = 0.7 ** (ranks - 1)
    weights /= weights.sum(axis=0)
    return returns.mean(axis=0) - (returns * weights).sum(axis=0)


def cross_section(
    days: list[str], history: dict, market: dict, actions: dict, caps: dict
) -> tuple[pd.Series, pd.DataFrame, pd.Series]:
    codes = sorted(caps)
    if len(codes) < 30 or any(
        cap["status"] != "ok"
        or cap["notice"] >= days[-1]
        or cap["effective"] > days[-1]
        or not 0 < cap["listed"] <= cap["shares"]
        for cap in caps.values()
    ):
        raise ValueError("Invalid historical cohort or shares")
    r, volume = historical_arrays(days, codes, history, actions)
    prices = np.array([market[d] for d in days[-121:]], dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Invalid market history")
    old = features(r, prices[1:] / prices[:-1] - 1, volume)
    controls = pd.DataFrame(old, index=codes).drop(columns=list(FACTORS))
    controls["turnover"] = volume.mean(axis=0) / np.array([caps[c]["listed"] for c in codes])
    for k in ("total", "float"):
        controls[k] = [float(caps[c][k]) for c in codes]
    # Preserve the stock's own extremes even in the no-market control.
    short = r[-20:]
    controls["maximum"] = short.max(axis=0)
    controls["minimum"] = short.min(axis=0)
    controls["skew"] = pd.DataFrame(short).skew().to_numpy()
    controls["no_market"] = negative_salience(short, np.zeros(20))
    if (
        controls.shape[1] != 13
        or not np.isfinite(controls.values).all()
        or (controls[["total", "float"]] <= 0).any().any()
    ):
        raise ValueError("Invalid control set")
    raw = pd.Series(negative_salience(short, short.mean(axis=1)), index=codes)
    ranks = controls.rank()
    return raw, ranks, remove_controls(raw.rank(), ranks)
