"""Historical market response delay, formed only from complete trailing windows."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.strategies.research_salience import negative_salience
from qtrade.strategies.research_signal_alpha import features, historical_arrays
from qtrade.strategies.research_volatility import low_risk, remove_controls

BASE = (
    "total",
    "float",
    "ret",
    "turnover",
    "vol",
    "down_freq",
    "proximity",
    "beta",
    "downside",
    "maximum",
    "minimum",
    "skew",
    "no_market",
)
OLD = (*BASE, "salience", "recency", "down_volume", "down_beta", "amihud", "vol60", "idio60")


def price_delay(r: np.ndarray, market: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """D1 and its two R-squared values, with time in rows and stocks in columns."""
    if (
        r.ndim != 2
        or r.shape[0] != 240
        or not r.shape[1]
        or market.shape != (240,)
        or any(not np.isfinite(a).all() or (a <= -1).any() for a in (market, r))
    ):
        raise ValueError("Require 240 complete daily simple returns")
    m = np.prod((1 + market).reshape(48, 5), axis=1) - 1
    stock = np.prod((1 + r).reshape(48, 5, -1), axis=1) - 1
    # Center after lag alignment so both fits include an intercept on the same sample.
    x = np.column_stack([m[4 - lag : 48 - lag] for lag in range(5)])
    x -= x.mean(axis=0)
    y = stock[4:] - stock[4:].mean(axis=0)
    total = np.sum(y * y, axis=0)
    if (total < 1e-16).any():
        raise ValueError("Constant stock returns")
    coef, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank != 5:
        raise ValueError("Degenerate market history")
    current = (x[:, 0] @ y) ** 2 / ((x[:, 0] @ x[:, 0]) * total)
    full = np.sum((x @ coef) ** 2, axis=0) / total
    if (
        not np.isfinite(full).all()
        or (full <= 1e-12).any()
        or (full > 1 + 1e-10).any()
        or (current > full + 1e-10).any()
    ):
        raise ValueError("Invalid nested R-squared values")
    return np.clip(1 - current / full, 0, 1), current, full


def cross_section(
    days: list[str], history: dict, market: dict, actions: dict, caps: dict
) -> tuple[pd.Series, pd.DataFrame, pd.Series, np.ndarray]:
    codes = sorted(caps)
    if len(codes) < 30 or any(
        a["status"] != "ok"
        or a["notice"] >= days[-1]
        or a["effective"] > days[-1]
        or not 0 < a["listed"] <= a["shares"]
        for a in caps.values()
    ):
        raise ValueError("Unavailable historical capital")
    r, volume = historical_arrays(days, codes, history, actions)
    index = np.asarray([market[d] for d in days], dtype=float)
    amounts = np.array([[history[d][c]["amount"] for c in codes] for d in days[-60:]], dtype=float)
    if any(not np.isfinite(a).all() or (a <= 0).any() for a in (index, amounts)):
        raise ValueError("Invalid benchmark or traded amounts")
    m = index[1:] / index[:-1] - 1
    delay, current, full = price_delay(r, m)
    old = pd.DataFrame(features(r, m[-120:], volume), index=codes)
    old["turnover"] = volume.mean(axis=0) / np.array([caps[c]["listed"] for c in codes])
    for field in ("total", "float"):
        old[field] = [float(caps[c][field]) for c in codes]
    short = r[-20:]
    old["maximum"] = short.max(axis=0)
    old["minimum"] = short.min(axis=0)
    old["skew"] = pd.DataFrame(short).skew().to_numpy()
    old["no_market"] = negative_salience(short, np.zeros(20))
    old["salience"] = negative_salience(short, short.mean(axis=1))
    old["amihud"] = (np.abs(r[-60:]) / amounts).mean(axis=0)
    old[["vol60", "idio60"]] = -low_risk(r[-60:], m[-60:])[:, [0, 2]]
    if (
        set(old) != set(OLD)
        or not np.isfinite(old.values).all()
        or (old[["total", "float"]] <= 0).any().any()
    ):
        raise ValueError("Unexpected historical controls")
    raw = pd.Series(delay, index=codes)
    controls = old[list(OLD)].assign(current_r2=current).rank()
    score = remove_controls(raw.rank(), controls)
    return raw, controls, score, np.column_stack([current, full])
