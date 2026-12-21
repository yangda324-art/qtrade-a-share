"""Daily broker research signals. Higher signed scores are preferred."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.strategies.research_signal_alpha import historical_arrays
from qtrade.strategies.research_volatility import remove_controls

FACTORS = ("amplitude", "upper", "lower", "ubl")


def _scaled(shadow: np.ndarray) -> np.ndarray:
    means = np.lib.stride_tricks.sliding_window_view(shadow, 5, axis=0).mean(axis=-1)
    return np.divide(shadow[4:], means, out=np.full_like(means, np.nan), where=means > 0)


def components(bars: np.ndarray, returns: np.ndarray) -> np.ndarray:
    """24 x names x OHLC and aligned economic returns, ending on the signal date."""
    if bars.ndim != 3 or bars.shape != (24, bars.shape[1], 4) or returns.shape != bars.shape[:2]:
        raise ValueError("Expected 24 aligned bars")
    opened, high, low, close = bars.astype(float).transpose(2, 0, 1)
    if (
        not np.isfinite(bars).all()
        or not np.isfinite(returns).all()
        or (returns <= -1).any()
        or (low <= 0).any()
        or (high < np.maximum(opened, close)).any()
        or (low > np.minimum(opened, close)).any()
    ):
        raise ValueError("Invalid OHLC or return")
    linked = np.cumprod(1 + returns, axis=0)
    # Ex-date scaling cancels in H/L but not in the shadow moving averages.
    scale = linked / close
    order = np.argsort(linked[-20:].round(12), axis=0, kind="stable")
    ranges = np.take_along_axis((high / low - 1)[-20:], order, axis=0)
    amplitude = ranges[-5:].mean(axis=0) - ranges[:5].mean(axis=0)
    upper = _scaled((high - np.maximum(opened, close)) * scale)
    lower = _scaled((close - low) * scale)
    return np.column_stack((amplitude, upper.std(axis=0, ddof=1), lower.mean(axis=0)))


def signed_scores(raw: pd.DataFrame) -> pd.DataFrame:
    complete = raw.dropna()
    if len(complete) < 20 or not np.isfinite(complete.values).all() or (complete.total <= 0).any():
        raise ValueError("Insufficient coverage or invalid size")
    size = np.log(complete[["total"]])
    residuals = complete[["upper", "lower"]].apply(lambda s: remove_controls(s, size))
    ubl = ((residuals - residuals.mean()) / residuals.std(ddof=0)).sum(axis=1)
    return -complete[list(FACTORS[:3])].assign(ubl=ubl)


def cross_section(
    days: list[str], caps: dict, tape: dict, actions: dict
) -> tuple[pd.DataFrame, list[str]]:
    codes = sorted(caps)
    for c in codes:
        a = caps[c]
        if a["status"] != "ok" or a["notice"] >= days[-1] or a["effective"] > days[-1]:
            raise ValueError("Unavailable market cap")
    returns, _ = historical_arrays(days, codes, tape, actions)
    rows = [[tape[d][c] for c in codes] for d in days[-24:]]
    if any(
        r["vendor_trade_status"] != "1" or r["observed_activity_blocked"]
        for day in rows
        for r in day
    ):
        raise ValueError("Non-trading bar in active window")
    bars = np.array(
        [[[r[k] for k in ("open", "high", "low", "close")] for r in day] for day in rows]
    )
    raw = pd.DataFrame(components(bars, returns[-24:]), index=codes, columns=FACTORS[:3])
    raw["total"] = [float(caps[c]["total"]) for c in codes]
    scores = signed_scores(raw)
    return scores, sorted(set(codes) - set(scores.index))
