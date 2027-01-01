"""Short-government-yield benchmark for two funded research sleeves."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.strategies import research_sleeve_mpt as mpt


def benchmark(days: pd.DatetimeIndex, rates: pd.Series) -> pd.DataFrame:
    """A quote published after the interval's opening close is not usable."""
    for index in (days, rates.index):
        if (
            not isinstance(index, pd.DatetimeIndex)
            or index.hasnans
            or index.tz is not None
            or not index.equals(index.normalize())
            or not index.is_unique
            or not index.is_monotonic_increasing
        ):
            raise ValueError("Expected distinct local dates in order")
    if (
        len(days) < 3
        or rates.empty
        or rates.index[-1] > days[-1]
        or not rates.between(0, 0.1, inclusive="neither").all()
    ):
        raise ValueError("Invalid yield series")
    start = days[:-1]
    idx = rates.index.searchsorted(start, side="left") - 1
    usable = idx >= 0
    if not usable.any() or (~usable).sum() > 1:
        raise ValueError("No prior yield for the first intervals")
    dates = rates.index[idx[usable]]
    ends = days[1:][usable]
    starts = start[usable]
    ages = (starts - dates).days
    if ages.max() > 14 or ages.min() < 1:
        raise ValueError("Stale or unavailable yield")
    elapsed = (ends - starts).days
    quoted = rates.loc[dates].to_numpy()
    frame = pd.DataFrame(
        {
            "start": starts,
            "quote_date": dates,
            "age_days": ages,
            "annual_yield": quoted,
            "days": elapsed,
            "rf": quoted * elapsed / 365,
        },
        index=ends,
    )
    frame.index.name = "date"
    return frame


def allocation(mu: np.ndarray, cov: np.ndarray, rf: float) -> dict:
    """Static CAL; a mathematical tangent outside the mandate is not investible."""
    premium = np.asarray(mu, dtype=float) - rf
    weights = mpt.solve(premium, cov)
    direction = np.linalg.solve(cov, premium)
    if direction.sum() <= 0:
        raise ValueError("No finite upper-frontier tangency with positive slope")
    tangent = float(direction[0] / direction.sum())
    long_only = mpt.solve(premium, cov, (0, 1))["msr"]
    points = {}
    for name, w in (("tangent", tangent), ("long_only", long_only), *weights.items()):
        stats = mpt.point(w, mu, cov)
        points[name] = dict(
            g150=w,
            lowvol=1 - w,
            mean=stats["mean"],
            vol=stats["vol"],
            sharpe=(stats["mean"] - rf) / stats["vol"],
        )
    return dict(rf=rf, weights=weights, points=points)


def performance(net: pd.Series, rf: pd.Series) -> dict:
    """Matched dates only. Neither add yield to cash nor change the trading P&L."""
    if (
        not net.index.equals(rf.index)
        or len(net) < 2
        or not net.index.is_unique
        or not np.isfinite(net).all()
        or not np.isfinite(rf).all()
    ):
        raise ValueError("Unpaired observations")
    excess = net - rf
    if net.std() <= 0 or excess.std() <= 0:
        raise ValueError("Undefined risk")
    return dict(
        pairs=len(net),
        annual_rf=float(rf.mean() * 252),
        benchmark=float((1 + rf).prod() - 1),
        annual_premium=float(excess.mean() * 252),
        matched_zero=float(net.mean() / net.std() * np.sqrt(252)),
        sharpe=float(excess.mean() / excess.std() * np.sqrt(252)),
    )
