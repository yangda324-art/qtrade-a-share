"""Point-in-time W036 E and its non-interacting price controls."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.strategies.research_signal_alpha import historical_arrays

TERMS = ("raw", "percent")
MAIN = ("gap", "body", "relative_gap", "intraday")
GROUPS = ("above_up", "above_down", "below_up", "below_down")


def price_terms(o: pd.Series, c: pd.Series, ma: pd.Series) -> pd.DataFrame:
    """Both products in the previously frozen reverse-W036 orientation."""
    if not o.index.equals(c.index) or not o.index.equals(ma.index) or not o.index.is_unique:
        raise ValueError("Unaligned prices")
    if any(not np.isfinite(t).all() or (t <= 0).any() for t in (o, c, ma)):
        raise ValueError("Invalid price level")
    gap, body = o - ma, c - o
    rel, ret = o / ma - 1, c / o - 1
    return pd.DataFrame(
        dict(
            open_price=o,
            gap=gap,
            body=body,
            relative_gap=rel,
            intraday=ret,
            raw=gap * body,
            percent=rel * ret,
        )
    )


def positions(
    days: list[str], index: pd.Index, tape: dict, actions: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rebase the current and previous 200 closes to the same signal-date share units."""
    codes = list(index)
    returns, _ = historical_arrays(days, codes, tape, actions)
    linked = (1 + returns).cumprod(axis=0)
    bars = np.array([[tape[d][k]["close"] for k in codes] for d in days[1:]], dtype=float)
    scale = linked / linked[-1] * bars[-1] / bars
    linked_close = (bars * scale).round(10)
    opened = np.array([tape[days[-1]][k]["open"] for k in codes], dtype=float)
    o = pd.Series((opened * scale[-1]).round(10), index=index)
    c = pd.Series(linked_close[-1], index=index)
    current = pd.Series(linked_close[-200:].mean(axis=0), index=index)
    previous = pd.Series(linked_close[-201:-1].mean(axis=0), index=index)
    return price_terms(o, c, current), price_terms(o, c, previous)


def quadrants(price: pd.DataFrame) -> pd.Series:
    gap, body = price.gap, price.body
    if not np.isfinite(price[["gap", "body"]].to_numpy()).all():
        raise ValueError("Missing price classification")
    labels = np.select(
        [
            (gap > 0) & (body > 0),
            (gap > 0) & (body < 0),
            (gap < 0) & (body > 0),
            (gap < 0) & (body < 0),
        ],
        GROUPS,
        default="tie",
    )
    return pd.Series(labels, index=price.index)


def standard(frame: pd.DataFrame) -> pd.DataFrame:
    sd = frame.std(ddof=0)
    if not np.isfinite(frame.to_numpy()).all() or (sd < 1e-12).any():
        raise ValueError("Uninformative or missing feature")
    return (frame - frame.mean()) / sd


def design(price: pd.DataFrame, controls: pd.DataFrame, parts: pd.DataFrame) -> pd.DataFrame:
    """Daily cross-sectional transformation; no returns or fitted coefficients."""
    if not price.index.equals(controls.index) or not price.index.equals(parts.index):
        raise ValueError("Misaligned design")
    # The body rank already carries the information in B.
    fields = pd.concat(
        [controls, parts[["A", "C", "D"]], price[["open_price", *MAIN, *TERMS]]],
        axis=1,
        verify_integrity=True,
    )
    ranked = standard(fields.rank())
    square = standard(ranked[list(MAIN)] ** 2).add_suffix("_sq")
    return pd.concat([ranked.drop(columns=list(TERMS)), square, ranked[list(TERMS)]], axis=1)
