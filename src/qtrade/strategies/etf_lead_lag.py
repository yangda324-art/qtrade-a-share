"""Lagged activity ranks and the contemporaneous direction of a two-ETF basket."""

from __future__ import annotations

from datetime import time
from decimal import Decimal

from qtrade.data.research_etf_flow import FlowBar
from qtrade.data.research_etf_minutes import BAR_ENDS
from qtrade.strategies.etf_intraday_momentum import LOOKBACK

SLOTS = tuple(
    i
    for i, t in enumerate(BAR_ENDS)
    if time(9, 35) <= t <= time(11, 20) or time(13, 5) <= t <= time(14, 45)
)


def activity_groups(history: dict[str, list[Decimal]]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Rank by a common 20-day sum; the current session must not be included."""
    if len(history) < 5 or any(
        len(values) != LOOKBACK or any(not v.is_finite() or v <= 0 for v in values)
        for values in history.values()
    ):
        raise ValueError("Expected positive turnover amounts for each prior session")
    amounts = {s: sum(values) for s, values in history.items()}
    ordered = sorted(amounts, key=amounts.__getitem__, reverse=True)
    if any(amounts[ordered[i]] == amounts[ordered[i + 1]] for i in (1, -3)):
        raise ValueError("Ambiguous activity cutoff")
    return tuple(ordered[:2]), tuple(ordered[-2:])


def source_direction(a: FlowBar, b: FlowBar) -> int:
    """Sign of the mean simple return, without rounding two opposing moves."""
    if a.end != b.end or min(a.volume, b.volume, a.open, a.close, b.open, b.close) <= 0:
        raise ValueError("Expected simultaneous, traded bars")
    move = (a.close - a.open) * b.open + (b.close - b.open) * a.open
    return int(move > 0) - int(move < 0)
