"""Ex-ante, time-of-day scaled drawdowns for the historical ETF study."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import time
from math import isfinite, sqrt
from statistics import fmean

from qtrade.data.research_etf_minutes import BAR_ENDS, EtfBar
from qtrade.strategies.etf_intraday_momentum import LOOKBACK, change_bp

SLOTS = tuple(
    BAR_ENDS.index(clock) for clock in (time(10), time(10, 30), time(11), time(13, 30), time(14))
)


def move(bars: Sequence[EtfBar]) -> float:
    """Only the three completed bars, excluding any change into the first open."""
    if len(bars) != 3 or bars[-1].end.time() not in {BAR_ENDS[i] for i in SLOTS}:
        raise ValueError("Expected a scheduled 15-minute interval")
    if any(b.volume <= 0 or min(b.open, b.close) <= 0 for b in bars) or any(
        a.end != b.start for a, b in zip(bars[:-1], bars[1:], strict=True)
    ):
        raise ValueError("Missing or invalid shock measurement bars")
    return change_bp(bars[0].open, bars[-1].close)


def threshold(history: Sequence[float]) -> float:
    """Threshold in bp, calibrated only from the preceding 20 matching intervals."""
    if len(history) != LOOKBACK or not all(map(isfinite, history)):
        raise ValueError("Missing clock history")
    return max(10.0, 2 * sqrt(fmean(x * x for x in history)))
