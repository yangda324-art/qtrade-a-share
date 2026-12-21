"""Historical ETF clock surprise, observable at 10:30 Shanghai time."""

from __future__ import annotations

from datetime import date
from math import isfinite, log

from qtrade.data.research_etf_flow import FlowBar
from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI
from qtrade.strategies.etf_intraday_momentum import LOOKBACK, change_bp


def observe(
    morning: tuple[FlowBar, ...], history: list[tuple[date, float, float]]
) -> tuple[float, float]:
    """Return the second half-hour move (bp) and log relative volume surprise."""
    if tuple(b.end.time() for b in morning) != BAR_ENDS[:12]:
        raise ValueError("Need only the first twelve bars")
    today = morning[0].end.date()
    if any(b.end.tzinfo != SHANGHAI or b.end.date() != today or b.volume <= 0 for b in morning):
        raise ValueError("Incomplete morning")
    days = [d for d, _, _ in history]
    if len(days) != LOOKBACK or days != sorted(set(days)) or days[-1] >= today:
        raise ValueError("Expected 20 strictly earlier sessions")
    if any(not (p > 0 and q > 0 and p + q <= 1) for _, p, q in history):
        raise ValueError("Invalid prior volume shares")
    v1 = sum(b.volume for b in morning[:6])
    v2 = sum(b.volume for b in morning[6:])
    # Ratio of two average shares, not the average of the daily ratios.
    expected = sum(q for _, _, q in history) / sum(p for _, p, _ in history)
    r = change_bp(morning[6].open, morning[-1].close)
    a = log((v2 / v1) / expected)
    if not isfinite(r) or not isfinite(a):
        raise ValueError("Invalid price or volume")
    return r, a
