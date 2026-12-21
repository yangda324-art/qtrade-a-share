"""Morning direction vs. the same ETF's later, unhedged price return."""

from __future__ import annotations

from datetime import time

import numpy as np

from qtrade.backtest.etf_gap_reversal import _score
from qtrade.backtest.etf_momentum_stats import _slope, blocks, daily_mean
from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI, EtfBar
from qtrade.strategies.etf_intraday_momentum import change_bp

MORNING = BAR_ENDS.index(time(11, 30))
ENTRY = BAR_ENDS.index(time(13, 10))
END = BAR_ENDS.index(time(14, 55))


def observation(bars: tuple[EtfBar, ...]) -> tuple[float, float]:
    if tuple(b.end.time() for b in bars) != BAR_ENDS or any(
        b.end.tzinfo != SHANGHAI or b.end.date() != bars[0].end.date() for b in bars
    ):
        raise ValueError("Expected one full Shanghai session")
    prices = (bars[0].open, bars[MORNING].close, bars[ENTRY].open, bars[END].close)
    if any(not p.is_finite() or p <= 0 for p in prices):
        raise ValueError("Missing half-day price")
    return change_bp(prices[0], prices[1]), change_bp(prices[2], prices[3])


def evaluate(morning: np.ndarray, afternoon: np.ndarray, stage: str) -> dict:
    if (
        stage not in ("train", "validation", "review")
        or morning.ndim != 2
        or morning.shape != afternoon.shape
        or len(morning) < 2
        or not morning.size
        or not np.isfinite(morning).all()
        or not np.isfinite(afternoon).all()
    ):
        raise ValueError("Invalid half-day panel")
    n = len(morning)
    draws = blocks(n)
    # Shared date multiplicities: point, bootstrap samples, leave-one-date-out.
    weights = np.zeros((1 + len(draws) + n, n))
    weights[0] = 1
    np.add.at(weights, (np.arange(1, len(draws) + 1)[:, None], draws), 1)
    weights[-n:] = 1 - np.eye(n)

    # In the older sign scorer, 'low' is the bullish signal, 'high' bearish.
    stats = _score(np.sign(morning), afternoon, weights)
    stats["bull_bp"] = stats.pop("low_bp")
    stats["bear_bp"] = stats.pop("high_bp")
    counts = stats["counts_up_flat_down"]
    counts["bull"] = counts.pop("low")
    counts["bear"] = counts.pop("high")
    ba = stats["ba"]
    bound = ba["value"] if stage == "validation" else (ba["ci95"] or [None])[0]
    tests = {
        "direction": bound is not None and bound > 0.5,
        "positive_bull": (stats["bull_bp"]["value"] or 0) > 0,
        "positive_difference": (stats["spread_bp"]["value"] or 0) > 0,
    }
    return {
        "days": n,
        "observations": morning.size,
        "unconditional_bp": daily_mean(afternoon.mean(axis=1)),
        "slope": _slope(morning, afternoon, draws),
        "checks": tests,
        "passed": all(tests.values()),
        **stats,
    }
