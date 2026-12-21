"""Cross-sectional ETF study. Only complete, same-clock morning observations."""

from __future__ import annotations

from math import isfinite
from statistics import fmean

from qtrade.data.research_etf_flow import FlowBar
from qtrade.strategies.etf_intraday_momentum import Opening, change_bp

PEERS = {
    "health": (
        "513060.SH",
        "159570.SZ",
        "513120.SH",
        "520880.SH",
        "520500.SH",
        "159892.SZ",
        "520700.SH",
        "159506.SZ",
        "159316.SZ",
    ),
    "tech": (
        "513130.SH",
        "159262.SZ",
        "513040.SH",
        "513330.SH",
        "159131.SZ",
        "513980.SH",
        "520980.SH",
    ),
}
ARMS = ("leaders", "laggards")


def opening_move(first_six: tuple[FlowBar, ...]) -> float | None:
    if any(bar.volume <= 0 for bar in first_six):
        return None
    morning = Opening.measure(first_six)
    return change_bp(morning.opened, morning.close)


def select(moves: dict[str, float | None]) -> dict:
    """Leave both portfolios in cash if the theme cannot be split fairly."""
    if len(moves) < 5:
        raise ValueError("Need two tails and at least one middle ETF")
    empty = {"leaders": (), "laggards": (), "relative": {}}
    valid = {s: x for s, x in moves.items() if x is not None and isfinite(x)}
    if len(valid) != len(moves):
        return {**empty, "skip": "missing_opening"}
    mean = fmean(valid.values())
    relative = {s: x - mean for s, x in valid.items()}
    ordered = sorted(valid, key=valid.__getitem__)
    if valid[ordered[1]] == valid[ordered[2]] or valid[ordered[-2]] == valid[ordered[-3]]:
        return {**empty, "relative": relative, "skip": "cutoff_tie"}
    return {
        "relative": relative,
        "leaders": tuple(ordered[-2:]),
        "laggards": tuple(ordered[:2]),
        "skip": None,
    }
