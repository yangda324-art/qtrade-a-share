"""Fixed recent-return admission check, after the original top-five selection."""
from __future__ import annotations

import math

from qtrade.strategies.research_monthly_momentum import MonthlyMomentumHistory

RECENT_SESSIONS = 21


def check_recent_entry(history: MonthlyMomentumHistory) -> dict:
    """Use causal signal-index endpoints; never raw ex-dividend price returns."""
    if len(history.values) < RECENT_SESSIONS + 1:
        return {"allowed": False, "return_21": None, "reason": "recent_window_unavailable"}
    first, last = history.values[-RECENT_SESSIONS - 1], history.values[-1]
    if not all(math.isfinite(v) and v > 0 for v in (first, last)):
        return {"allowed": False, "return_21": None, "reason": "recent_coordinate_invalid"}
    value = last / first - 1
    if not math.isfinite(value):
        return {"allowed": False, "return_21": None, "reason": "recent_coordinate_invalid"}
    return {"allowed": value > 0., "return_21": value,
            "reason": None if value > 0. else "recent_return_not_positive"}
