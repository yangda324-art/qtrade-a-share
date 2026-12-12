"""One fixed monthly momentum candidate, using causal corporate-action coordinates."""
from __future__ import annotations

import calendar
import math
from collections import deque
from datetime import date

from qtrade.strategies.research_momentum import MomentumHistory

RULES = {"lookback": 252, "skip_recent": 21, "entry_return_strictly_above": 0.,
         "decision_frequency": "exchange_month_end", "exit": "not_in_month_end_top_five",
         "max_positions": 5, "entry_weight": .15, "new_risk_exposure_cap": .75,
         "prior_volume_fraction": .01, "initial_cash": 100000,
         "pyramiding": False, "entry_expiry": "next_session_only",
         "replace_failed_entry_with_lower_rank": False,
         "exit_retry": "daily_until_filled_no_cancel_on_recovery"}


def month_end_sessions(sessions: list[str]) -> set[str]:
    """Use the exchange calendar, never a stock's final available bar as month end."""
    if not sessions or sessions != sorted(set(sessions)):
        raise ValueError("Invalid ordered calendar")
    ends = {a for a, b in zip(sessions[:-1], sessions[1:], strict=True) if a[:7] != b[:7]}
    last = date.fromisoformat(sessions[-1])
    # An incomplete final calendar month is not automatically a decision date.
    if last.day == calendar.monthrange(last.year, last.month)[1]:
        ends.add(sessions[-1])
    return ends


class MonthlyMomentumHistory:
    """The shared coordinate checks are reused; none of the daily MA intents are used."""

    def __init__(self, code: str) -> None:
        self.coordinate = MomentumHistory(code)
        self.values: deque[float] = deque(maxlen=RULES["lookback"] + 1)

    def update(self, day: str, row: dict | None, event: dict | None = None) -> dict:
        observed = self.coordinate.update(day, row, event)
        result = {"eligible": False, "score": None, "reason": None,
                  "coordinate_unknown": observed["coordinate_unknown"]}
        value = observed["signal_value"]
        if value is None or observed["reason"] not in {None, "warmup"}:
            self.values.clear()
            result["reason"] = observed["reason"] or "invalid_coordinate"
            return result
        self.values.append(value)
        if len(self.values) != RULES["lookback"] + 1:
            result["reason"] = "monthly_warmup"
            return result
        score = self.values[-1 - RULES["skip_recent"]] / self.values[0] - 1
        if not math.isfinite(score):
            result["reason"] = "invalid_monthly_score"
            return result
        result["score"] = score
        result["eligible"] = row["vendor_is_st"] == "0" and score > 0.
        return result


def select_monthly(state: dict[str, dict], day: str, delistings: dict[str, str]) -> list[tuple[str, float]]:
    """Freeze top five including existing holdings; failed fills never promote rank six."""
    ranked = [(c, s["score"]) for c, s in state.items() if s["eligible"]
              and (c not in delistings or day < delistings[c])]
    return sorted(ranked, key=lambda pair: (-pair[1], pair[0]))[:RULES["max_positions"]]
