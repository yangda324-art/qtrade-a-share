"""Frozen SMC holding policy. Historical research only, not a broker strategy."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

HOLDING_RULES = {
    "initial_cash": 100000, "risk_fraction": "0.005", "capital_fraction": "0.15",
    "prior_volume_fraction": "0.01", "maximum_holding_sessions": 20,
    "profit_r": [2, 3], "trend_exit_sessions": 60,
    "same_bar_conflict": "stop_first", "exit_retry": "next_session_open_until_filled",
    "entry_expiry": "next_session_only", "pyramiding": False,
    "half_lot_policy": "round_down_legal_lot_skip_if_zero",
    "signal_order": "confirmation_date_then_code", "intraday_model": "daily_OHLC_not_tick_queue",
}


@dataclass
class Holding:
    entered: str
    entry_reference: Decimal
    stop: Decimal
    target2: Decimal
    target3: Decimal
    half_remaining: int
    sessions: int = 0
    half_done: bool = False
    pending: str | None = None
    coordinate_error: str | None = None

    def adjust_coordinates(self, ratio: Decimal, quantity_before: int, quantity_after: int) -> None:
        """Only price references change; account costs/fills remain in original units."""
        for field in ("entry_reference", "stop", "target2", "target3"):
            setattr(self, field, getattr(self, field) * ratio)
        if quantity_before and not self.half_done:
            self.half_remaining = self.half_remaining * quantity_after // quantity_before

    def trigger(self, low: Decimal, high: Decimal) -> str | None:
        if low <= self.stop:
            return "stop"
        if not self.half_done and high >= self.target2:
            return "target2"
        if high >= self.target3:
            return "target3"
        return None
