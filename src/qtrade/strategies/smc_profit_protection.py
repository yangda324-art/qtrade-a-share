"""Single frozen historical experiment: close at +1R arms next-session entry stop."""
from __future__ import annotations

from decimal import Decimal

from qtrade.execution.historical_account import number
from qtrade.strategies.smc_holding import Holding

PROTECTION_RULE = {
    "name": "close_1r_entry_stop_v1", "activation_r": 1,
    "observation": "valid_close", "effective": "next_exchange_session",
    "protected_level": "entry_reference_not_fee_adjusted",
    "skip_pending_exits": True, "targets_recomputed": False,
    "guaranteed_net_breakeven": False,
}


def protect_at_close(holding: Holding, close: Decimal) -> dict | None:
    """Call only AFTER all current-day executions/exit decisions are complete."""
    close = number(close)
    if close <= 0:
        raise ValueError("invalid protection close")
    if holding.coordinate_error or holding.pending is not None or holding.stop >= holding.entry_reference:
        return None
    initial_r = (holding.target2 - holding.entry_reference) / 2
    if initial_r <= 0:
        raise ValueError("invalid frozen target geometry")
    activation_price = holding.entry_reference + initial_r
    if close < activation_price:
        return None
    event = {"entry_reference": str(holding.entry_reference), "old_stop": str(holding.stop),
             "new_stop": str(holding.entry_reference), "initial_r_current_coordinates": str(initial_r),
             "activation_price": str(activation_price), "observed_close": str(close),
             "target2": str(holding.target2), "target3": str(holding.target3)}
    holding.stop = holding.entry_reference
    return event
