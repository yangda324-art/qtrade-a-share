"""Eligibility at the second close for the isolated G150 holding experiment."""

from __future__ import annotations

from decimal import Decimal

from qtrade.backtest.size_robustness import capacity
from qtrade.execution.historical_account import number
from qtrade.execution.historical_batch import Demand, allocate


def can_finish(day: str, code: str, prior: dict, row: dict, bought: int, left: Decimal) -> bool:
    """Only a capped D2 purchase can continue. No D3 data is available here."""
    if bought <= 0 or bought != capacity(code, prior) or left <= 0:
        return False
    limit = capacity(code, row)
    if not limit:
        return False
    price = number(row["close"])
    if price <= 0:
        raise ValueError("Missing closing reference")
    demand = Demand(price, left, int(left / price))
    full = allocate(day, {code: demand}, left, 1)[code]
    return 0 < full <= limit
