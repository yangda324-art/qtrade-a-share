"""Isolated fixed cost scenarios over the existing historical corporate ledger."""
from __future__ import annotations

from decimal import Decimal

from qtrade.execution.historical_account import (
    CorporateAction,
    HistoricalAccount,
    historical_fee,
    number,
)


def scenario_fee(day: str, notional: Decimal, side: str, multiplier: int) -> Decimal:
    if type(multiplier) is not int or multiplier not in {1, 2}:
        raise ValueError("Only base/double cost scenarios are permitted")
    return historical_fee(day, notional, side) * multiplier


class CostScenarioAccount(HistoricalAccount):
    """Keep entitlements/taxes unchanged; multiply execution fees, including minima."""

    def __init__(self, initial_cash: Decimal, actions: list[CorporateAction], multiplier: int = 1) -> None:
        scenario_fee("2020-01-02", Decimal(1), "buy", multiplier)
        super().__init__(initial_cash, actions)
        self.multiplier = multiplier

    def trade(self, code: str, side: str, quantity: int, price: Decimal) -> None:
        price = number(price)
        value = quantity * price
        fee = scenario_fee(self.day, value, side, self.multiplier)
        extra = fee - historical_fee(self.day, value, side)
        if side == "buy" and value + fee > self.spendable:
            raise ValueError("insufficient spendable cash including stress fees")
        if side == "sell" and self.cash + value - fee < 0:
            raise ValueError("insufficient cash for stress sale fee")
        cycle = self.active_cycles.get(code)
        super().trade(code, side, quantity, price)
        cycle = self.active_cycles[code] if side == "buy" else cycle
        self.cash -= extra
        self.cycles[cycle]["buys" if side == "buy" else "sells"] += extra if side == "buy" else -extra
        self.journal[-1]["fee"] = str(fee)
