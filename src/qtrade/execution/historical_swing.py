"""Isolated A-share historical cost overlay. No broker or live order path."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

from qtrade.execution.historical_account import (
    CENT,
    CorporateAction,
    HistoricalAccount,
    historical_fee,
)

D = Decimal


def costs(day: str, value: Decimal, side: str) -> dict[str, Decimal]:
    stamp = D("0.001") if day < "2023-08-28" else D("0.0005")
    transfer = D("0.00002") if day < "2022-04-29" else D("0.00001")
    return {
        name: x.quantize(CENT, rounding=ROUND_HALF_UP)
        for name, x in {
            "commission": max(D(5), value * D(".0001")),
            "slippage": value * D(".00015"),
            "transfer": value * transfer,
            "stamp": value * stamp if side == "sell" else D(0),
        }.items()
    }


class SwingAccount(HistoricalAccount):
    """Keep the existing entitlement, cash and T+1 ledger; reconcile costs per fill."""

    def __init__(
        self, initial_cash: Decimal, actions: list[CorporateAction], *, cost_multiplier: int = 1
    ) -> None:
        if type(cost_multiplier) is not int or cost_multiplier not in (1, 2):
            raise ValueError("Unsupported historical cost scenario")
        super().__init__(initial_cash, actions)
        self.cost_multiplier = cost_multiplier

    def fill_costs(self, value: Decimal, side: str) -> dict[str, Decimal]:
        parts = costs(self.day, value, side)
        return {key: x * self.cost_multiplier for key, x in parts.items()}

    def trade(self, code: str, side: str, quantity: int, price: Decimal) -> None:
        value = price * quantity
        parts = self.fill_costs(value, side)
        total = sum(parts.values())
        delta = total - historical_fee(self.day, value, side)
        if side == "buy" and value + total > self.spendable:
            raise ValueError("Insufficient cash for execution costs")
        if side == "sell" and self.cash + value < total:
            raise ValueError("Insufficient cash for sale fees")
        index = self.active_cycles.get(code)
        super().trade(code, side, quantity, price)
        cycle = self.cycles[self.active_cycles[code] if side == "buy" else index]
        self.cash -= delta
        cycle["buys" if side == "buy" else "sells"] += delta if side == "buy" else -delta
        self.journal[-1].update(fee=str(total), costs={k: str(v) for k, v in parts.items()})
