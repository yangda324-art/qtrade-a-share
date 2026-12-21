"""Simultaneously size one historical opening basket, without a queue advantage."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256

from qtrade.execution.historical_account import historical_fee
from qtrade.execution.historical_swing import costs
from qtrade.risk.research_rules import buy_quantity


@dataclass(frozen=True)
class Demand:
    price: Decimal
    budget: Decimal
    capacity: int


def _reserve(day: str, order: Demand, quantity: int) -> Decimal:
    if not quantity:
        return Decimal(0)
    value = order.price * quantity
    # The parent ledger checks its own fee before SwingAccount books the actual one.
    return value + max(historical_fee(day, value, "buy"), sum(costs(day, value, "buy").values()))


def _affordable(code: str, day: str, order: Demand, amount: Decimal) -> int:
    size = buy_quantity(code, min(order.capacity, int(amount / order.price)))
    while size and _reserve(day, order, size) > amount:
        size = buy_quantity(code, size - 100)
    return size


def allocate(day: str, orders: dict[str, Demand], funds: Decimal, slots: int) -> dict[str, int]:
    """Capped pro rata followed by discrete lots; return all codes including zeroes."""
    if funds < 0 or slots < 0:
        raise ValueError("Negative account headroom")
    result = dict.fromkeys(sorted(orders), 0)
    priority = {c: sha256(f"{day}:{c}".encode()).digest() for c in result}
    maxima = {}
    for c in result:
        order = orders[c]
        if order.price <= 0 or order.budget < 0 or order.capacity < 0:
            raise ValueError("Invalid demand")
        limit = _affordable(c, day, order, min(order.budget, funds))
        if limit:
            maxima[c] = limit
    eligible = sorted(maxima, key=priority.get)[:slots]
    active = eligible.copy()
    available = funds
    while active:
        scale = min(Decimal(1), available / sum(orders[c].budget for c in active))
        capped = [
            c for c in active if _reserve(day, orders[c], maxima[c]) <= scale * orders[c].budget
        ]
        if not capped:
            for c in active:
                result[c] = _affordable(c, day, orders[c], scale * orders[c].budget)
            break
        for c in capped:
            result[c] = maxima[c]
            available -= _reserve(day, orders[c], maxima[c])
            active.remove(c)

    left = funds - sum(_reserve(day, orders[c], result[c]) for c in eligible)
    if left < 0:
        raise ValueError("Overcommitted batch")
    # A first STAR allocation needs at least 200 shares. Charge the minimum fee
    # once per fill, not once for each marginal lot used to plan that fill.
    while left > 0:
        choices = []
        for c in eligible:
            qty = result[c]
            if qty == maxima[c]:
                continue
            next_qty = qty + 100 if buy_quantity(c, qty + 100) else qty + 200
            spent = _reserve(day, orders[c], qty)
            extra = _reserve(day, orders[c], next_qty) - spent
            if next_qty <= maxima[c] and extra <= left:
                choices.append((spent / orders[c].budget, priority[c], c, next_qty, extra))
        if not choices:
            break
        _, _, c, result_qty, extra = min(choices)
        result[c] = result_qty
        left -= extra
    return result
