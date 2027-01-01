"""One additional opening for constrained new positions, not a new trading signal."""

from __future__ import annotations

from decimal import Decimal

from qtrade.backtest.size_robustness import capacity
from qtrade.execution.historical_account import number
from qtrade.execution.historical_batch import Demand, allocate
from qtrade.execution.historical_swing import SwingAccount
from qtrade.risk.research_rules import checked_open

ZERO = Decimal(0)


def retry_amount(
    day: str,
    code: str,
    row: dict | None,
    prior: dict | None,
    ex: set,
    budget: Decimal,
    quantity: int,
    fee: Decimal,
) -> Decimal:
    """Distinguish budget/slot constraints from rejected or unaffordable new orders."""
    if row is None or prior is None or (code, day) in ex or checked_open(code, day, "buy", row)[1]:
        return ZERO
    limit = capacity(code, prior)
    if not limit:
        return ZERO
    price = number(row["open"])
    left = budget - price * quantity - fee
    if left <= 0:
        return ZERO
    if quantity == limit:
        return left
    # Compare to the legal individual request; a normal odd cash remainder is not a shortfall.
    demand = Demand(price, budget, limit)
    individual = allocate(day, {code: demand}, budget, 1)[code]
    return left if quantity < individual else ZERO


def finish_basket(
    account: SwingAccount,
    rows: dict,
    prior: dict,
    ex: set,
    carry: dict,
    pending: set,
    funds: Decimal,
    slots: int,
    unit: Decimal,
    attempts: list,
) -> None:
    """Recheck the current gap, cash and remaining slots. Never roll over a second time."""
    from qtrade.backtest.batch_swing import _buy

    partial, new = {}, {}
    for code, remainder in carry.items():
        if code in pending:
            raise ValueError("Overlapping purchase and exit")
        held = account.quantity(code)
        if held:
            gap = unit - held * number(rows[code]["open"])
            partial[code] = max(ZERO, min(remainder, gap))
        else:
            new[code] = min(remainder, unit)
    # Existing partial fills already use a slot. A failed sale cannot create a spare slot.
    for batch, space in ((partial, len(partial)), (new, slots - len(account.active_cycles))):
        if not batch:
            continue
        start = len(attempts)
        cash = account.spendable
        _buy(account, rows, prior, ex, batch, funds, space, attempts, topup=True)
        funds -= cash - account.spendable
        if funds < 0 or len(account.active_cycles) > slots:
            raise ValueError("Exceeded retry capacity")
        for item in attempts[start:]:
            item["remainder"] = str(carry[item["code"]])
            item["delayed_entry"] = batch is new
