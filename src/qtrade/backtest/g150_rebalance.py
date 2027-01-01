"""Rebalance a frozen historical G150 basket in the isolated research ledger only."""

from __future__ import annotations

from decimal import Decimal

from qtrade.execution.historical_account import number
from qtrade.execution.historical_swing import SwingAccount
from qtrade.risk.research_rules import checked_open, sell_quantity

ZERO = Decimal(0)


def validate(schedule: dict, weights: dict) -> None:
    if set(weights) != {d for d, v in schedule.items() if v}:
        raise ValueError("Missing allocation")
    for d, row in weights.items():
        w = [number(x) for x in row.values()]
        if (
            set(row) != set(schedule[d])
            or len(w) != 20
            or abs(sum(w) - Decimal(".80")) > Decimal("1e-9")
            or min(w) < Decimal(".019999999")
            or max(w) > Decimal(".060000001")
        ):
            raise ValueError("Invalid portfolio weights")


def gaps(account: SwingAccount, rows: dict, budgets: dict, endings: dict) -> tuple:
    add, reduce = {}, {}
    for c, target in budgets.items():
        if endings.get(c, "9999") <= account.day:
            continue
        held = account.quantity(c)
        gap = target - held * number(rows[c]["open"]) if held else target
        if gap > 0:
            add[c] = gap
        elif gap < 0:
            reduce[c] = target
    return add, reduce


def trim(account: SwingAccount, rows: dict, prior: dict, reductions: dict, attempts: list) -> None:
    """Retry only the still-excess amount. Never turn a partial sale into liquidation."""
    day = account.day
    for c, target in sorted(reductions.items()):
        price = number(rows[c]["open"])
        held = account.quantity(c)
        excess = max(0, int((held * price - target) / price))
        lot = sell_quantity(c, excess, held, held, held)
        if not lot:
            del reductions[c]
            continue
        _, reason = checked_open(c, day, "sell", rows[c])
        prev = prior[c]
        cap = 0
        if prev["vendor_trade_status"] == "1" and not prev["observed_activity_blocked"]:
            cap = int(number(prev["volume"]) // 100)
        q = 0 if reason else sell_quantity(c, excess, account.available(c), held, cap)
        if q:
            account.trade(c, "sell", q, price)
        if q == lot:
            del reductions[c]
        attempts.append(
            dict(
                date=day,
                code=c,
                side="sell",
                quantity=q,
                trim=True,
                target=str(target),
                pending=c in reductions,
                reason=None if q else reason or "quantity_or_lock",
            )
        )


def buy_gaps(
    account: SwingAccount,
    rows: dict,
    prior: dict,
    ex: set,
    orders: dict,
    funds: Decimal,
    slots: int,
    attempts: list,
    *,
    retry: dict | None = None,
) -> dict:
    """Existing names consume no additional slots. Do not credit this open's sales."""
    from qtrade.backtest.batch_swing import _buy

    additions = {c: b for c, b in orders.items() if account.quantity(c)}
    new = {c: b for c, b in orders.items() if c not in additions}
    carry = {}
    for batch, space in ((additions, len(additions)), (new, slots - len(account.active_cycles))):
        if not batch:
            continue
        cash = account.spendable
        offset = len(attempts)
        carry.update(
            _buy(account, rows, prior, ex, batch, funds, space, attempts, topup=retry is not None)
        )
        funds -= cash - account.spendable
        if funds < 0 or len(account.active_cycles) > slots:
            raise ValueError("Overcommitted buying power or slots")
        for item in attempts[offset:]:
            c = item["code"]
            item.update(budget=str(batch[c]), retained=batch is additions)
            if retry is not None:
                item.update(remainder=str(retry[c]), delayed_entry=batch is new)
    return carry
