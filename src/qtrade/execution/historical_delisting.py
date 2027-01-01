"""Noncash delisting marks for new historical A-share studies only."""

from decimal import ROUND_HALF_UP, Decimal

from qtrade.execution.historical_account import CENT, number
from qtrade.execution.historical_swing import SwingAccount

RATIO = Decimal("0.80")
MARK = "delisting_valuation"


def last_close(code: str, history: list[str], tape: dict) -> tuple[str, Decimal]:
    """Skip confirmed suspensions only; missing sessions are not evidence of a halt."""
    for day in reversed(history):
        row = tape[day].get(code)
        if not row or row.get("vendor_code") != code or row.get("session_date") != day:
            raise ValueError(f"Missing or mismatched pre-delisting bar: {code} {day}")
        if row.get("vendor_trade_status") == "0":
            continue
        if (
            row.get("vendor_trade_status") != "1"
            or row.get("adjustflag") != "3"
            or row.get("observed_activity_blocked") is not False
            or number(row["volume"]) <= 0
            or number(row["close"]) <= 0
        ):
            raise ValueError(f"Invalid pre-delisting close: {code} {day}")
        return day, number(row["close"])
    raise ValueError(f"No traded close before delisting: {code}")


def mark_delisting(
    account: SwingAccount, code: str, ending: str, history: list[str], tape: dict
) -> Decimal:
    """Move a held name out of the tradable book without creating a sale or cash."""
    qty = account.quantity(code)
    if (
        account.day != ending
        or not history
        or max(history) >= ending
        or qty <= 0
        or any(c["action"].code == code and not c["paid"] for c in account.claims.values())
        or any(f["code"] == code for f in account.fractions)
    ):
        raise ValueError("Invalid delisting date, position or unsettled rights")
    day, price = last_close(code, history, tape)
    if any(a.code == code and day < a.ex_date <= ending for a in account.actions):
        raise ValueError("Corporate action after last trade requires review")
    value = (qty * price * RATIO).quantize(CENT, rounding=ROUND_HALF_UP)
    cycle = account.cycles[account.active_cycles.pop(code)]
    cycle["delisting_mark"] = value
    del account.lots[code]
    account.journal.append(
        dict(
            kind=MARK, code=code, date=ending, quantity=qty, reference_date=day,
            last_close=str(price), last_value=str(price * qty), ratio=str(RATIO),
            valuation=str(value), cash=0, fee=0,
        )
    )
    return value
