"""Bounded historical cost-stress fills; reuse the original board/date gates."""
from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

from qtrade.execution.historical_account import number
from qtrade.risk.research_rules import checked_open, limit_fraction


def scenario_open(code: str, day: str, side: str, row: dict | None,
                  multiplier: int = 1) -> tuple[Decimal | None, str | None]:
    if type(multiplier) is not int or multiplier not in {1, 2}:
        raise ValueError("Only base/double slippage scenarios are permitted")
    price, reason = checked_open(code, day, side, row)
    if reason or multiplier == 1:
        return price, reason
    opened, previous = number(row["open"]), number(row["preclose"])
    limit = limit_fraction(code, day, row["vendor_is_st"] == "1")
    lower, upper = ((previous * (1 - limit)).quantize(Decimal(".01"), rounding=ROUND_HALF_UP),
                    (previous * (1 + limit)).quantize(Decimal(".01"), rounding=ROUND_HALF_UP))
    price = (opened * (Decimal("1.001") if side == "buy" else Decimal(".999"))).quantize(
        Decimal(".01"), rounding=ROUND_HALF_UP)
    if price <= 0 or not lower <= price <= upper:
        return None, "stress_slippage_outside_limit"
    return price, None
