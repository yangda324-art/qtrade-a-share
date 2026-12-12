"""SMC daily-bar fill guards, restricted to the existing historical rules."""
from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

from qtrade.execution.historical_account import number
from qtrade.risk.research_rules import checked_open, limit_fraction


def ohlc(row: dict | None) -> tuple[Decimal, Decimal, Decimal, Decimal] | None:
    if row is None or row.get("vendor_trade_status") != "1" or row.get("observed_activity_blocked") is not False:
        return None
    try:
        opened, high, low, close = (number(row[k]) for k in ("open", "high", "low", "close"))
    except (KeyError, ValueError, ArithmeticError):
        return None
    if low <= 0 or not low <= min(opened, close) <= max(opened, close) <= high:
        return None
    return opened, high, low, close


def prior_capacity(row: dict | None) -> int:
    if row is None or row.get("vendor_trade_status") != "1" or row.get("observed_activity_blocked") is not False:
        return 0
    try:
        return max(0, int(number(row["volume"]) * Decimal("0.01")))
    except (KeyError, ValueError, ArithmeticError):
        return 0


def checked_intraday_sell(code: str, day: str, row: dict | None,
                          reference: Decimal) -> tuple[Decimal | None, str | None]:
    """Conservative fill: unverified opening/limit queues remain blocked all day."""
    _, reason = checked_open(code, day, "sell", row)
    if reason:
        return None, reason
    prices = ohlc(row)
    if prices is None:
        return None, "invalid_intraday_ohlc"
    _, high, low, _ = prices
    reference = number(reference)
    if not low <= reference <= high:
        return None, "trigger_reference_outside_bar"
    limit = limit_fraction(code, day, row["vendor_is_st"] == "1")
    lower = (number(row["preclose"]) * (1 - limit)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    upper = (number(row["preclose"]) * (1 + limit)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if reference <= lower or reference > upper:
        return None, "intraday_price_limit_queue_unknown"
    price = (reference * Decimal("0.9995")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if not lower <= price <= upper or price <= 0:
        return None, "slippage_outside_limit"
    return price, None
