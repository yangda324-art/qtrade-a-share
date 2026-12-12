"""Conservative 2020-24 historical cohort fill checks, not live broker rules."""
from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

from qtrade.execution.historical_account import number


def limit_fraction(code: str, day: str, is_st: bool) -> Decimal:
    if not "2020-01-01" <= day <= "2024-12-31":
        raise ValueError("unsupported historical market rules")
    if code.startswith("sh.688") or (code.startswith("sz.30") and day >= "2020-08-24"):
        return Decimal("0.20")
    if code.startswith(("sh.60", "sz.00", "sz.30")):
        return Decimal("0.05" if is_st else "0.10")
    raise ValueError("unsupported historical instrument")


def buy_quantity(code: str, quantity: int) -> int:
    # Deliberately more restrictive than STAR's 1-share increments, still legal.
    rounded = max(0, quantity // 100 * 100)
    return rounded if rounded >= (200 if code.startswith("sh.688") else 100) else 0


def sell_quantity(code: str, desired: int, available: int, total: int, cap: int) -> int:
    qty = max(0, min(desired, available, cap))
    if qty == total:
        return qty
    return buy_quantity(code, qty)


def checked_open(code: str, day: str, side: str, row: dict | None) -> tuple[Decimal | None, str | None]:
    """No closing price, high/low or same-day volume used to set fill price."""
    if row is None:
        return None, "missing_bar"
    if row["vendor_trade_status"] != "1" or row["observed_activity_blocked"]:
        return None, "halt_or_ambiguous_activity"
    if row["vendor_is_st"] not in {"0", "1"}:
        return None, "unknown_risk_warning_status"
    if side == "buy" and row["vendor_is_st"] == "1":
        return None, "st_new_buy_blocked"
    if side not in {"buy", "sell"}:
        raise ValueError("invalid side")
    try:
        opened, previous = number(row["open"]), number(row["preclose"])
    except (ValueError, ArithmeticError):
        return None, "invalid_open_or_reference"
    if opened <= 0 or previous <= 0:
        return None, "invalid_open_or_reference"
    limit = limit_fraction(code, day, row["vendor_is_st"] == "1")
    upper = (previous * (1 + limit)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    lower = (previous * (1 - limit)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if not lower <= opened <= upper:
        return None, "special_price_limit_regime_unverified"
    if (side == "buy" and opened >= upper) or (side == "sell" and opened <= lower):
        return None, "opening_price_limit_queue_unknown"
    price = (opened * (Decimal("1.0005") if side == "buy" else Decimal("0.9995"))).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP)
    if price <= 0 or not lower <= price <= upper:
        return None, "slippage_outside_limit"
    return price, None
