"""Cost assumptions and fills for the two historical SSE ETFs, not live orders."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal
from typing import Literal

from qtrade.data.research_etf_minutes import ETF_TICK

LOT = 100
COMMISSION_RATE = Decimal("0.00025")
COMMISSION_MIN = Decimal("5.00")
SLIPPAGE = Decimal("0.0005")
PRICE_LIMIT = Decimal("0.10")
CENT = Decimal("0.01")
STOP = Decimal("0.02")
TARGET = Decimal("0.05")


@dataclass(frozen=True)
class EtfFill:
    reference: Decimal
    price: Decimal
    quantity: int
    fee: Decimal

    @property
    def notional(self) -> Decimal:
        return self.price * self.quantity

    @property
    def modeled_slippage(self) -> Decimal:
        return abs(self.price - self.reference) * self.quantity


def daily_band(previous_close: Decimal) -> tuple[Decimal, Decimal]:
    """Ordinary 10% ETF band for a given reference price."""
    return (
        (previous_close * (1 - PRICE_LIMIT)).quantize(ETF_TICK, rounding=ROUND_HALF_UP),
        (previous_close * (1 + PRICE_LIMIT)).quantize(ETF_TICK, rounding=ROUND_HALF_UP),
    )


def exit_levels(
    entry: Decimal,
    *,
    stop: Decimal = STOP,
    target: Decimal = TARGET,
) -> tuple[Decimal, Decimal]:
    """Use the first tradable price tick reaching the requested loss or gain."""
    if not all(rate.is_finite() and 0 < rate < 1 for rate in (stop, target)):
        raise ValueError("Exit fractions must be strictly between zero and one")
    return (
        (entry * (1 - stop)).quantize(ETF_TICK, rounding=ROUND_FLOOR),
        (entry * (1 + target)).quantize(ETF_TICK, rounding=ROUND_CEILING),
    )


def etf_fee(notional: Decimal) -> Decimal:
    """Assumed all-in commission per side, including eligible venue charges."""
    return max(COMMISSION_MIN, notional * COMMISSION_RATE).quantize(CENT, rounding=ROUND_HALF_UP)


def proportional_slippage(reference_notional: Decimal) -> Decimal:
    """Debit the fixed rate on reference notional without rounding the price."""
    return reference_notional * SLIPPAGE


def fill_price(
    reference: Decimal,
    side: Literal["buy", "sell"],
    band: tuple[Decimal, Decimal],
    *,
    slippage_as_charge: bool = False,
) -> Decimal | None:
    """Slippage includes spread; use only the interior of the conservative band."""
    lower, upper = band
    if not lower < reference < upper:
        return None
    if slippage_as_charge:
        return reference
    if side == "buy":
        price = (reference * (1 + SLIPPAGE)).quantize(ETF_TICK, rounding=ROUND_CEILING)
    else:
        price = (reference * (1 - SLIPPAGE)).quantize(ETF_TICK, rounding=ROUND_FLOOR)
    return price if lower < price < upper else None


def make_fill(reference: Decimal, price: Decimal, quantity: int) -> EtfFill:
    if quantity <= 0 or quantity % LOT:
        raise ValueError("Expected a positive multiple of 100 ETF units")
    return EtfFill(reference, price, quantity, etf_fee(price * quantity))


def affordable_units(
    price: Decimal,
    budget: Decimal,
    prior_volume: int,
    *,
    slippage_as_charge: bool = False,
) -> int:
    """Cap cost and quantity using only pre-entry volume (1% of the signal bar)."""
    max_lots_by_volume = prior_volume // (100 * LOT)
    max_lots_by_cash = max(0, int((budget - COMMISSION_MIN) // (price * LOT)))
    lots = min(max_lots_by_volume, max_lots_by_cash)
    while lots:
        notional = lots * LOT * price
        charge = proportional_slippage(notional) if slippage_as_charge else Decimal(0)
        if notional + charge + etf_fee(notional) <= budget:
            break
        lots -= 1
    return lots * LOT
