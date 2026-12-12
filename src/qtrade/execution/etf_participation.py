"""Historical five-minute participation proxy. Never submits broker orders."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

from qtrade.data.research_etf_flow import FlowBar
from qtrade.execution.research_etf_fills import CENT, COMMISSION_MIN, LOT

COMMISSION = Decimal("0.0001")
SLIPPAGE = Decimal("0.00015")
BUY_PCT = 1
SELL_PCT = 5
Band = tuple[Decimal, Decimal]


@dataclass(frozen=True)
class Slice:
    quantity: int
    price: Decimal
    notional: Decimal
    fee: Decimal
    slippage: Decimal

    @property
    def debit(self) -> Decimal:
        return self.notional + self.fee + self.slippage

    @property
    def credit(self) -> Decimal:
        return self.notional - self.fee - self.slippage


def _slice(price: Decimal, units: int) -> Slice:
    value = (price * units).quantize(CENT, rounding=ROUND_HALF_UP)
    fee = max(COMMISSION_MIN, value * COMMISSION).quantize(CENT, rounding=ROUND_HALF_UP)
    return Slice(units, price, value, fee, value * SLIPPAGE)


def _affordable(price: Decimal, cash: Decimal, cap: int) -> int:
    lots = min(cap // LOT, max(0, int((cash - COMMISSION_MIN) // (price * LOT))))
    while lots and _slice(price, lots * LOT).debit > cash:
        lots -= 1
    return lots * LOT


def buy_intent(signal_bar: FlowBar, budget: Decimal) -> int:
    """Fix order size at confirmation; the order also has a hard cash ceiling."""
    if signal_bar.volume <= 0 or signal_bar.close <= 0:
        return 0
    return _affordable(signal_bar.close, budget, signal_bar.volume * BUY_PCT // 100)


def settle(
    bar: FlowBar,
    side: Literal["buy", "sell"],
    requested: int,
    band: Band,
    *,
    budget: Decimal | None = None,
) -> tuple[Slice | None, str]:
    """Resolve an already issued instruction at bar END, never at its opening."""
    if side not in ("buy", "sell") or requested <= 0 or requested % LOT:
        raise ValueError("Invalid participation instruction")
    if side == "buy" and budget is None:
        raise ValueError("Missing buy budget")
    price = bar.vwap
    if price is None:
        return None, "no_reliable_vwap"
    if not band[0] < price < band[1]:
        return None, "band_queue"
    pct = BUY_PCT if side == "buy" else SELL_PCT
    capacity = bar.volume * pct // (100 * LOT) * LOT
    if not capacity:
        return None, "below_one_lot"
    units = min(requested, capacity)
    if side == "buy" and budget is not None:
        units = _affordable(price, budget, units)
        if not units:
            return None, "cash_ceiling"
    return _slice(price, units), "full" if units == requested else "partial"
