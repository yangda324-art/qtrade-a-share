"""Deterministic A-share order sizing helpers for strategy intents."""
from __future__ import annotations

from decimal import Decimal

from qtrade.risk.ashare_rules import ashare_price_limit_pct

DEFAULT_EXECUTION_BUFFER_BPS = 50.0


def buffered_target_shares(
    *,
    total_assets: Decimal,
    signal_price: Decimal | float,
    target_pct: float,
    symbol: str,
    lot_size: int = 100,
    execution_buffer_bps: float = DEFAULT_EXECUTION_BUFFER_BPS,
) -> int:
    """Size a stock intent so a next-session gap still fits its target cap.

    Daily strategies decide from the close and execute at the next bar's open.
    Reserving the board-level price-limit move prevents a target equal to the
    hard risk cap from being routinely rejected after a normal gap or slippage.
    The final order must still pass the deterministic risk engine.
    """
    price = Decimal(str(signal_price))
    if price <= 0:
        return 0
    if not 0 < target_pct <= 1:
        raise ValueError("target_pct must be in (0, 1]")
    if lot_size <= 0:
        raise ValueError("lot_size must be positive")
    if execution_buffer_bps < 0:
        raise ValueError("execution_buffer_bps cannot be negative")

    limit_pct = ashare_price_limit_pct(symbol)
    # Without exact listing metadata, 30% is a conservative fallback for a
    # no-limit/unknown state. Risk checks remain the final authority.
    resolved_limit_pct = 0.30 if limit_pct is None else limit_pct
    buffered_price = (
        price
        * (Decimal("1") + Decimal(str(resolved_limit_pct)))
        * (Decimal("1") + Decimal(str(execution_buffer_bps)) / Decimal("10000"))
    )
    target_value = total_assets * Decimal(str(target_pct))
    return int(target_value / buffered_price / Decimal(lot_size)) * lot_size
