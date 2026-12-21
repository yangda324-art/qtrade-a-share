"""Single scheduled historical long. Default: 14:30 entry and 14:50 exit."""

from __future__ import annotations

from dataclasses import asdict
from decimal import Decimal

from qtrade.backtest.etf_bos import INITIAL_CASH
from qtrade.backtest.etf_bos_participation import DayLedger, Holding, UnresolvedExit
from qtrade.data.research_etf_flow import FlowBar
from qtrade.data.research_etf_minutes import BAR_ENDS
from qtrade.execution.etf_participation import Band, buy_intent, settle
from qtrade.execution.research_etf_fills import LOT
from qtrade.strategies.etf_intraday_momentum import LOOKBACK

ZERO = Decimal(0)


def exit_reserve(prior_volumes: list[int]) -> int:
    """Pre-trade ceiling, not a guarantee about today's final ten minutes."""
    if len(prior_volumes) != LOOKBACK or min(prior_volumes) < 0:
        raise ValueError("Missing historical closing liquidity")
    return min(prior_volumes) // (100 * LOT) * LOT


def replay_day(
    bars: tuple[FlowBar, ...],
    band: Band,
    cash: Decimal,
    ceiling: int,
    *,
    active: bool,
    buy_index: int = 42,
    sell_index: int = 46,
) -> DayLedger:
    # Indices name execution bars, not the closes used to issue orders.
    if not 6 <= buy_index < sell_index < len(BAR_ENDS):
        raise ValueError("Require a post-signal entry and a later exit bar")
    if (
        tuple(b.end.time() for b in bars) != BAR_ENDS
        or len({b.end.date() for b in bars}) != 1
        or ceiling < 0
        or ceiling % LOT
    ):
        raise ValueError("Expected one full session and round-lot cap")
    ledger = DayLedger(cash)
    ledger.marks = [cash] * len(bars)
    ledger.positions = [ZERO] * len(bars)
    if not active:
        return ledger

    # A scheduled order must use only the last completed bar for sizing.
    sizing_bar = bars[buy_index - 1]
    buy_bar = bars[buy_index]
    if buy_bar.start != sizing_bar.end:
        raise ValueError("Cannot size from a non-contiguous bar")
    budget = min(cash, INITIAL_CASH)
    desired = buy_intent(sizing_bar, budget)
    order = min(desired, ceiling)
    if not order:
        ledger.skips["no_buy_lot" if not desired else "exit_reserve"] += 1
        return ledger
    fill, status = settle(buy_bar, "buy", order, band, budget=budget)
    if not fill:
        ledger.skips[status] += 1
        return ledger
    ledger.cash -= fill.debit
    trade = {
        "signal_end": bars[5].end,
        "order_at": sizing_bar.end,
        "desired": desired,
        "requested": order,
        "entry_end": buy_bar.end,
        "entry": asdict(fill),
        "entry_volume": buy_bar.volume,
        "buy_status": status,
        "ambiguous_stop_first": False,
        "gross": -fill.notional,
        "fees": fill.fee,
        "slippage": fill.slippage,
        "sales": [],
    }
    # Reuse only the liquidation ledger; no price-triggered stops or targets.
    position = Holding(fill, ZERO, ZERO, fill.quantity, trade, pending="time")
    for i in range(buy_index, len(bars)):
        if i >= sell_index and position.remaining:
            ledger.cash += position.sell(bars[i], band)
        value = bars[i].close * position.remaining
        ledger.marks[i] = ledger.cash + value
        ledger.positions[i] = value
    if position.remaining:
        raise UnresolvedExit(position, bars[-1])
    if cash < fill.debit or ledger.cash != cash + trade["net"]:
        raise ValueError("Invalid historical cash balance")
    ledger.trades.append(trade)
    return ledger
