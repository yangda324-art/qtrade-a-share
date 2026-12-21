"""Matched entries for independent historical ETF portfolio experiments."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import asdict
from decimal import Decimal

import numpy as np

from qtrade.backtest.etf_bos import INITIAL_CASH
from qtrade.backtest.etf_bos_participation import Holding, UnresolvedExit
from qtrade.backtest.etf_intraday_momentum import exit_reserve
from qtrade.backtest.etf_ten import Book
from qtrade.data.research_etf_flow import FlowBar
from qtrade.execution.etf_participation import Band, Slice, buy_intent, settle
from qtrade.strategies.etf_pool import GROUP, SLOTS

START = INITIAL_CASH * 35
ZERO = Decimal(0)


def shared_budget(themes: list[str]) -> list[Decimal]:
    if len(set(themes)) != len(themes) or not themes:
        raise ValueError("Need distinct risk buckets")
    hk = sum(g.startswith("hk_") for g in themes)
    target = min(START // 10, START * 8 // (10 * len(themes)))
    capped = min(target, START * 3 // (10 * max(1, hk)))
    return [Decimal(capped if g.startswith("hk_") else target) for g in themes]


def capacity(prior: list[tuple[FlowBar, ...]], slot: int) -> int:
    """One ex-ante order cap for both exits; current-day sales volume is unknown."""
    return min(
        exit_reserve([bars[s].volume + bars[s + 1].volume for bars in prior])
        for s in (slot + 7, slot + 16)
    )


class Portfolio(Book):
    def __init__(self, days: int) -> None:
        super().__init__(days)
        self.cash = START
        self.by_theme: Counter = Counter()
        self.theme_net: Counter = Counter()

    def liquidate(
        self,
        day: int,
        theme: str,
        bars: tuple[FlowBar, ...],
        band: Band,
        entry: Slice,
        partial: bool,
        buy: int,
        minutes: int,
    ) -> dict:
        if minutes not in (30, 75) or buy not in (7, 31):
            raise ValueError("Unexpected execution schedule")
        trade = {
            "gross": -entry.notional,
            "fees": entry.fee,
            "slippage": entry.slippage,
            "sales": [],
        }
        position = Holding(entry, ZERO, ZERO, entry.quantity, trade, pending="time")
        delta = -entry.debit
        # Apply a per-trade marked path to the opening balance. Concurrent entries
        # have already reserved their full budgets, regardless of their exits.
        stop = SLOTS[1] + 1 if buy == 7 else len(bars)
        for i in range(buy, stop):
            if i >= buy + minutes // 5:
                delta += position.sell(bars[i], band)
            if not position.remaining:
                self.marks[day, i:] += float(delta)
                break
            value = bars[i].close * position.remaining
            self.positions[day, i] += float(value)
            self.marks[day, i] += float(delta + value)
        else:
            raise UnresolvedExit(position, bars[stop - 1])
        if trade["net"] != delta:
            raise ValueError("Mismatched historical settlement")
        self.cash += delta
        self.buy += entry.notional
        self.gross += trade["gross"]
        self.fees += trade["fees"]
        self.slip += trade["slippage"]
        self.trades += 1
        self.wins += delta > 0
        self.partials += partial
        self.retries += len(trade["sales"]) > 1
        self.active_days.add(day)
        self.by_theme[theme] += 1
        self.theme_net[theme] += delta
        return trade

    def summary(self, days: list[str], orders: int) -> dict:
        result = self.report(35, orders)
        pnl = result["daily_pnl"]
        if abs(float(self.cash - START) - result["net"]) > 1e-6:
            raise ValueError("Failed cash reconciliation")
        return {
            **result,
            "peak_exposure": float(self.positions.max() / float(START)),
            "theme_trades": dict(self.by_theme),
            "theme_net": {k: float(v) for k, v in self.theme_net.items()},
            "best_day": days[int(np.argmax(pnl))],
            "worst_day": days[int(np.argmin(pnl))],
            "without_best": result["net"] - max(pnl),
        }


def replay(
    mask: np.ndarray,
    days: list[str],
    symbols: list[str],
    tapes: list,
    bands: list,
    caps: np.ndarray,
    emit: Callable[[dict], None],
    *,
    fixed: bool = False,
) -> dict[int, dict]:
    """Fixed sleeve diagnostic at 30 minutes, or shared pool with paired exits."""
    if mask.shape != (len(days), len(SLOTS), len(symbols)) or caps.shape != mask.shape:
        raise ValueError("Invalid schedule")
    books = {m: Portfolio(len(days)) for m in ((30,) if fixed else (30, 75))}
    sleeves = [INITIAL_CASH] * len(symbols)
    for d, day in enumerate(days):
        for book in books.values():
            book.marks[d] = float(book.cash)
        for j, slot in enumerate(SLOTS):
            active = np.flatnonzero(mask[d, j]).tolist()
            if not active:
                continue
            themes = [GROUP[symbols[k]] for k in active]
            budgets = (
                [min(INITIAL_CASH, sleeves[k]) for k in active] if fixed else shared_budget(themes)
            )
            if min(budgets) < 0 or sum(budgets) > min(b.cash for b in books.values()):
                raise ValueError("Insufficient simultaneous cash")
            for k, budget, theme in zip(active, budgets, themes, strict=True):
                bars, band = tapes[k][d], bands[k][d]
                order_at, bar = bars[slot], bars[slot + 1]
                if order_at.end != bar.start or bar.end.date().isoformat() != day:
                    raise ValueError("Non-contiguous entry")
                desired = buy_intent(order_at, budget)
                cap = int(caps[d, j, k])
                qty = min(desired, cap)
                rec = {
                    "day": day,
                    "signal": bars[slot - 1].end,
                    "symbol": symbols[k],
                    "theme": theme,
                    "budget": budget,
                    "desired": desired,
                    "ceiling": cap,
                    "requested": qty,
                    "order_at": order_at.end,
                    "entry_end": bar.end,
                    "volume": bar.volume,
                }
                if qty:
                    fill, status = settle(bar, "buy", qty, band, budget=budget)
                else:
                    fill, status = None, "exit_reserve" if desired else "no_buy_lot"
                rec["buy_status"] = status
                if fill is None:
                    for book in books.values():
                        book.skips[status] += 1
                else:
                    if fill.debit > budget:
                        raise ValueError("Exceeded allocation")
                    rec["entry"] = asdict(fill)
                    for minutes, book in books.items():
                        trade = book.liquidate(
                            d, theme, bars, band, fill, status == "partial", slot + 1, minutes
                        )
                        rec[str(minutes)] = trade
                        if fixed:
                            sleeves[k] += trade["net"]
                emit(rec)
        if fixed and sum(sleeves) != books[30].cash:
            raise ValueError("Sleeve balances do not match")
    return {m: b.summary(days, int(mask.sum())) for m, b in books.items()}
