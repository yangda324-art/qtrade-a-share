"""Causal, bar-end historical replay of the original unfiltered BOS rule."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal

from qtrade.backtest.etf_bos import ENTRY_CUTOFF, INITIAL_CASH, TIME_EXIT
from qtrade.backtest.metrics import compute_metrics
from qtrade.data.research_etf_flow import FlowBar
from qtrade.data.research_etf_minutes import SHANGHAI
from qtrade.execution.etf_participation import Band, Slice, buy_intent, settle
from qtrade.execution.research_etf_fills import exit_levels
from qtrade.strategies.research_etf_bos import BosSignal

STOP = Decimal("0.005")
TARGET = Decimal("0.01")
ZERO = Decimal(0)


@dataclass
class Holding:
    entry: Slice
    stop: Decimal
    target: Decimal
    remaining: int
    trade: dict
    pending: str | None = None

    def observe(self, bar: FlowBar, *, just_bought: bool) -> None:
        # No high/low ordering is known while the entry is still being executed.
        if just_bought:
            if bar.close <= self.stop or bar.close >= self.target:
                self.pending = "stop" if bar.close <= self.stop else "target"
        elif bar.open <= self.stop or bar.open >= self.target:
            self.pending = "stop" if bar.open <= self.stop else "target"
        elif bar.low <= self.stop:
            self.pending = "stop"
            self.trade["ambiguous_stop_first"] = bar.high >= self.target
        elif bar.high >= self.target:
            self.pending = "target"
        if self.pending:
            self.trade["trigger_known_at"] = bar.end

    def sell(self, bar: FlowBar, band: Band) -> Decimal:
        fill, status = settle(bar, "sell", self.remaining, band)
        self.trade["sales"].append(
            {
                "end": bar.end,
                "bar_volume": bar.volume,
                "status": status,
                "fill": asdict(fill) if fill else None,
            }
        )
        if not fill:
            return ZERO
        self.remaining -= fill.quantity
        self.trade["gross"] += fill.notional
        self.trade["fees"] += fill.fee
        self.trade["slippage"] += fill.slippage
        if not self.remaining:
            t = self.trade
            t["exit_end"] = bar.end
            t["reason"] = self.pending
            t["net"] = t["gross"] - t["fees"] - t["slippage"]
        return fill.credit


@dataclass
class DayLedger:
    cash: Decimal
    trades: list[dict] = field(default_factory=list)
    skips: Counter = field(default_factory=Counter)
    marks: list[Decimal] = field(default_factory=list)
    positions: list[Decimal] = field(default_factory=list)


class UnresolvedExit(ValueError):
    def __init__(self, holding: Holding, bar: FlowBar) -> None:
        self.trade = holding.trade
        self.remaining = holding.remaining
        super().__init__(f"{bar.end.date()}: {holding.remaining} units unfilled at close")


def replay_day(
    bars: tuple[FlowBar, ...], signals: tuple[BosSignal, ...], band: Band | None, cash: Decimal
) -> DayLedger:
    """Resolve each signal once. Cancel residual buys, retry outstanding sells."""
    if not bars or any(b.end.date() != bars[0].end.date() for b in bars):
        raise ValueError("Expected one historical session")
    events = {s.confirmed_at: s for s in signals}
    if len(events) != len(signals):
        raise ValueError("Duplicate BOS signal")
    ledger = DayLedger(cash)
    held = None
    order = 0
    budget = ZERO
    for i, bar in enumerate(bars):
        just_bought = False
        if order:
            if held or band is None or bar.start != bars[i - 1].end:
                raise ValueError("Invalid scheduled buy")
            fill, status = settle(bar, "buy", order, band, budget=budget)
            if not fill:
                ledger.skips[status] += 1
            else:
                ledger.cash -= fill.debit
                stop, target = exit_levels(fill.price, stop=STOP, target=TARGET)
                trade = {
                    "signal_end": bar.start,
                    "requested": order,
                    "entry_end": bar.end,
                    "entry": asdict(fill),
                    "entry_volume": bar.volume,
                    "buy_status": status,
                    "stop": stop,
                    "target": target,
                    "ambiguous_stop_first": False,
                    "gross": -fill.notional,
                    "fees": fill.fee,
                    "slippage": fill.slippage,
                    "sales": [],
                }
                held = Holding(fill, stop, target, fill.quantity, trade)
                just_bought = True
            order = 0

        if held is not None:
            if band is None:
                raise ValueError("Missing execution band")
            if not held.pending and bar.start.time() >= TIME_EXIT:
                held.pending = "time"
                held.trade["trigger_known_at"] = bar.start
            if held.pending:
                ledger.cash += held.sell(bar, band)
                if held.remaining == 0:
                    ledger.trades.append(held.trade)
                    held = None
            else:
                held.observe(bar, just_bought=just_bought)
        if ledger.cash < 0:
            raise ValueError("Negative cash")
        value = bar.close * held.remaining if held else ZERO
        ledger.marks.append(ledger.cash + value)
        ledger.positions.append(value)

        if bar.end not in events:
            continue
        signal = events.pop(bar.end)
        if signal.close != bar.close or signal.volumes[-1] != bar.volume:
            raise ValueError("Signal does not agree with archived bar")
        if bar.end.time() >= ENTRY_CUTOFF:
            ledger.skips["entry_cutoff"] += 1
        elif i + 1 == len(bars) or bars[i + 1].start != bar.end:
            ledger.skips["no_contiguous_bar"] += 1
        elif band is None:
            ledger.skips["missing_prior_band"] += 1
        elif held:
            ledger.skips["already_held"] += 1
        else:
            budget = min(ledger.cash, INITIAL_CASH)
            order = buy_intent(bar, budget)
            if not order:
                ledger.skips["no_buy_lot"] += 1

    if held:
        raise UnresolvedExit(held, bars[-1])
    if events or order or len(ledger.trades) + sum(ledger.skips.values()) != len(signals):
        raise ValueError("Unreconciled signal")
    if ledger.cash != cash + sum(t["net"] for t in ledger.trades):
        raise ValueError("Unreconciled day-end cash")
    return ledger


@dataclass
class Basket:
    times: tuple[datetime, ...]
    marks: list[Decimal] = field(init=False)
    positions: list[Decimal] = field(init=False)
    trades: list[dict] = field(default_factory=list)
    skips: Counter = field(default_factory=Counter)

    def __post_init__(self) -> None:
        self.marks = [ZERO] * len(self.times)
        self.positions = [ZERO] * len(self.times)

    def add(self, symbol: str, offset: int, bars: tuple[FlowBar, ...], ledger: DayLedger) -> None:
        if self.times[offset : offset + len(bars)] != tuple(b.end for b in bars):
            raise ValueError("Inconsistent intraday timestamps")
        for i, (mark, value) in enumerate(zip(ledger.marks, ledger.positions, strict=True), offset):
            self.marks[i] += mark
            self.positions[i] += value
        self.trades.extend({"symbol": symbol, **t} for t in ledger.trades)
        self.skips.update(ledger.skips)

    def report(self, count: int) -> dict:
        initial = INITIAL_CASH * count
        start = datetime.combine(
            self.times[0].date() - timedelta(days=1), datetime.min.time(), SHANGHAI
        )
        equity = [(start, initial)]
        peak, dd = initial, ZERO
        for i, (at, mark) in enumerate(zip(self.times, self.marks, strict=True)):
            peak = max(peak, mark)
            dd = min(dd, mark / peak - 1)
            if i + 1 == len(self.times) or self.times[i + 1].date() != at.date():
                equity.append((at, mark))
        sums = {
            key: sum((t[key] for t in self.trades), ZERO)
            for key in ("gross", "fees", "slippage", "net")
        }
        if (
            initial + sums["net"] != equity[-1][1]
            or sums["gross"] - sums["fees"] - sums["slippage"] != sums["net"]
        ):
            raise ValueError("Unreconciled portfolio")
        sales = [s for t in self.trades for s in t["sales"]]
        fills = [t["entry"] for t in self.trades] + [s["fill"] for s in sales if s["fill"]]
        metrics = compute_metrics(
            equity,
            trade_pnls=[float(t["net"]) for t in self.trades],
            fill_count=len(fills),
            traded_notional=float(sum(f["notional"] for f in fills)),
            exposures=[float(x / y) for x, y in zip(self.positions, self.marks, strict=True)],
            risk_free=0.0,
        )
        return {
            **sums,
            "initial": initial,
            "daily_equity": equity,
            "metrics": asdict(metrics),
            "drawdown_5m": dd,
            "skips": dict(self.skips),
            "exits": dict(Counter(t["reason"] for t in self.trades)),
            "partial_buys": sum(t["buy_status"] == "partial" for t in self.trades),
            "sell_attempts": dict(Counter(s["status"] for s in sales)),
            "ambiguous_stop_first": sum(t["ambiguous_stop_first"] for t in self.trades),
        }
