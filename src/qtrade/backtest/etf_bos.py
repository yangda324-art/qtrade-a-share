"""Fixed historical ETF BOS replay; no brokers, persistence or live orders."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from itertools import groupby

from qtrade.backtest.metrics import compute_metrics
from qtrade.data.research_etf_minutes import SHANGHAI, EtfBar
from qtrade.execution.research_etf_fills import (
    STOP,
    TARGET,
    EtfFill,
    affordable_units,
    daily_band,
    exit_levels,
    fill_price,
    make_fill,
    proportional_slippage,
)
from qtrade.strategies.research_etf_bos import BosSignal

INITIAL_CASH = Decimal("100000")
ENTRY_BUDGET = Decimal("10000")
ENTRY_CUTOFF = time(14, 45)
TIME_EXIT = time(14, 50)
PERIOD_ENDS = (date(2026, 6, 30), date(2026, 8, 31))


@dataclass(frozen=True)
class ReplayTerms:
    stop: Decimal = STOP
    target: Decimal = TARGET
    slippage_as_charge: bool = False


_ORIGINAL_TERMS = ReplayTerms()


@dataclass
class _Position:
    signal: BosSignal
    entry_at: datetime
    entry: EtfFill
    stop: Decimal
    target: Decimal
    entry_charge: Decimal
    pending_exit: str | None = None
    deferred_bars: int = 0
    ambiguous: bool = False


@dataclass(frozen=True)
class _Exit:
    reference: Decimal
    reason: str
    at_open: bool
    ambiguous: bool = False


def _exit_candidate(bar: EtfBar, pos: _Position) -> _Exit | None:
    if pos.pending_exit is not None:
        return _Exit(bar.open, pos.pending_exit, True)
    if bar.start.time() >= TIME_EXIT:
        return _Exit(bar.open, "time", True)
    if bar.open <= pos.stop:
        return _Exit(bar.open, "stop", True)
    if bar.open >= pos.target:
        return _Exit(bar.open, "target", True)
    if bar.low <= pos.stop:
        return _Exit(pos.stop, "stop", False, bar.high >= pos.target)
    if bar.high >= pos.target:
        return _Exit(pos.target, "target", False)
    return None


def _reference_bands(
    tail: tuple[EtfBar, ...],
) -> tuple[tuple[Decimal, Decimal], tuple[Decimal, Decimal]]:
    # Before July 2026 the official fund close used the final minute's VWAP,
    # which may differ from the minute vendor's last price. No official preclose is archived.
    lower_at_low, upper_at_low = daily_band(min(b.low for b in tail))
    lower_at_high, upper_at_high = daily_band(max(b.high for b in tail))
    return (lower_at_high, upper_at_low), (lower_at_low, upper_at_high)


def verify_daily_bands(bars: tuple[EtfBar, ...]) -> list[str]:
    """Check outer bands and record disagreement with a point-close proxy."""
    tail: tuple[EtfBar, ...] = ()
    outside_point = []
    for day, rows in groupby(bars, key=lambda bar: bar.end.date()):
        group = tuple(rows)
        if tail:
            inner, (lower, upper) = _reference_bands(tail)
            if inner[0] >= inner[1] or any(b.low < lower or b.high > upper for b in group):
                raise ValueError(f"{day}: observed prices outside modeled prior-close ETF envelope")
            point_lower, point_upper = daily_band(tail[-1].close)
            if any(b.low < point_lower or b.high > point_upper for b in group):
                outside_point.append(day.isoformat())
        tail = group[-2:]
    return outside_point


def _periods(equity_curve: list[tuple[datetime, Decimal]], trades: list[dict]) -> dict:
    result = {}
    last = equity_curve[0][1]
    names = ("jan_jun", "jul_aug", "sep_nov")
    for name, lower, upper in zip(
        names, (date.min, *PERIOD_ENDS), (*PERIOD_ENDS, date.max), strict=True
    ):
        equity = [(at, value) for at, value in equity_curve[1:] if lower < at.date() <= upper]
        if not equity:
            continue
        round_trips = [t for t in trades if lower < t["entry_at"].date() <= upper]
        final = equity[-1][1]
        result[name] = {
            "sessions": len(equity),
            "trades": len(round_trips),
            "net_pnl": final - last,
            "net_return": final / last - 1,
        }
        last = final
    return result


def replay(
    bars: tuple[EtfBar, ...],
    signals: tuple[BosSignal, ...],
    *,
    require_increasing: bool,
    terms: ReplayTerms = _ORIGINAL_TERMS,
) -> dict:
    """Run one arm with identical next-open, price limits and liquidation accounting."""
    if not bars:
        raise ValueError("Empty ETF replay")
    starts = {bar.start for bar in bars}
    skip: Counter[str] = Counter()
    exits: Counter[str] = Counter()
    pending = {}
    selected = 0
    for signal in signals:
        if require_increasing and not signal.increasing:
            continue
        selected += 1
        if signal.confirmed_at.time() >= ENTRY_CUTOFF:
            skip["entry_cutoff"] += 1
        elif signal.confirmed_at not in starts:
            skip["no_contiguous_next_bar"] += 1
        elif signal.confirmed_at in pending:
            raise ValueError("Duplicate BOS signal")
        else:
            pending[signal.confirmed_at] = signal

    cash = peak = INITIAL_CASH
    drawdown = Decimal(0)
    equity_curve = [
        (datetime.combine(bars[0].end.date() - timedelta(days=1), time(), SHANGHAI), cash)
    ]
    exposures: list[float] = []
    trades: list[dict] = []
    tail: tuple[EtfBar, ...] = ()
    for day, rows in groupby(bars, key=lambda bar: bar.end.date()):
        group = tuple(rows)
        band = _reference_bands(tail)[0] if tail else None
        position = None
        for bar in group:
            signal = pending.get(bar.start)
            if signal is not None:
                if band is None:
                    skip["missing_previous_close"] += 1
                elif position is not None:
                    skip["already_holding_at_open"] += 1
                else:
                    buy_price = fill_price(
                        bar.open, "buy", band, slippage_as_charge=terms.slippage_as_charge
                    )
                    if buy_price is None:
                        skip["buy_limit_queue"] += 1
                    else:
                        quantity = affordable_units(
                            buy_price,
                            min(cash, ENTRY_BUDGET),
                            signal.volumes[-1],
                            slippage_as_charge=terms.slippage_as_charge,
                        )
                        if not quantity:
                            skip["insufficient_cash_or_liquidity"] += 1
                        else:
                            entry = make_fill(bar.open, buy_price, quantity)
                            charge = (
                                proportional_slippage(entry.notional)
                                if terms.slippage_as_charge
                                else Decimal(0)
                            )
                            cash -= entry.notional + entry.fee + charge
                            position = _Position(
                                signal,
                                bar.start,
                                entry,
                                *exit_levels(entry.price, stop=terms.stop, target=terms.target),
                                charge,
                            )

            candidate = _exit_candidate(bar, position) if position is not None else None
            if candidate is not None:
                assert position is not None and band is not None
                position.ambiguous |= candidate.ambiguous
                sell_price = fill_price(
                    candidate.reference, "sell", band, slippage_as_charge=terms.slippage_as_charge
                )
                if sell_price is None:
                    position.pending_exit = candidate.reason
                    position.deferred_bars += 1
                else:
                    entry = position.entry
                    exit_fill = make_fill(candidate.reference, sell_price, entry.quantity)
                    exit_charge = (
                        proportional_slippage(exit_fill.notional)
                        if terms.slippage_as_charge
                        else Decimal(0)
                    )
                    cash += exit_fill.notional - exit_fill.fee - exit_charge
                    fees = entry.fee + exit_fill.fee
                    slippage = (
                        entry.modeled_slippage
                        + exit_fill.modeled_slippage
                        + position.entry_charge
                        + exit_charge
                    )
                    gross = (exit_fill.reference - entry.reference) * entry.quantity
                    net = gross - slippage - fees
                    exits[candidate.reason] += 1
                    buy_record, sell_record = asdict(entry), asdict(exit_fill)
                    if terms.slippage_as_charge:
                        buy_record["slippage_charge"] = position.entry_charge
                        sell_record["slippage_charge"] = exit_charge
                    trades.append(
                        {
                            "signal": asdict(position.signal),
                            "entry_at": position.entry_at,
                            "entry": buy_record,
                            "stop": position.stop,
                            "target": position.target,
                            "exit_at_open": bar.start if candidate.at_open else None,
                            "exit_bar_end": bar.end,
                            "exit": sell_record,
                            "reason": candidate.reason,
                            "ambiguous_stop_first": position.ambiguous,
                            "deferred_sell_bars": position.deferred_bars,
                            "gross_reference_pnl": gross,
                            "fees": fees,
                            "modeled_slippage": slippage,
                            "net_pnl": net,
                            "net_return_on_entry_cost": net
                            / (entry.notional + entry.fee + position.entry_charge),
                        }
                    )
                    position = None

            market_value = (
                bar.close * position.entry.quantity if position is not None else Decimal(0)
            )
            mark = cash + market_value
            exposures.append(float(market_value / mark))
            peak = max(peak, mark)
            drawdown = min(drawdown, mark / peak - 1)

        if position is not None:
            raise ValueError(
                f"{day}: could not flatten at an eligible price; no overnight fill assumed"
            )
        equity_curve.append((group[-1].end, cash))
        tail = group[-2:]

    sums = {
        key: sum((trade[key] for trade in trades), Decimal(0))
        for key in (
            "gross_reference_pnl",
            "fees",
            "modeled_slippage",
            "net_pnl",
        )
    }
    if cash != INITIAL_CASH + sums["net_pnl"] or selected != len(trades) + sum(skip.values()):
        raise ValueError("ETF replay ledger or signal-count reconciliation failed")
    total_notional = sum(
        (
            trade[side]["price"] * trade[side]["quantity"]
            for trade in trades
            for side in ("entry", "exit")
        ),
        Decimal(0),
    )
    metrics = compute_metrics(
        equity_curve,
        trade_pnls=[float(trade["net_pnl"]) for trade in trades],
        fill_count=2 * len(trades),
        traded_notional=float(total_notional),
        exposures=exposures,
        risk_free=0.0,
    )
    return {
        "summary": {
            **sums,
            "metrics": asdict(metrics),
            "intraday_drawdown_5m_close": drawdown,
            "total_friction": sums["fees"] + sums["modeled_slippage"],
            "selected_signals": selected,
            "skip_counts": dict(skip),
            "exit_counts": {reason: exits[reason] for reason in ("stop", "target", "time")},
            "stop_first_count": sum(t["ambiguous_stop_first"] for t in trades),
            "deferred_sell_bars": sum(t["deferred_sell_bars"] for t in trades),
            "net_mean_per_trade": sums["net_pnl"] / len(trades) if trades else None,
            "net_mean_trade_return": (
                sum(t["net_return_on_entry_cost"] for t in trades) / len(trades) if trades else None
            ),
            "periods": _periods(equity_curve, trades),
        },
        "equity": equity_curve,
        "trades": trades,
    }


def reprice_recorded_ledger(recorded: dict) -> dict:
    """Restate a saved tape at reference prices; do not reconsider any fill or exit."""
    old_equity = [(datetime.fromisoformat(at), Decimal(value)) for at, value in recorded["equity"]]
    old_summary = recorded["summary"]
    if len(old_equity) < 2 or len(recorded["trades"]) != old_summary["metrics"]["n_trades"]:
        raise ValueError("Invalid recorded history or trade count")

    old_by_day: dict[date, Decimal] = {}
    new_by_day: dict[date, Decimal] = {}
    trades = []
    gross_total = fees_total = slippage_total = turnover = Decimal(0)
    for trade in recorded["trades"]:
        buy, sell = trade["entry"], trade["exit"]
        quantity = buy["quantity"]
        if type(quantity) is not int or quantity <= 0 or quantity != sell["quantity"]:
            raise ValueError("Unmatched recorded ETF quantity")
        entry = datetime.fromisoformat(trade["entry_at"])
        exit_bar = datetime.fromisoformat(trade["exit_bar_end"])
        day = entry.date()
        if day != exit_bar.date() or entry >= exit_bar:
            raise ValueError("Recorded fill is not an intraday round trip")
        buy_notional = Decimal(buy["reference"]) * quantity
        sell_notional = Decimal(sell["reference"]) * quantity
        gross = sell_notional - buy_notional
        fees = Decimal(buy["fee"]) + Decimal(sell["fee"])
        buy_charge = proportional_slippage(buy_notional)
        sell_charge = proportional_slippage(sell_notional)
        net = gross - fees - buy_charge - sell_charge
        old_net = Decimal(trade["net_pnl"])
        if (
            gross != Decimal(trade["gross_reference_pnl"])
            or fees != Decimal(trade["fees"])
            or old_net != gross - fees - Decimal(trade["modeled_slippage"])
        ):
            raise ValueError("Recorded costs or profits do not reconcile")
        old_by_day[day] = old_by_day.get(day, Decimal(0)) + old_net
        new_by_day[day] = new_by_day.get(day, Decimal(0)) + net
        gross_total += gross
        fees_total += fees
        slippage_total += buy_charge + sell_charge
        turnover += buy_notional + sell_notional
        trades.append(
            {
                "entry_at": entry,
                "recorded_trade": trade,
                "buy_slippage_charge": buy_charge,
                "sell_slippage_charge": sell_charge,
                "net_pnl": net,
            }
        )

    initial = old_cash = new_cash = old_equity[0][1]
    equity_curve = [old_equity[0]]
    for at, actual_old in old_equity[1:]:
        old_cash += old_by_day.pop(at.date(), Decimal(0))
        new_cash += new_by_day.pop(at.date(), Decimal(0))
        if old_cash != actual_old:
            raise ValueError(f"Recorded daily equity does not reconcile: {at.date()}")
        equity_curve.append((at, new_cash))
    net_total = gross_total - fees_total - slippage_total
    if old_by_day or new_by_day or new_cash - initial != net_total:
        raise ValueError("Restated daily equity does not reconcile")

    metrics = asdict(
        compute_metrics(
            equity_curve,
            trade_pnls=[float(trade["net_pnl"]) for trade in trades],
            fill_count=2 * len(trades),
            traded_notional=float(turnover),
            risk_free=0.0,
        )
    )
    # Only day-end equity is restated; do not report invented intraday exposure.
    del metrics["average_exposure"], metrics["max_exposure"]
    metrics["raw"].pop("exposure_definition", None)
    return {
        "summary": {
            "gross_reference_pnl": gross_total,
            "fees": fees_total,
            "modeled_slippage": slippage_total,
            "total_friction": fees_total + slippage_total,
            "net_pnl": net_total,
            "exit_counts": old_summary["exit_counts"],
            "metrics": metrics,
            "periods": _periods(equity_curve, trades),
        },
        "equity": equity_curve,
        "trades": trades,
    }
