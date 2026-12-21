"""Historical 10:30 risk sizing; an execution stress test, not a direction signal."""

from __future__ import annotations

from datetime import time
from decimal import ROUND_DOWN, Decimal

import numpy as np

from qtrade.backtest.etf_bos import INITIAL_CASH
from qtrade.backtest.etf_bos_participation import Basket, DayLedger
from qtrade.backtest.etf_intraday_momentum import replay_day
from qtrade.data.research_etf_flow import FlowBar
from qtrade.data.research_etf_minutes import BAR_ENDS
from qtrade.execution.etf_participation import Band
from qtrade.execution.research_etf_fills import CENT

BUY = BAR_ENDS.index(time(10, 35))
SELL = BAR_ENDS.index(time(11, 0))
ARMS = ("full", "static", "dynamic")


def simulate(
    bars: tuple[FlowBar, ...], band: Band, cash: Decimal, ceiling: int, scale: float
) -> DayLedger:
    if not 0 < scale <= 1 or cash < 0:
        raise ValueError("Invalid budget")
    cap = (INITIAL_CASH * Decimal(str(scale))).quantize(CENT, rounding=ROUND_DOWN)
    active = min(cash, cap)
    reserve = cash - active
    day = replay_day(bars, band, active, ceiling, active=True, buy_index=BUY, sell_index=SELL)
    # The scheduled runner reports only deployed cash and defaults to a 10:00 signal.
    day.cash += reserve
    day.marks = [v + reserve for v in day.marks]
    for trade in day.trades:
        trade.update(signal_end=trade["order_at"], cap=cap, budget=active)
    if day.cash != day.marks[-1] or day.positions[-1] or day.marks[BUY - 1] != cash:
        raise ValueError("Unreconciled risk budget ledger")
    return day


def summarize(basket: Basket, count: int) -> dict:
    report = basket.report(count)
    changes = np.diff([float(value) for _, value in report["daily_equity"]])
    if len(basket.trades) + sum(basket.skips.values()) != count * len(changes):
        raise ValueError("Missing risk trials")
    buys = sum(t["entry"]["notional"] for t in basket.trades)
    if buys <= 0 or len(changes) < 2:
        raise ValueError("Insufficient executions for risk comparison")
    avg = float(buys) / len(changes)
    return {
        **report,
        "buy_notional": buys,
        "mean_daily_buys": avg,
        "net_bp": float(report["net"] / buys * 10000),
        "daily_risk_bp": float(changes.std(ddof=1) / avg * 10000),
        "sell_retries": sum(len(t["sales"]) - 1 for t in basket.trades),
    }


def comparison(accounts: dict) -> dict[str, bool]:
    d, s = accounts["dynamic"], accounts["static"]
    a, b = d["metrics"], s["metrics"]
    return {
        "net_return": bool(a["total_return"] > b["total_return"]),
        "drawdown": bool(a["max_drawdown"] > b["max_drawdown"]),
        "volatility": bool(a["annual_volatility"] < b["annual_volatility"]),
        "risk_per_buy": bool(d["daily_risk_bp"] < s["daily_risk_bp"]),
        "sharpe": bool(a["sharpe"] > b["sharpe"]),
    }
