from datetime import date

import pandas as pd

from qtrade.backtest.engine import BacktestEngine
from qtrade.strategies.base import Signal, Strategy, StrategyContext


class _SparseLoader:
    def get_daily_bars(self, symbol, **kwargs):
        dates = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
        if symbol == "000001.SZ":
            dates = [dates[0], dates[-1]]
        return pd.DataFrame({
            "date": pd.to_datetime(dates), "symbol": symbol,
            "open": 10.0, "close": 10.0, "high": 10.1, "low": 9.9,
            "volume": 1_000_000, "amount": 10_000_000,
        })


class _SparseStrategy(Strategy):
    id = "sparse_test"

    def __init__(self):
        super().__init__(universe=["000001.SZ", "600000.SH"])
        self.calls = []

    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        self.calls.append((ctx.symbol, ctx.ts.date(), ctx.history.iloc[-1]["date"].date()))
        if ctx.symbol == "000001.SZ" and len(ctx.history) == 1:
            return [Signal(symbol=ctx.symbol, action="BUY", quantity=100)]
        return []


def test_missing_bar_does_not_repeat_old_signal_or_stack_fills():
    strategy = _SparseStrategy()
    result = BacktestEngine(
        strategy=strategy, loader=_SparseLoader(),
        start=date(2024, 1, 2), end=date(2024, 1, 5),
        slippage_bps=0,
    ).run()
    assert all(current == bar_day for _, current, bar_day in strategy.calls)
    assert len(strategy.calls) == 6
    assert result.trade_count == 1
    assert result.trades[0]["quantity"] == 100
    assert result.trades[0]["execution_ts"].startswith("2024-01-05")
    assert len(result.equity_curve) == 5
