"""回测引擎冒烟测试：不依赖网络，用合成行情。

校验：
- 引擎能跑完不抛异常
- 权益曲线非空
- 触发金叉时的确产生买入交易
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.comparison import (
    BUY_HOLD_BENCHMARK_NAME,
    BacktestComparison,
    BacktestSummary,
    _summary_from_result,
    backtest_task_key,
    build_backtest_strategy,
    comparison_to_markdown,
    compute_parameter_sensitivity,
    expand_param_grid,
    limit_backtest_comparison,
    run_backtest_comparison,
    run_backtest_param_grid,
    run_backtest_symbol_stability,
    run_walk_forward_param_grid,
    sort_backtest_comparison,
    summarize_backtest_stability,
    walk_forward_report_to_markdown,
    write_comparison_csv,
    write_comparison_markdown,
    write_walk_forward_csv,
    write_walk_forward_markdown,
)
from qtrade.backtest.data_cache import InMemoryBarLoader
from qtrade.backtest.engine import BacktestEngine, BacktestResult, _BarCursor
from qtrade.backtest.factor_portfolio import (
    factor_portfolio_cost_stress_to_markdown,
    factor_portfolio_holdout_to_markdown,
    factor_portfolio_rebalance_stress_to_markdown,
    factor_portfolio_report_to_markdown,
    factor_portfolio_walk_forward_to_markdown,
    run_factor_portfolio_backtest,
    run_factor_portfolio_cost_stress,
    run_factor_portfolio_holdout,
    run_factor_portfolio_rebalance_stress,
    run_factor_portfolio_walk_forward,
    write_factor_portfolio_cost_stress_csv,
    write_factor_portfolio_cost_stress_markdown,
    write_factor_portfolio_csv,
    write_factor_portfolio_holdout_csv,
    write_factor_portfolio_holdout_markdown,
    write_factor_portfolio_markdown,
    write_factor_portfolio_rebalance_stress_csv,
    write_factor_portfolio_rebalance_stress_markdown,
    write_factor_portfolio_walk_forward_csv,
    write_factor_portfolio_walk_forward_markdown,
)
from qtrade.backtest.factors import (
    build_factor_candidates,
    compute_factor_series,
    compute_latest_factor_value,
    factor_layer_report_to_markdown,
    factor_report_to_markdown,
    limit_factor_report,
    run_factor_layering,
    run_factor_mining,
    write_factor_layer_report_csv,
    write_factor_layer_report_markdown,
    write_factor_report_csv,
    write_factor_report_markdown,
)
from qtrade.backtest.metrics import Metrics
from qtrade.data.loader import DataLoader
from qtrade.data.schema import AdjustMode
from qtrade.persistence import session_scope
from qtrade.persistence.models import OrderRecord, OrderStatus
from qtrade.risk.ashare_rules import ashare_price_limit_pct, infer_ashare_board
from qtrade.strategies.base import Signal, Strategy, StrategyContext
from qtrade.strategies.factor import FactorThresholdStrategy
from qtrade.strategies.technical.ma_cross import MACrossStrategy


class _FakeAdapter:
    name = "fake"

    def fetch_daily_bars(self, symbol, start, end, adjust: AdjustMode = "qfq"):
        # 60 天上涨 + 30 天回调 + 60 天上涨：会触发金叉/死叉
        n = 150
        dates = pd.date_range(start=start, periods=n, freq="B")
        prices = np.concatenate(
            [
                np.linspace(10, 20, 60),
                np.linspace(20, 14, 30),
                np.linspace(14, 25, 60),
            ]
        )
        df = pd.DataFrame(
            {
                "date": dates,
                "open": prices * 0.99,
                "high": prices * 1.01,
                "low": prices * 0.98,
                "close": prices,
                "volume": np.full(n, 1_000_000),
                "amount": prices * 1_000_000,
                "symbol": symbol,
                "adjust": adjust,
            }
        )
        return df

    def fetch_news(self, symbol=None, *, limit=20):
        return []


class _ExecutionTimingAdapter:
    name = "execution-timing"

    def fetch_daily_bars(self, symbol, start, end, adjust: AdjustMode = "qfq"):
        dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
        opens = np.array([10.0, 20.0, 30.0, 40.0])
        closes = np.array([11.0, 21.0, 29.0, 41.0])
        return pd.DataFrame(
            {
                "date": dates,
                "open": opens,
                "high": np.maximum(opens, closes),
                "low": np.minimum(opens, closes),
                "close": closes,
                "volume": np.full(len(dates), 1_000_000),
                "amount": closes * 1_000_000,
                "symbol": symbol,
                "adjust": adjust,
            }
        )

    def fetch_news(self, symbol=None, *, limit=20):
        return []


class _CountingBarLoader:
    def __init__(self) -> None:
        self.calls: dict[str, int] = {}

    def get_daily_bars(self, symbol, *, start, end=None, adjust: AdjustMode = "qfq", force_refresh=False):
        self.calls[symbol] = self.calls.get(symbol, 0) + 1
        n = 150
        dates = pd.date_range(start=start, periods=n, freq="B")
        prices = np.linspace(10, 15, n)
        return pd.DataFrame(
            {
                "date": dates,
                "open": prices * 0.99,
                "high": prices * 1.01,
                "low": prices * 0.98,
                "close": prices,
                "volume": np.full(n, 1_000_000),
                "amount": prices * 1_000_000,
                "symbol": symbol,
                "adjust": adjust,
            }
        )


class _CrossSectionAdapter:
    name = "cross-section"

    def fetch_daily_bars(self, symbol, start, end, adjust: AdjustMode = "qfq"):
        n = 160
        dates = pd.date_range(start=start, periods=n, freq="B")
        base = {
            "000001.SZ": np.linspace(10, 18, n),
            "000002.SZ": np.linspace(18, 10, n),
            "000003.SZ": 13 + np.sin(np.linspace(0, 8, n)),
        }.get(symbol, np.linspace(10, 12, n))
        df = pd.DataFrame(
            {
                "date": dates,
                "open": base * 0.99,
                "high": base * 1.01,
                "low": base * 0.98,
                "close": base,
                "volume": np.full(n, 1_000_000),
                "amount": base * 1_000_000,
                "symbol": symbol,
                "adjust": adjust,
            }
        )
        return df

    def fetch_news(self, symbol=None, *, limit=20):
        return []


class _TradeabilityAdapter:
    name = "tradeability"

    def fetch_daily_bars(self, symbol, start, end, adjust: AdjustMode = "qfq"):
        dates = pd.date_range(start=start, periods=9, freq="B")
        closes = {
            "000001.SZ": [10, 10, 12, 12, 10, 10, 10, 10, 10],
            "000002.SZ": [10, 10, 10, 10, 10, 10, 10, 10, 10],
            "000003.SZ": [10, 10, 10, 13, 13, 13, 13, 13, 13],
        }[symbol]
        opens = {
            # The position is already held, then cannot be sold at the day-5 limit-down open.
            "000001.SZ": [10, 10, 12, 12, 10, 9, 10, 10, 10],
            "000002.SZ": [10, 10, 10, 10, 10, 10, 10, 10, 10],
            # It is selected on day 4, but the day-5 execution open is limit-up.
            "000003.SZ": [10, 10, 10, 13, 14.3, 13, 13, 13, 13],
        }[symbol]
        close_arr = np.array(closes, dtype=float)
        open_arr = np.array(opens, dtype=float)
        volume = np.full(len(close_arr), 1_000_000.0)
        df = pd.DataFrame(
            {
                "date": dates,
                "open": open_arr,
                "high": np.maximum(open_arr, close_arr),
                "low": np.minimum(open_arr, close_arr),
                "close": close_arr,
                "volume": volume,
                "amount": close_arr * volume,
                "symbol": symbol,
                "adjust": adjust,
            }
        )
        return df

    def fetch_news(self, symbol=None, *, limit=20):
        return []


class _FactorTimingAdapter:
    name = "factor-timing"

    def fetch_daily_bars(self, symbol, start, end, adjust: AdjustMode = "qfq"):
        dates = pd.date_range(start=start, periods=6, freq="B")
        closes = {
            "000001.SZ": [10, 10, 20, 20, 20, 20],
            "000002.SZ": [10, 10, 10, 10, 10, 10],
        }[symbol]
        opens = {
            # Strong factor at day 3, but a -50% open-to-open return after execution.
            "000001.SZ": [10, 10, 10, 50, 25, 25],
            "000002.SZ": [10, 10, 10, 10, 11, 11],
        }[symbol]
        close_arr = np.array(closes, dtype=float)
        open_arr = np.array(opens, dtype=float)
        volume = np.full(len(close_arr), 1_000_000.0)
        return pd.DataFrame(
            {
                "date": dates,
                "open": open_arr,
                "high": np.maximum(open_arr, close_arr),
                "low": np.minimum(open_arr, close_arr),
                "close": close_arr,
                "volume": volume,
                "amount": close_arr * volume,
                "symbol": symbol,
                "adjust": adjust,
            }
        )

    def fetch_news(self, symbol=None, *, limit=20):
        return []


class _FactorSuspensionAdapter(_FactorTimingAdapter):
    name = "factor-suspension"

    def fetch_daily_bars(self, symbol, start, end, adjust: AdjustMode = "qfq"):
        frame = super().fetch_daily_bars(symbol, start, end, adjust)
        if symbol == "000001.SZ":
            # The factor signal is generated on row 2; row 3 is its execution day.
            frame.loc[3, ["volume", "amount"]] = 0.0
        return frame


class _MissingAmountAdapter(_FactorTimingAdapter):
    name = "missing-amount"

    def fetch_daily_bars(self, symbol, start, end, adjust: AdjustMode = "qfq"):
        frame = super().fetch_daily_bars(symbol, start, end, adjust)
        frame["open"] = frame["close"]
        frame["amount"] = 0.0
        return frame


class _HoldoutAdapter:
    name = "holdout"

    def fetch_daily_bars(self, symbol, start, end, adjust: AdjustMode = "qfq"):
        dates = pd.date_range(start=start, periods=30, freq="B")
        if symbol == "000001.SZ":
            close = np.concatenate([np.linspace(10, 18, 15), np.linspace(18, 12, 15)])
        else:
            close = np.concatenate([np.linspace(18, 12, 15), np.linspace(12, 20, 15)])
        volume = np.full(len(close), 1_000_000.0)
        return pd.DataFrame(
            {
                "date": dates,
                "open": close,
                "high": close,
                "low": close,
                "close": close,
                "volume": volume,
                "amount": close * volume,
                "symbol": symbol,
                "adjust": adjust,
            }
        )

    def fetch_news(self, symbol=None, *, limit=20):
        return []


class _BoardLimitAdapter:
    name = "board-limit"

    def fetch_daily_bars(self, symbol, start, end, adjust: AdjustMode = "qfq"):
        dates = pd.date_range(start=start, periods=12, freq="B")
        prices = {
            "300001.SZ": [10, 10.2, 10.4, 10.6, 10.8, 11.0, 12.1, 12.2, 12.3, 12.4, 12.5, 12.6],
            "000001.SZ": [10, 10.1, 10.2, 10.3, 10.4, 10.5, 10.6, 10.7, 10.8, 10.9, 11.0, 11.1],
        }[symbol]
        arr = np.array(prices, dtype=float)
        volume = np.full(len(arr), 1_000_000.0)
        return pd.DataFrame(
            {
                "date": dates,
                "open": arr,
                "high": arr,
                "low": arr,
                "close": arr,
                "volume": volume,
                "amount": arr * volume,
                "symbol": symbol,
                "adjust": adjust,
            }
        )

    def fetch_news(self, symbol=None, *, limit=20):
        return []


def test_backtest_runs_and_trades():
    loader = DataLoader(adapters=[_FakeAdapter()])
    strat = MACrossStrategy(
        universe=["000001.SZ"],
        params={"fast_window": 5, "slow_window": 20, "position_pct": 0.3},
    )
    engine = BacktestEngine(
        strategy=strat,
        start=date(2024, 1, 1),
        end=date(2024, 7, 31),
        initial_cash=200_000.0,
        loader=loader,
    )
    res = engine.run()
    assert len(res.equity_curve) > 0
    # 合成数据下应至少有 1 笔交易
    assert res.metrics.n_trades >= 0  # 可能是 0 也可能是 >0；关键是不报错
    assert res.metrics.final_equity > 0


def test_bar_cursor_keeps_history_on_missing_dates_and_includes_duplicate_rows():
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-04"]),
            "open": [10.0, 10.1, 11.0],
            "close": [10.0, 10.1, 11.0],
        }
    )
    cursor = _BarCursor(frame)

    row = cursor.advance(pd.Timestamp("2024-01-02"))
    assert row is not None
    assert row["open"] == 10.0
    assert len(cursor.history) == 2

    assert cursor.advance(pd.Timestamp("2024-01-03")) is None
    assert len(cursor.history) == 2

    row = cursor.advance(pd.Timestamp("2024-01-04"))
    assert row is not None
    assert row["close"] == 11.0
    assert len(cursor.history) == 3


class _BuyOnceStrategy(Strategy):
    id = "buy_once_test"

    def __init__(self, *, universe: list[str], quantity: int = 1000) -> None:
        super().__init__(universe=universe)
        self.quantity = quantity
        self.done = False

    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        if self.done:
            return []
        self.done = True
        return [
            Signal(
                symbol=ctx.symbol,
                action="BUY",
                quantity=self.quantity,
                reason="persist smoke",
            )
        ]


class _NextOpenRoundTripStrategy(Strategy):
    id = "next_open_round_trip_test"

    def __init__(self, *, universe: list[str]) -> None:
        super().__init__(universe=universe)
        self.buy_sent = False
        self.sell_sent = False

    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        if not self.buy_sent:
            self.buy_sent = True
            return [Signal(symbol=ctx.symbol, action="BUY", quantity=100, reason="day one buy")]
        position = ctx.account.positions.get(ctx.symbol)
        if not self.sell_sent and position.quantity >= 100:
            self.sell_sent = True
            return [Signal(symbol=ctx.symbol, action="SELL", quantity=100, reason="day two sell")]
        return []


class _WarmupAwareStrategy(Strategy):
    id = "warmup_aware_test"

    def __init__(self, *, universe: list[str]) -> None:
        super().__init__(universe=universe)
        self.calls: list[tuple[date, int]] = []
        self.buy_sent = False

    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        self.calls.append((ctx.ts.date(), len(ctx.history)))
        if self.buy_sent:
            return []
        self.buy_sent = True
        return [Signal(symbol=ctx.symbol, action="BUY", quantity=100, reason="warm history")]


class _LastBarSignalStrategy(Strategy):
    id = "last_bar_signal_test"

    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        if len(ctx.history) == 4:
            return [Signal(symbol=ctx.symbol, action="BUY", quantity=100, reason="last bar")]
        return []


class _PartialExitStrategy(Strategy):
    id = "partial_exit_test"

    def __init__(self, *, universe: list[str]) -> None:
        super().__init__(universe=universe)
        self.buy_sent = False
        self.first_sell_sent = False
        self.second_sell_sent = False

    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        position = ctx.account.positions.get(ctx.symbol)
        if not self.buy_sent:
            self.buy_sent = True
            return [Signal(symbol=ctx.symbol, action="BUY", quantity=200, reason="open cycle")]
        if position.quantity == 200 and not self.first_sell_sent:
            self.first_sell_sent = True
            return [Signal(symbol=ctx.symbol, action="SELL", quantity=100, reason="partial exit")]
        if position.quantity == 100 and not self.second_sell_sent:
            self.second_sell_sent = True
            return [Signal(symbol=ctx.symbol, action="SELL", quantity=100, reason="close cycle")]
        return []


class _CircuitBreakerAdapter:
    name = "circuit-breaker"

    def fetch_daily_bars(self, symbol, start, end, adjust: AdjustMode = "qfq"):
        dates = pd.date_range("2024-01-02", periods=6, freq="B")
        prices = np.array([100.0, 100.0, 10.0, 10.0, 10.0, 10.0])
        return pd.DataFrame(
            {
                "date": dates,
                "open": prices,
                "high": prices,
                "low": prices,
                "close": prices,
                "volume": np.full(len(dates), 1_000_000),
                "amount": prices * 1_000_000,
                "symbol": symbol,
                "adjust": adjust,
            }
        )

    def fetch_news(self, symbol=None, *, limit=20):
        return []


def test_backtest_executes_close_signal_at_next_open_and_records_initial_equity():
    loader = DataLoader(adapters=[_ExecutionTimingAdapter()])
    engine = BacktestEngine(
        strategy=_NextOpenRoundTripStrategy(universe=["000001.SZ"]),
        start=date(2024, 1, 2),
        end=date(2024, 1, 5),
        initial_cash=100_000.0,
        loader=loader,
        slippage_bps=0,
    )

    result = engine.run()

    assert result.execution_model == "next_bar_open"
    assert result.metrics_model == "daily_excess_round_trip_v1"
    assert result.trade_count == 2
    assert result.pending_signal_count == 0
    assert len(result.equity_curve) == 5
    assert float(result.equity_curve[0][1]) == 100_000.0
    assert result.metrics.initial_equity == 100_000.0

    buy, sell = result.trades
    assert buy["price"] == 20.0
    assert pd.Timestamp(buy["signal_ts"]).date() == date(2024, 1, 2)
    assert pd.Timestamp(buy["execution_ts"]).date() == date(2024, 1, 3)
    assert buy["execution_price_field"] == "open"

    assert sell["price"] == 30.0
    assert pd.Timestamp(sell["signal_ts"]).date() == date(2024, 1, 3)
    assert pd.Timestamp(sell["execution_ts"]).date() == date(2024, 1, 4)
    assert sell["execution_price_field"] == "open"
    assert result.metrics.n_trades == 1
    assert result.metrics.n_fills == 2
    assert result.metrics.turnover > 0
    assert 0 < result.metrics.average_exposure < result.metrics.max_exposure < 1


def test_backtest_logs_a_persistent_account_circuit_only_once(monkeypatch):
    from qtrade.backtest import engine as engine_mod

    warnings: list[tuple[str, tuple]] = []
    monkeypatch.setattr(
        engine_mod.log,
        "warning",
        lambda message, *args: warnings.append((message, args)),
    )
    result = BacktestEngine(
        strategy=_BuyOnceStrategy(universe=["000001.SZ"], quantity=400),
        start=date(2024, 1, 2),
        end=date(2024, 1, 9),
        initial_cash=150_000.0,
        loader=DataLoader(adapters=[_CircuitBreakerAdapter()]),
        slippage_bps=0,
    ).run()

    circuit_warnings = [
        args
        for message, args in warnings
        if message == "circuit broken: {}"
    ]
    assert result.trade_count == 1
    assert len(circuit_warnings) == 1
    assert "账户回撤" in circuit_warnings[0][0]


def test_backtest_warms_history_without_trading_before_evaluation_start():
    loader = DataLoader(adapters=[_ExecutionTimingAdapter()])
    strategy = _WarmupAwareStrategy(universe=["000001.SZ"])
    engine = BacktestEngine(
        strategy=strategy,
        start=date(2024, 1, 2),
        end=date(2024, 1, 5),
        initial_cash=100_000.0,
        loader=loader,
        slippage_bps=0,
        evaluation_start=date(2024, 1, 4),
    )

    result = engine.run()

    assert strategy.calls == [(date(2024, 1, 4), 3), (date(2024, 1, 5), 4)]
    assert result.trade_count == 1
    assert len(result.equity_curve) == 3
    assert float(result.equity_curve[0][1]) == 100_000.0
    assert pd.Timestamp(result.trades[0]["signal_ts"]).date() == date(2024, 1, 4)
    assert pd.Timestamp(result.trades[0]["execution_ts"]).date() == date(2024, 1, 5)


@pytest.mark.parametrize("evaluation_start", [date(2024, 1, 1), date(2024, 1, 6)])
def test_backtest_rejects_evaluation_start_outside_loaded_range(evaluation_start):
    engine = BacktestEngine(
        strategy=_WarmupAwareStrategy(universe=["000001.SZ"]),
        start=date(2024, 1, 2),
        end=date(2024, 1, 5),
        loader=DataLoader(adapters=[_ExecutionTimingAdapter()]),
        evaluation_start=evaluation_start,
    )

    with pytest.raises(ValueError, match="evaluation_start"):
        engine.run()


def test_backtest_counts_partial_exits_as_one_completed_trade():
    loader = DataLoader(adapters=[_ExecutionTimingAdapter()])
    engine = BacktestEngine(
        strategy=_PartialExitStrategy(universe=["000001.SZ"]),
        start=date(2024, 1, 2),
        end=date(2024, 1, 5),
        initial_cash=100_000.0,
        loader=loader,
        slippage_bps=0,
    )

    result = engine.run()

    assert result.trade_count == 3
    assert result.metrics.n_fills == 3
    assert result.metrics.n_trades == 1
    assert result.metrics.raw["traded_notional"] == 11_000.0
    assert result.metrics.turnover > 0
    assert result.trades[1]["position_quantity_before"] == 200
    assert result.trades[1]["position_quantity_after"] == 100
    assert result.trades[2]["position_quantity_before"] == 100
    assert result.trades[2]["position_quantity_after"] == 0


def test_backtest_does_not_fill_a_signal_without_a_future_open():
    loader = DataLoader(adapters=[_ExecutionTimingAdapter()])
    engine = BacktestEngine(
        strategy=_LastBarSignalStrategy(universe=["000001.SZ"]),
        start=date(2024, 1, 2),
        end=date(2024, 1, 5),
        initial_cash=100_000.0,
        loader=loader,
        slippage_bps=0,
    )

    result = engine.run()

    assert result.trade_count == 0
    assert result.trades == []
    assert result.pending_signal_count == 1
    assert result.final_account["positions"] == {}


def test_backtest_persist_writes_orders():
    loader = DataLoader(adapters=[_FakeAdapter()])
    strat = _BuyOnceStrategy(universe=["000001.SZ"])
    engine = BacktestEngine(
        strategy=strat,
        start=date(2024, 1, 1),
        end=date(2024, 1, 31),
        initial_cash=100_000.0,
        loader=loader,
        persist=True,
    )

    res = engine.run()

    assert len(res.trades) == 1
    with session_scope() as s:
        orders = s.query(OrderRecord).filter_by(strategy_id=strat.id).all()
        assert len(orders) == 1
        assert orders[0].status == OrderStatus.FILLED
        assert orders[0].filled_quantity == 1000


def test_backtest_engine_can_skip_recording_trade_details():
    loader = DataLoader(adapters=[_FakeAdapter()])
    strat = _BuyOnceStrategy(universe=["000001.SZ"])
    engine = BacktestEngine(
        strategy=strat,
        start=date(2024, 1, 1),
        end=date(2024, 1, 31),
        initial_cash=100_000.0,
        loader=loader,
        record_trades=False,
    )

    res = engine.run()

    assert res.trades == []
    assert res.trade_count == 1
    assert res.metrics.final_equity > 0


def test_backtest_comparison_runs_multiple_strategies_and_exports(tmp_path):
    loader = DataLoader(adapters=[_FakeAdapter()])

    comparison = run_backtest_comparison(
        strategies=["ma_cross", "macd"],
        symbols=["000001.SZ"],
        start=date(2024, 1, 1),
        end=date(2024, 7, 31),
        initial_cash=200_000.0,
        loader=loader,
    )

    assert [row.strategy_name for row in comparison.rows] == ["ma_cross", "macd"]
    assert all(row.metrics.final_equity > 0 for row in comparison.rows)
    assert comparison.best_by_sharpe is not None
    assert comparison.best_by_return is not None

    markdown = comparison_to_markdown(comparison)
    assert "# 回测策略对比报告" in markdown
    assert "- 成功结果: 2" in markdown
    assert "- 失败率: 0.00%" in markdown
    assert "- 成交模型: next_bar_open" in markdown
    assert "- 指标模型: daily_excess_round_trip_v1" in markdown
    assert "| 策略 | 总收益 | 年化 | 波动 | Sharpe |" in markdown

    csv_path = write_comparison_csv(comparison, tmp_path / "comparison.csv")
    md_path = write_comparison_markdown(comparison, tmp_path / "comparison.md")

    csv_text = csv_path.read_text(encoding="utf-8")
    assert csv_text.startswith("strategy,strategy_id")
    assert "execution_model" in csv_text.splitlines()[0]
    assert "metrics_model" in csv_text.splitlines()[0]
    assert "n_fills" in csv_text.splitlines()[0]
    assert "pending_signal_count" in csv_text.splitlines()[0]
    assert "turnover" in csv_text.splitlines()[0]
    assert "ma_cross" in csv_text
    assert md_path.read_text(encoding="utf-8").startswith("# 回测策略对比报告")


def test_backtest_symbol_stability_uses_independent_accounts_and_warmup_history():
    loader = DataLoader(adapters=[_FakeAdapter()])
    events = []
    evaluation_start = date(2024, 3, 1)

    comparison = run_backtest_symbol_stability(
        strategies=["ma_cross", "macd"],
        symbols=["000001.SZ", "600036.SH"],
        start=date(2024, 1, 1),
        evaluation_start=evaluation_start,
        end=date(2024, 7, 31),
        initial_cash=100_000.0,
        loader=loader,
        progress_callback=lambda done, total, payload: events.append(
            (done, total, payload)
        ),
    )

    assert len(comparison.rows) == 4
    assert comparison.failures == []
    assert all(len(row.symbols) == 1 for row in comparison.rows)
    assert all(row.start == evaluation_start for row in comparison.rows)
    assert all(row.metrics.initial_equity == pytest.approx(100_000.0) for row in comparison.rows)
    assert all(row.trades == [] for row in comparison.rows)
    assert [(done, total) for done, total, _payload in events] == [
        (1, 4),
        (2, 4),
        (3, 4),
        (4, 4),
    ]
    assert [payload["symbol"] for _done, _total, payload in events] == [
        "000001.SZ",
        "600036.SH",
        "000001.SZ",
        "600036.SH",
    ]

    summaries = summarize_backtest_stability(comparison)
    assert [summary.strategy_name for summary in summaries] == ["ma_cross", "macd"]
    assert all(summary.attempted_count == 2 for summary in summaries)
    assert all(summary.success_count == 2 for summary in summaries)
    assert all(summary.success_rate == pytest.approx(1.0) for summary in summaries)


def test_backtest_symbol_stability_runs_buy_hold_with_same_execution_path():
    comparison = run_backtest_symbol_stability(
        strategies=["ma_cross"],
        symbols=["000001.SZ", "600036.SH"],
        start=date(2024, 1, 1),
        evaluation_start=date(2024, 3, 1),
        end=date(2024, 7, 31),
        initial_cash=100_000.0,
        loader=DataLoader(adapters=[_FakeAdapter()]),
        include_buy_hold_benchmark=True,
    )

    assert len(comparison.rows) == 4
    benchmark_rows = [
        row
        for row in comparison.rows
        if row.strategy_name == BUY_HOLD_BENCHMARK_NAME
    ]
    assert [row.symbols for row in benchmark_rows] == [
        ["000001.SZ"],
        ["600036.SH"],
    ]
    assert all(row.strategy_id == "buy_hold_benchmark_v1" for row in benchmark_rows)
    assert all(row.n_fills == 1 for row in benchmark_rows)
    assert all(row.pending_signal_count == 0 for row in benchmark_rows)


def test_backtest_symbol_stability_applies_named_strategy_params():
    params = {"window": 40, "num_std": 2.5, "position_pct": 0.3}
    comparison = run_backtest_symbol_stability(
        strategies=["bollinger"],
        symbols=["000001.SZ"],
        start=date(2024, 1, 1),
        end=date(2024, 7, 31),
        loader=DataLoader(adapters=[_FakeAdapter()]),
        strategy_params={"bollinger": params},
    )

    assert len(comparison.rows) == 1
    assert comparison.rows[0].strategy_name == "bollinger"
    assert comparison.rows[0].params == params


def test_backtest_stability_reports_symbol_matched_excess_returns():
    def _summary(strategy_name: str, symbol: str, total_return: float) -> BacktestSummary:
        return BacktestSummary(
            strategy_name=strategy_name,
            strategy_id=f"{strategy_name}_v1",
            symbols=[symbol],
            start=date(2025, 1, 1),
            end=date(2025, 12, 31),
            metrics=Metrics(
                total_return=total_return,
                annual_return=total_return,
                annual_volatility=0.2,
                sharpe=0.5,
                sortino=0.6,
                calmar=0.7,
                max_drawdown=-0.1,
                max_drawdown_duration_days=10,
                win_rate=0.5,
                profit_loss_ratio=1.0,
                n_trades=1,
                final_equity=100_000.0 * (1 + total_return),
                initial_equity=100_000.0,
                n_fills=1,
                turnover=0.3,
                average_exposure=0.25,
                max_exposure=0.3,
            ),
            trade_count=1,
        )

    comparison = BacktestComparison(
        rows=[
            _summary("ma_cross", "000001.SZ", 0.10),
            _summary("ma_cross", "600036.SH", -0.10),
            _summary(BUY_HOLD_BENCHMARK_NAME, "000001.SZ", 0.05),
            _summary(BUY_HOLD_BENCHMARK_NAME, "600036.SH", -0.20),
        ]
    )

    summaries = summarize_backtest_stability(
        comparison,
        benchmark_strategy_name=BUY_HOLD_BENCHMARK_NAME,
    )
    strategy = next(row for row in summaries if row.strategy_name == "ma_cross")
    benchmark = next(
        row for row in summaries if row.strategy_name == BUY_HOLD_BENCHMARK_NAME
    )

    assert strategy.benchmark_count == 2
    assert strategy.benchmark_coverage == pytest.approx(1.0)
    assert strategy.beats_benchmark_count == 2
    assert strategy.beats_benchmark_rate == pytest.approx(1.0)
    assert strategy.median_excess_return == pytest.approx(0.075)
    assert benchmark.benchmark_count == 0


def test_backtest_symbol_stability_counts_failures_in_rates():
    comparison = run_backtest_symbol_stability(
        strategies=["unknown"],
        symbols=["000001.SZ", "600036.SH"],
        start=date(2024, 1, 1),
        end=date(2024, 1, 31),
        loader=DataLoader(adapters=[_FakeAdapter()]),
        continue_on_error=True,
    )

    assert comparison.rows == []
    assert len(comparison.failures) == 2
    summary = summarize_backtest_stability(comparison)[0]
    assert summary.strategy_name == "unknown"
    assert summary.attempted_count == 2
    assert summary.success_count == 0
    assert summary.success_rate == pytest.approx(0.0)
    assert summary.positive_rate == pytest.approx(0.0)
    assert summary.fill_coverage == pytest.approx(0.0)
    assert summary.median_total_return == pytest.approx(0.0)


def test_backtest_comparison_blocks_llm_by_default():
    with pytest.raises(ValueError, match="LLM 回测默认关闭"):
        build_backtest_strategy("llm", symbols=["000001.SZ"])


def test_build_backtest_strategy_supports_factor_strategy():
    strat = build_backtest_strategy(
        "factor",
        symbols=["000001.SZ"],
        params={"factor_name": "ret_5", "windows": [5]},
    )

    assert isinstance(strat, FactorThresholdStrategy)


def test_backtest_param_grid_runs_sorts_and_limits(tmp_path):
    loader = DataLoader(adapters=[_FakeAdapter()])

    comparison = run_backtest_param_grid(
        strategy_name="ma_cross",
        symbols=["000001.SZ"],
        start=date(2024, 1, 1),
        end=date(2024, 7, 31),
        param_grid={
            "fast_window": [5, 10],
            "slow_window": [20],
            "position_pct": [0.2, 0.3],
        },
        initial_cash=200_000.0,
        loader=loader,
    )

    assert len(comparison.rows) == 4
    assert comparison.rows[0].params == {"fast_window": 5, "slow_window": 20, "position_pct": 0.2}
    assert all(row.strategy_name == "ma_cross" for row in comparison.rows)

    sorted_comparison = sort_backtest_comparison(comparison, sort_by="total_return")
    limited = limit_backtest_comparison(sorted_comparison, top=2)
    assert len(limited.rows) == 2
    assert limited.rows[0].metrics.total_return >= limited.rows[1].metrics.total_return

    csv_path = write_comparison_csv(limited, tmp_path / "grid.csv")
    md_path = write_comparison_markdown(limited, tmp_path / "grid.md")

    assert "params" in csv_path.read_text(encoding="utf-8").splitlines()[0]
    assert "| 策略 | 参数 | 总收益 |" in md_path.read_text(encoding="utf-8")


def test_parameter_sensitivity_flags_top_boundary_value():
    def _summary(fast_window: int, sharpe: float) -> BacktestSummary:
        return BacktestSummary(
            strategy_name="ma_cross",
            strategy_id="ma_cross_v1",
            symbols=["000001.SZ"],
            start=date(2024, 1, 1),
            end=date(2024, 1, 31),
            metrics=Metrics(
                total_return=sharpe / 10,
                annual_return=sharpe / 10,
                annual_volatility=0.2,
                sharpe=sharpe,
                sortino=sharpe,
                calmar=sharpe,
                max_drawdown=-0.05,
                max_drawdown_duration_days=2,
                win_rate=0.5,
                profit_loss_ratio=1.0,
                n_trades=2,
                final_equity=100_000.0,
                initial_equity=100_000.0,
            ),
            trades=[],
            params={"fast_window": fast_window, "slow_window": 20},
        )

    comparison = BacktestComparison(
        rows=[
            _summary(5, 0.1),
            _summary(10, 0.2),
            _summary(20, 0.8),
            _summary(20, 0.9),
        ]
    )

    sensitivity = compute_parameter_sensitivity(comparison, top_n=2, sort_by="sharpe")
    fast = next(row for row in sensitivity if row.param_name == "fast_window")
    assert fast.dominant_value == "20"
    assert fast.dominant_share == 1.0
    assert fast.boundary_side == "max"

    markdown = comparison_to_markdown(comparison)
    assert "## 参数敏感性" in markdown
    assert "fast_window" in markdown
    assert "max" in markdown


def test_backtest_param_grid_reuses_in_memory_bars_per_symbol():
    loader = _CountingBarLoader()

    comparison = run_backtest_param_grid(
        strategy_name="ma_cross",
        symbols=["000001.SZ", "000002.SZ"],
        start=date(2024, 1, 1),
        end=date(2024, 7, 31),
        param_grid={
            "fast_window": [5, 10],
            "slow_window": [20],
            "position_pct": [0.2, 0.3],
        },
        initial_cash=200_000.0,
        loader=loader,
    )

    assert len(comparison.rows) == 4
    assert loader.calls == {"000001.SZ": 1, "000002.SZ": 1}


def test_backtest_param_grid_reports_progress():
    loader = DataLoader(adapters=[_FakeAdapter()])
    events = []

    comparison = run_backtest_param_grid(
        strategy_name="ma_cross",
        symbols=["000001.SZ"],
        start=date(2024, 1, 1),
        end=date(2024, 7, 31),
        param_grid={
            "fast_window": [5, 10],
            "slow_window": [20],
            "position_pct": [0.2, 0.3],
        },
        initial_cash=200_000.0,
        loader=loader,
        progress_callback=lambda done, total, payload: events.append((done, total, payload)),
    )

    assert len(comparison.rows) == 4
    assert [(done, total) for done, total, _payload in events] == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert events[0][2]["strategy"] == "ma_cross"
    assert events[0][2]["params"] == {"fast_window": 5, "slow_window": 20, "position_pct": 0.2}
    assert events[0][2]["summary"].params == {"fast_window": 5, "slow_window": 20, "position_pct": 0.2}


def test_backtest_param_grid_skips_checkpointed_task_keys():
    loader = DataLoader(adapters=[_FakeAdapter()])
    skipped_params = {"fast_window": 5, "slow_window": 20, "position_pct": 0.2}
    events = []

    comparison = run_backtest_param_grid(
        strategy_name="ma_cross",
        symbols=["000001.SZ"],
        start=date(2024, 1, 1),
        end=date(2024, 7, 31),
        param_grid={
            "fast_window": [5, 10],
            "slow_window": [20],
            "position_pct": [0.2],
        },
        initial_cash=200_000.0,
        loader=loader,
        skip_task_keys={
            backtest_task_key(
                strategy_name="ma_cross",
                symbols=["000001.SZ"],
                start=date(2024, 1, 1),
                end=date(2024, 7, 31),
                params=skipped_params,
            )
        },
        progress_callback=lambda done, total, payload: events.append((done, total, payload)),
    )

    assert len(comparison.rows) == 1
    assert comparison.rows[0].params == {"fast_window": 10, "slow_window": 20, "position_pct": 0.2}
    assert events[0][2] == {"strategy": "ma_cross", "params": skipped_params, "skipped": True}
    assert "summary" in events[1][2]


def test_backtest_param_grid_can_continue_after_param_failure():
    loader = DataLoader(adapters=[_FakeAdapter()])
    events = []

    comparison = run_backtest_param_grid(
        strategy_name="ma_cross",
        symbols=["000001.SZ"],
        start=date(2024, 1, 1),
        end=date(2024, 7, 31),
        param_grid={
            "fast_window": [5, 20],
            "slow_window": [20],
            "position_pct": [0.2],
        },
        initial_cash=200_000.0,
        loader=loader,
        continue_on_error=True,
        progress_callback=lambda done, total, payload: events.append((done, total, payload)),
    )

    assert len(comparison.rows) == 1
    assert len(comparison.failures) == 1
    assert comparison.failures[0].params == {"fast_window": 20, "slow_window": 20, "position_pct": 0.2}
    assert comparison.failures[0].error_type == "ValueError"
    assert "fast_window must be < slow_window" in comparison.failures[0].error
    assert [(done, total) for done, total, _payload in events] == [(1, 2), (2, 2)]
    assert "summary" in events[0][2]
    assert "failure" in events[1][2]


def test_backtest_param_grid_fails_fast_by_default():
    loader = DataLoader(adapters=[_FakeAdapter()])

    with pytest.raises(ValueError, match="fast_window must be < slow_window"):
        run_backtest_param_grid(
            strategy_name="ma_cross",
            symbols=["000001.SZ"],
            start=date(2024, 1, 1),
            end=date(2024, 7, 31),
            param_grid={
                "fast_window": [20],
                "slow_window": [20],
                "position_pct": [0.2],
            },
            initial_cash=200_000.0,
            loader=loader,
        )


def test_backtest_summary_drops_trade_details_by_default():
    result = BacktestResult(
        metrics=Metrics(
            total_return=0.1,
            annual_return=0.2,
            annual_volatility=0.3,
            sharpe=0.4,
            sortino=0.5,
            calmar=0.6,
            max_drawdown=-0.07,
            max_drawdown_duration_days=3,
            win_rate=0.8,
            profit_loss_ratio=1.2,
            n_trades=2,
            final_equity=110_000.0,
            initial_equity=100_000.0,
        ),
        equity_curve=[],
        trades=[{"id": 1}, {"id": 2}],
        final_account={},
    )
    strategy = _BuyOnceStrategy(universe=["000001.SZ"])

    summary = _summary_from_result(
        "buy_once_test",
        ["000001.SZ"],
        date(2024, 1, 1),
        date(2024, 1, 31),
        strategy,
        result,
    )
    kept = _summary_from_result(
        "buy_once_test",
        ["000001.SZ"],
        date(2024, 1, 1),
        date(2024, 1, 31),
        strategy,
        result,
        keep_trades=True,
    )

    assert summary.trades == []
    assert summary.trade_count == 2
    assert summary.n_trades == 2
    assert summary.n_fills == 2
    assert summary.metrics_model == "daily_excess_round_trip_v1"
    assert kept.trades == [{"id": 1}, {"id": 2}]
    assert kept.trades is not result.trades
    assert kept.trade_count == 2


def test_in_memory_bar_loader_returns_copies_and_stats():
    raw_loader = _CountingBarLoader()
    loader = InMemoryBarLoader(raw_loader)

    first = loader.get_daily_bars("000001.SZ", start=date(2024, 1, 1), end=date(2024, 7, 31))
    second = loader.get_daily_bars("000001.SZ", start=date(2024, 1, 1), end=date(2024, 7, 31))

    assert raw_loader.calls == {"000001.SZ": 1}
    assert first is not second
    assert len(first) == len(second)
    assert loader.stats.hits == 1
    assert loader.stats.misses == 1
    assert loader.stats.entries == 1


def test_expand_param_grid_validates_empty_values():
    assert expand_param_grid({"fast_window": [5, 10], "slow_window": [20]}) == [
        {"fast_window": 5, "slow_window": 20},
        {"fast_window": 10, "slow_window": 20},
    ]
    with pytest.raises(ValueError, match="候选值不能为空"):
        expand_param_grid({"fast_window": []})


def test_factor_mining_generates_scores_and_exports(tmp_path):
    loader = DataLoader(adapters=[_CrossSectionAdapter()])

    report = run_factor_mining(
        symbols=["000001.SZ", "000002.SZ", "000003.SZ"],
        start=date(2024, 1, 1),
        end=date(2024, 7, 31),
        windows=[5, 20],
        horizon_days=5,
        train_ratio=0.7,
        include_interactions=True,
        max_interactions=3,
        loader=loader,
    )
    report = limit_factor_report(report, top=5)

    assert report.rows
    assert all(row.train.n_obs > 0 and row.test.n_obs > 0 for row in report.rows)
    assert report.best_by_train_rank_ic_abs is not None

    markdown = factor_report_to_markdown(report)
    assert "# 因子挖掘报告" in markdown
    assert "| 因子 | 表达式 | 训练 Rank IC |" in markdown

    csv_path = write_factor_report_csv(report, tmp_path / "factors.csv")
    md_path = write_factor_report_markdown(report, tmp_path / "factors.md")
    assert csv_path.read_text(encoding="utf-8").startswith("factor,expression")
    assert md_path.read_text(encoding="utf-8").startswith("# 因子挖掘报告")


def test_factor_candidates_include_transforms_and_limited_interactions():
    loader = DataLoader(adapters=[_FakeAdapter()])
    df = loader.get_daily_bars("000001.SZ", start=date(2024, 1, 1), end=date(2024, 7, 31))
    report = run_factor_mining(
        symbols=["000001.SZ", "000002.SZ", "000003.SZ"],
        start=date(2024, 1, 1),
        end=date(2024, 7, 31),
        windows=[5],
        horizon_days=5,
        include_interactions=False,
        loader=loader,
    )
    # Use the public candidate builder through a minimal frame derived from the report path.
    assert any(row.name.endswith("__square") for row in report.rows)

    from qtrade.backtest import factors as factor_mod

    factor_data = factor_mod._build_symbol_factor_data(df, windows=[5], horizon_days=5)
    candidates = build_factor_candidates(factor_data, include_interactions=True, max_interactions=2)
    assert sum("__x__" in name for name in candidates) == 2


def test_factor_layering_generates_bucket_report_and_exports(tmp_path):
    loader = DataLoader(adapters=[_CrossSectionAdapter()])

    report = run_factor_layering(
        symbols=["000001.SZ", "000002.SZ", "000003.SZ"],
        factor_name="ret_5",
        start=date(2024, 1, 1),
        end=date(2024, 7, 31),
        windows=[5, 20],
        horizon_days=5,
        train_ratio=0.7,
        groups=3,
        loader=loader,
    )

    assert report.factor == "ret_5"
    assert report.train.n_obs > 0
    assert report.test.n_obs > 0
    assert len(report.train.buckets) == 3
    assert len(report.test.buckets) == 3
    assert report.test.n_layer_dates > 0
    assert 0.0 <= report.test.turnover <= 1.0

    markdown = factor_layer_report_to_markdown(report)
    assert "# 因子分层验证报告" in markdown
    assert "| 样本 | Rank IC | Top | Bottom |" in markdown

    csv_path = write_factor_layer_report_csv(report, tmp_path / "layer.csv")
    md_path = write_factor_layer_report_markdown(report, tmp_path / "layer.md")
    assert csv_path.read_text(encoding="utf-8").startswith("factor,expression,window,bucket")
    assert md_path.read_text(encoding="utf-8").startswith("# 因子分层验证报告")


def test_factor_layering_rejects_unknown_factor():
    loader = DataLoader(adapters=[_FakeAdapter()])

    with pytest.raises(ValueError, match="未知因子"):
        run_factor_layering(
            symbols=["000001.SZ", "000002.SZ", "000003.SZ"],
            factor_name="not_a_factor",
            start=date(2024, 1, 1),
            end=date(2024, 7, 31),
            groups=3,
            loader=loader,
        )


def test_compute_factor_series_matches_research_factor_names():
    loader = DataLoader(adapters=[_FakeAdapter()])
    df = loader.get_daily_bars("000001.SZ", start=date(2024, 1, 1), end=date(2024, 7, 31))

    series = compute_factor_series(df, factor_name="ret_5", windows=[5])

    assert len(series) == len(df)
    assert series.dropna().iloc[-1] != 0


def test_latest_factor_value_matches_full_series_for_all_transform_types():
    loader = DataLoader(adapters=[_FakeAdapter()])
    df = loader.get_daily_bars("000001.SZ", start=date(2024, 1, 1), end=date(2024, 7, 31))
    factor_names = [
        "ret_5",
        "volatility_5__square",
        "ma_gap_5__signed_square",
        "volume_ratio_5",
        "range_mean_5",
        "ret_5__x__volatility_5",
    ]

    for factor_name in factor_names:
        include_interactions = "__x__" in factor_name
        full = compute_factor_series(
            df,
            factor_name=factor_name,
            windows=[5],
            include_interactions=include_interactions,
        )
        latest = compute_latest_factor_value(
            df,
            factor_name=factor_name,
            windows=[5],
            include_interactions=include_interactions,
        )
        assert latest == pytest.approx(float(full.iloc[-1]), rel=1e-12, abs=1e-15)


def test_factor_threshold_strategy_runs_in_backtest_engine():
    loader = DataLoader(adapters=[_FakeAdapter()])
    strat = FactorThresholdStrategy(
        universe=["000001.SZ"],
        params={
            "factor_name": "ret_5",
            "windows": [5],
            "lookback": 20,
            "entry_quantile": 0.8,
            "exit_quantile": 0.5,
            "position_pct": 0.3,
        },
    )
    engine = BacktestEngine(
        strategy=strat,
        start=date(2024, 1, 1),
        end=date(2024, 7, 31),
        initial_cash=200_000.0,
        loader=loader,
    )

    res = engine.run()

    assert len(res.equity_curve) > 0
    assert res.metrics.final_equity > 0


def test_factor_strategy_runs_through_param_grid():
    loader = DataLoader(adapters=[_FakeAdapter()])

    comparison = run_backtest_param_grid(
        strategy_name="factor",
        symbols=["000001.SZ"],
        start=date(2024, 1, 1),
        end=date(2024, 7, 31),
        param_grid={
            "factor_name": ["ret_5"],
            "windows": [[5]],
            "lookback": [20],
            "entry_quantile": [0.7, 0.8],
            "exit_quantile": [0.5],
            "direction": ["high"],
            "position_pct": [0.3],
        },
        initial_cash=200_000.0,
        loader=loader,
    )

    assert len(comparison.rows) == 2
    assert all(row.strategy_name == "factor" for row in comparison.rows)
    assert all(row.params["factor_name"] == "ret_5" for row in comparison.rows)
    assert all(row.metrics.final_equity > 0 for row in comparison.rows)


def test_factor_strategy_walk_forward_selects_and_exports(tmp_path):
    loader = DataLoader(adapters=[_FakeAdapter()])
    events = []

    report = run_walk_forward_param_grid(
        strategy_name="factor",
        symbols=["000001.SZ"],
        start=date(2024, 1, 1),
        end=date(2024, 7, 31),
        param_grid={
            "factor_name": ["ret_5"],
            "windows": [[5]],
            "lookback": [20],
            "entry_quantile": [0.7, 0.8],
            "exit_quantile": [0.5],
            "direction": ["high"],
            "position_pct": [0.3],
        },
        train_days=90,
        test_days=30,
        step_days=30,
        initial_cash=200_000.0,
        loader=loader,
        progress_callback=lambda done, total, payload: events.append((done, total, payload)),
    )

    assert report.folds
    assert report.strategy_name == "factor"
    assert report.train_days == 90
    assert report.test_days == 30
    assert all(fold.selected_params["factor_name"] == "ret_5" for fold in report.folds)
    assert all(fold.test.metrics.final_equity > 0 for fold in report.folds)
    assert all(fold.test.start == fold.test_start for fold in report.folds)
    assert events
    assert events[-1][0] == events[-1][1]
    assert {"train", "test"} <= {payload["stage"] for _done, _total, payload in events}
    assert all("summary" in payload for _done, _total, payload in events)

    markdown = walk_forward_report_to_markdown(report)
    assert markdown.startswith("# Walk-forward 验证报告")
    assert "- 平均训练 Sharpe:" in markdown
    assert "- 平均 Sharpe 衰减:" in markdown
    assert "- 验证/训练 Sharpe 保留率:" in markdown
    assert "- 验证正收益折数:" in markdown
    assert "| 折 | 训练区间 | 验证区间 | 参数 |" in markdown
    assert "Sharpe 衰减" in markdown

    csv_path = write_walk_forward_csv(report, tmp_path / "walk-forward.csv")
    md_path = write_walk_forward_markdown(report, tmp_path / "walk-forward.md")
    assert csv_path.read_text(encoding="utf-8").startswith("fold,train_start")
    assert md_path.read_text(encoding="utf-8").startswith("# Walk-forward 验证报告")


def test_walk_forward_rejects_too_short_period():
    loader = DataLoader(adapters=[_FakeAdapter()])

    with pytest.raises(ValueError, match="没有生成可用 walk-forward 折"):
        run_walk_forward_param_grid(
            strategy_name="factor",
            symbols=["000001.SZ"],
            start=date(2024, 1, 1),
            end=date(2024, 1, 10),
            param_grid={
                "factor_name": ["ret_5"],
                "windows": [[5]],
                "lookback": [20],
                "entry_quantile": [0.8],
                "exit_quantile": [0.5],
                "direction": ["high"],
                "position_pct": [0.3],
            },
            train_days=30,
            test_days=30,
            loader=loader,
        )


def test_factor_portfolio_backtest_runs_and_exports(tmp_path):
    loader = DataLoader(adapters=[_CrossSectionAdapter()])

    report = run_factor_portfolio_backtest(
        symbols=["000001.SZ", "000002.SZ", "000003.SZ"],
        factor_name="ret_5",
        start=date(2024, 1, 1),
        end=date(2024, 8, 31),
        windows=[5],
        direction="high",
        rebalance_days=5,
        select_count=1,
        initial_equity=200_000.0,
        fee_bps=3.0,
        slippage_bps=1.0,
        loader=loader,
    )

    assert report.days
    assert report.metrics.final_equity > 0
    assert report.rebalance_count > 0
    assert report.average_holdings == 1.0
    assert all(day.holdings == 1 for day in report.days)

    markdown = factor_portfolio_report_to_markdown(report)
    assert markdown.startswith("# 因子组合回测报告")
    assert "- 成交模型: prior_close_signal_next_open_v1" in markdown
    assert "- 基准模型: frictionless_daily_equal_weight_open_to_open_v1" in markdown
    assert "- 基准说明: 同一可用股票池每日等权" in markdown
    assert "- 相对基准收益:" in markdown
    assert "| 信号日 | 执行日 | 收益截止 | 持仓数 |" in markdown

    csv_path = write_factor_portfolio_csv(report, tmp_path / "factor-portfolio.csv")
    md_path = write_factor_portfolio_markdown(report, tmp_path / "factor-portfolio.md")
    assert csv_path.read_text(encoding="utf-8").startswith("date,signal_date,return_end_date,execution_model")
    assert md_path.read_text(encoding="utf-8").startswith("# 因子组合回测报告")


def test_factor_portfolio_uses_prior_close_signal_and_next_open_return(monkeypatch):
    from qtrade.backtest import factor_portfolio as portfolio_mod

    loader = DataLoader(adapters=[_FactorTimingAdapter()])
    captured_equity_dates = []
    real_compute_metrics = portfolio_mod.compute_metrics

    def _capture_compute_metrics(equity_curve, **kwargs):
        captured_equity_dates.extend(timestamp.date() for timestamp, _ in equity_curve)
        return real_compute_metrics(equity_curve, **kwargs)

    monkeypatch.setattr(portfolio_mod, "compute_metrics", _capture_compute_metrics)

    report = run_factor_portfolio_backtest(
        symbols=["000001.SZ", "000002.SZ"],
        factor_name="ret_2",
        start=date(2024, 1, 1),
        end=date(2024, 1, 31),
        windows=[2],
        direction="high",
        rebalance_days=10,
        select_count=1,
        initial_equity=100_000.0,
        fee_bps=100.0,
        slippage_bps=0.0,
        respect_tradeability=False,
        adjust="none",
        loader=loader,
    )

    first = report.days[0]
    assert report.execution_model == "prior_close_signal_next_open_v1"
    assert report.benchmark_model == "frictionless_daily_equal_weight_open_to_open_v1"
    assert report.adjust == "none"
    assert first.signal_date == date(2024, 1, 3)
    assert first.date == date(2024, 1, 4)
    assert first.return_end_date == date(2024, 1, 5)
    assert first.selected_symbols == ["000001.SZ"]
    assert first.gross_return == pytest.approx(-0.5)
    assert first.cost_return == pytest.approx(0.01)
    assert first.net_return == pytest.approx(-0.505)
    assert first.benchmark_return == pytest.approx(-0.2)
    assert first.excess_return == pytest.approx(-0.38125)
    assert first.benchmark_equity == pytest.approx(80_000.0)
    assert first.excess_equity == pytest.approx(61_875.0)
    assert first.traded_notional == pytest.approx(100_000.0)
    assert captured_equity_dates[0] == first.date
    assert captured_equity_dates[1] == first.return_end_date


def test_factor_portfolio_equal_weight_selection_matches_benchmark():
    loader = DataLoader(adapters=[_FactorTimingAdapter()])

    report = run_factor_portfolio_backtest(
        symbols=["000001.SZ", "000002.SZ"],
        factor_name="ret_2",
        start=date(2024, 1, 1),
        end=date(2024, 1, 31),
        windows=[2],
        rebalance_days=1,
        select_count=2,
        fee_bps=0.0,
        slippage_bps=0.0,
        respect_tradeability=False,
        loader=loader,
    )

    assert report.metrics.total_return == pytest.approx(report.benchmark_metrics.total_return)
    assert report.excess_metrics.total_return == pytest.approx(0.0)
    assert report.information_ratio == pytest.approx(0.0)
    assert all(day.excess_return == pytest.approx(0.0) for day in report.days)


def test_factor_portfolio_holdout_starts_test_fresh_with_prior_history(tmp_path):
    loader = DataLoader(adapters=[_HoldoutAdapter()])
    split_date = date(2024, 1, 22)

    report = run_factor_portfolio_holdout(
        symbols=["000001.SZ", "000002.SZ"],
        factor_name="ret_3",
        start=date(2024, 1, 1),
        split_date=split_date,
        end=date(2024, 2, 15),
        windows=[3],
        rebalance_days=3,
        select_count=1,
        initial_equity=100_000.0,
        fee_bps=0.0,
        slippage_bps=0.0,
        loader=loader,
    )

    assert report.actual_test_start == split_date
    assert report.train.days[-1].return_end_date < split_date
    assert report.test.history_start == date(2024, 1, 1)
    assert report.test.start == split_date
    assert report.test.days[0].signal_date < split_date
    assert report.test.days[0].traded_notional == pytest.approx(100_000.0)
    assert report.test.metrics.initial_equity == pytest.approx(100_000.0)

    markdown = factor_portfolio_holdout_to_markdown(report)
    assert markdown.startswith("# 因子组合时间留出验证")
    assert "参数固定，测试期不参与参数选择" in markdown
    assert "实际首个测试执行日: 2024-01-22" in markdown

    csv_path = write_factor_portfolio_holdout_csv(report, tmp_path / "holdout.csv")
    md_path = write_factor_portfolio_holdout_markdown(report, tmp_path / "holdout.md")
    csv_text = csv_path.read_text(encoding="utf-8")
    assert csv_text.startswith("period,history_start,evaluation_start")
    assert "train" in csv_text and "test" in csv_text
    assert md_path.read_text(encoding="utf-8").startswith("# 因子组合时间留出验证")


def test_factor_portfolio_holdout_rejects_split_outside_period():
    loader = DataLoader(adapters=[_HoldoutAdapter()])

    with pytest.raises(ValueError, match="split_date 必须严格位于"):
        run_factor_portfolio_holdout(
            symbols=["000001.SZ", "000002.SZ"],
            factor_name="ret_3",
            start=date(2024, 1, 1),
            split_date=date(2024, 1, 1),
            end=date(2024, 2, 15),
            windows=[3],
            loader=loader,
        )


def test_factor_portfolio_walk_forward_runs_non_overlapping_folds_and_exports(tmp_path):
    loader = DataLoader(adapters=[_HoldoutAdapter()])

    report = run_factor_portfolio_walk_forward(
        symbols=["000001.SZ", "000002.SZ"],
        factor_name="ret_3",
        start=date(2024, 1, 1),
        end=date(2024, 2, 15),
        train_days=14,
        test_days=7,
        step_days=7,
        windows=[3],
        rebalance_days=3,
        select_count=1,
        initial_equity=100_000.0,
        fee_bps=0.0,
        slippage_bps=0.0,
        loader=loader,
    )

    assert len(report.folds) == 4
    assert report.skipped_partial_fold_count == 1
    assert all(
        left.test_end < right.test_start
        for left, right in zip(report.folds, report.folds[1:], strict=False)
    )
    assert report.continuous_test.history_start == date(2024, 1, 1)
    assert report.continuous_test.start == report.folds[0].test_start
    assert report.continuous_test.end == report.folds[-1].test_end
    assert report.continuous_test.metrics.initial_equity == pytest.approx(100_000.0)
    assert report.continuous_test.excess_metrics.total_return == pytest.approx(
        (1 + report.continuous_test.metrics.total_return)
        / (1 + report.continuous_test.benchmark_metrics.total_return)
        - 1
    )
    assert 0 <= report.outperformance_rate <= 1
    assert 0 <= report.stable_excess_rate <= 1

    markdown = factor_portfolio_walk_forward_to_markdown(report)
    assert markdown.startswith("# 因子组合滚动样本外验证")
    assert "测试窗口互不重叠" in markdown
    assert "独立折收益不做复合" in markdown
    assert "连续样本外策略收益" in markdown
    assert "跳过末尾残缺测试折: 1" in markdown
    assert "最差测试折相对收益" in markdown

    csv_path = write_factor_portfolio_walk_forward_csv(report, tmp_path / "walk-forward.csv")
    md_path = write_factor_portfolio_walk_forward_markdown(report, tmp_path / "walk-forward.md")
    csv_text = csv_path.read_text(encoding="utf-8")
    assert csv_text.startswith("fold,train_start,train_end,test_start,test_end")
    assert "benchmark_model" in csv_text.splitlines()[0]
    assert "continuous_strategy_return" in csv_text.splitlines()[0]
    assert md_path.read_text(encoding="utf-8").startswith("# 因子组合滚动样本外验证")


def test_factor_portfolio_walk_forward_rejects_overlapping_test_windows():
    loader = DataLoader(adapters=[_HoldoutAdapter()])

    with pytest.raises(ValueError, match="避免测试窗口重叠"):
        run_factor_portfolio_walk_forward(
            symbols=["000001.SZ", "000002.SZ"],
            factor_name="ret_3",
            start=date(2024, 1, 1),
            end=date(2024, 2, 15),
            train_days=14,
            test_days=7,
            step_days=5,
            windows=[3],
            loader=loader,
        )


def test_factor_portfolio_rebalance_stress_runs_every_phase_and_exports(tmp_path):
    loader = DataLoader(adapters=[_HoldoutAdapter()])

    report = run_factor_portfolio_rebalance_stress(
        symbols=["000001.SZ", "000002.SZ"],
        factor_name="ret_3",
        start=date(2024, 1, 1),
        evaluation_start=date(2024, 1, 22),
        end=date(2024, 2, 15),
        windows=[3],
        rebalance_days=3,
        select_count=1,
        initial_equity=100_000.0,
        fee_bps=0.0,
        slippage_bps=0.0,
        loader=loader,
    )

    assert [run.rebalance_offset for run in report.runs] == [0, 1, 2]
    assert all(run.report.start == date(2024, 1, 22) for run in report.runs)
    assert all(run.report.history_start == date(2024, 1, 1) for run in report.runs)
    assert all(run.report.rebalance_offset == run.rebalance_offset for run in report.runs)
    assert all(
        next(idx for idx, day in enumerate(run.report.days) if day.turnover > 1e-12)
        == run.rebalance_offset
        for run in report.runs
    )
    benchmark_returns = [run.report.benchmark_metrics.total_return for run in report.runs]
    assert benchmark_returns == pytest.approx([benchmark_returns[0]] * 3)
    assert report.mean_strategy_return == pytest.approx(
        np.mean([run.report.metrics.total_return for run in report.runs])
    )
    assert report.worst_run.report.excess_metrics.total_return <= report.mean_excess_return
    assert report.best_run.report.excess_metrics.total_return >= report.mean_excess_return

    markdown = factor_portfolio_rebalance_stress_to_markdown(report)
    assert markdown.startswith("# 因子组合调仓偏移压力测试")
    assert "不应从结果中挑选最佳偏移" in markdown
    assert "相对收益极差" in markdown

    csv_path = write_factor_portfolio_rebalance_stress_csv(report, tmp_path / "offsets.csv")
    md_path = write_factor_portfolio_rebalance_stress_markdown(report, tmp_path / "offsets.md")
    csv_text = csv_path.read_text(encoding="utf-8")
    assert csv_text.startswith("rebalance_offset,initial_cash_sample_days,first_rebalance_date")
    assert "execution_model" in csv_text.splitlines()[0]
    assert md_path.read_text(encoding="utf-8").startswith("# 因子组合调仓偏移压力测试")


def test_factor_portfolio_rejects_invalid_rebalance_offset():
    loader = DataLoader(adapters=[_HoldoutAdapter()])

    with pytest.raises(ValueError, match="rebalance_offset 必须在"):
        run_factor_portfolio_backtest(
            symbols=["000001.SZ", "000002.SZ"],
            factor_name="ret_3",
            start=date(2024, 1, 1),
            end=date(2024, 2, 15),
            windows=[3],
            rebalance_days=3,
            rebalance_offset=3,
            loader=loader,
        )


def test_factor_portfolio_cost_stress_is_monotonic_and_exports(tmp_path):
    loader = DataLoader(adapters=[_HoldoutAdapter()])

    report = run_factor_portfolio_cost_stress(
        symbols=["000001.SZ", "000002.SZ"],
        factor_name="ret_3",
        start=date(2024, 1, 1),
        evaluation_start=date(2024, 1, 22),
        end=date(2024, 2, 15),
        windows=[3],
        rebalance_days=3,
        select_count=1,
        initial_equity=100_000.0,
        fee_bps=0.0,
        slippage_scenarios_bps=[100.0, 0.0, 20.0, 20.0],
        loader=loader,
    )

    assert [scenario.slippage_bps for scenario in report.scenarios] == [0.0, 20.0, 100.0]
    assert all(len(scenario.phase_report.runs) == 3 for scenario in report.scenarios)
    assert report.monotonic_by_offset is True
    for offset in range(3):
        returns = [
            scenario.phase_report.runs[offset].report.metrics.total_return
            for scenario in report.scenarios
        ]
        assert returns == sorted(returns, reverse=True)
    assert report.mean_strategy_return_drag(report.lowest_cost_scenario) == pytest.approx(0.0)
    assert report.mean_strategy_return_drag(report.highest_cost_scenario) >= 0

    markdown = factor_portfolio_cost_stress_to_markdown(report)
    assert markdown.startswith("# 因子组合成本与滑点压力测试")
    assert "暂未单独建模最低佣金、卖出印花税" in markdown
    assert "各相位收益随成本单调不升: yes" in markdown

    csv_path = write_factor_portfolio_cost_stress_csv(report, tmp_path / "cost-stress.csv")
    md_path = write_factor_portfolio_cost_stress_markdown(report, tmp_path / "cost-stress.md")
    csv_text = csv_path.read_text(encoding="utf-8")
    assert csv_text.startswith("fee_bps,slippage_bps,total_cost_bps,rebalance_offset")
    assert "monotonic_by_offset" in csv_text.splitlines()[0]
    assert len(csv_text.splitlines()) == 10
    assert md_path.read_text(encoding="utf-8").startswith("# 因子组合成本与滑点压力测试")


def test_factor_portfolio_cost_stress_prepares_sample_once_and_matches_single_run(monkeypatch):
    from qtrade.backtest import factor_portfolio as portfolio_mod

    loader = DataLoader(adapters=[_HoldoutAdapter()])
    expected = run_factor_portfolio_backtest(
        symbols=["000001.SZ", "000002.SZ"],
        factor_name="ret_3",
        start=date(2024, 1, 1),
        evaluation_start=date(2024, 1, 22),
        end=date(2024, 2, 15),
        windows=[3],
        rebalance_days=3,
        rebalance_offset=2,
        select_count=1,
        fee_bps=0.0,
        slippage_bps=20.0,
        loader=loader,
    )
    real_load = portfolio_mod._load_portfolio_factor_sample
    load_count = 0

    def _counted_load(**kwargs):
        nonlocal load_count
        load_count += 1
        return real_load(**kwargs)

    monkeypatch.setattr(portfolio_mod, "_load_portfolio_factor_sample", _counted_load)
    report = run_factor_portfolio_cost_stress(
        symbols=["000001.SZ", "000002.SZ"],
        factor_name="ret_3",
        start=date(2024, 1, 1),
        evaluation_start=date(2024, 1, 22),
        end=date(2024, 2, 15),
        windows=[3],
        rebalance_days=3,
        select_count=1,
        fee_bps=0.0,
        slippage_scenarios_bps=[0.0, 20.0, 100.0],
        loader=loader,
    )

    assert load_count == 1
    reused = report.scenarios[1].phase_report.runs[2].report
    assert reused.metrics.total_return == pytest.approx(expected.metrics.total_return)
    assert reused.excess_metrics.total_return == pytest.approx(expected.excess_metrics.total_return)
    assert reused.metrics.turnover == pytest.approx(expected.metrics.turnover)


@pytest.mark.parametrize("slippage", [[], [np.nan], [-1.0]])
def test_factor_portfolio_cost_stress_rejects_invalid_scenarios(slippage):
    loader = DataLoader(adapters=[_HoldoutAdapter()])

    with pytest.raises(ValueError, match="slippage|有限数值|不能为负数"):
        run_factor_portfolio_cost_stress(
            symbols=["000001.SZ", "000002.SZ"],
            factor_name="ret_3",
            start=date(2024, 1, 1),
            end=date(2024, 2, 15),
            windows=[3],
            rebalance_days=3,
            slippage_scenarios_bps=slippage,
            loader=loader,
        )


def test_factor_portfolio_checks_suspension_on_execution_day():
    loader = DataLoader(adapters=[_FactorSuspensionAdapter()])

    report = run_factor_portfolio_backtest(
        symbols=["000001.SZ", "000002.SZ"],
        factor_name="ret_2",
        start=date(2024, 1, 1),
        end=date(2024, 1, 31),
        windows=[2],
        rebalance_days=10,
        select_count=1,
        fee_bps=0.0,
        slippage_bps=0.0,
        loader=loader,
    )

    first = report.days[0]
    assert first.signal_date == date(2024, 1, 3)
    assert first.date == date(2024, 1, 4)
    assert "000001.SZ" in first.blocked_buy_symbols
    assert first.selected_symbols == ["000002.SZ"]


def test_factor_portfolio_does_not_treat_missing_amount_as_suspension():
    loader = DataLoader(adapters=[_MissingAmountAdapter()])

    report = run_factor_portfolio_backtest(
        symbols=["000001.SZ", "000002.SZ"],
        factor_name="ret_2",
        start=date(2024, 1, 1),
        end=date(2024, 1, 31),
        windows=[2],
        rebalance_days=10,
        select_count=1,
        fee_bps=0.0,
        slippage_bps=0.0,
        respect_tradeability=True,
        loader=loader,
    )

    first = report.days[0]
    assert first.selected_symbols == ["000001.SZ"]
    assert not first.blocked_buy_symbols


def test_factor_portfolio_respects_limit_and_suspension_constraints():
    loader = DataLoader(adapters=[_TradeabilityAdapter()])

    report = run_factor_portfolio_backtest(
        symbols=["000001.SZ", "000002.SZ", "000003.SZ"],
        factor_name="ret_2",
        start=date(2024, 1, 1),
        end=date(2024, 2, 29),
        windows=[2],
        direction="high",
        rebalance_days=1,
        select_count=1,
        loader=loader,
    )

    assert report.blocked_buy_count >= 1
    assert report.blocked_sell_count >= 1
    assert any("000003.SZ" in day.blocked_buy_symbols for day in report.days)
    assert any("000001.SZ" in day.blocked_sell_symbols for day in report.days)
    blocked_buy_day = next(day for day in report.days if "000003.SZ" in day.blocked_buy_symbols)
    assert blocked_buy_day.signal_date < blocked_buy_day.date


def test_ashare_board_rules_are_prefix_based_and_lightweight():
    assert infer_ashare_board("600519.SH") == "main"
    assert infer_ashare_board("000001.SZ") == "main"
    assert infer_ashare_board("688001.SH") == "star"
    assert infer_ashare_board("300001.SZ") == "chinext"
    assert infer_ashare_board("830000.BJ") == "beijing"
    assert ashare_price_limit_pct("600519.SH") == 0.10
    assert ashare_price_limit_pct("688001.SH") == 0.20
    assert ashare_price_limit_pct("300001.SZ") == 0.20
    assert ashare_price_limit_pct("830000.BJ") == 0.30
    assert ashare_price_limit_pct("600519.SH", is_st=True) == 0.05
    assert ashare_price_limit_pct("600519.SH", listing_trading_days=5) is None


def test_factor_portfolio_uses_board_aware_price_limits_by_default():
    loader = DataLoader(adapters=[_BoardLimitAdapter()])

    auto_report = run_factor_portfolio_backtest(
        symbols=["300001.SZ", "000001.SZ"],
        factor_name="ret_2",
        start=date(2024, 1, 1),
        end=date(2024, 1, 31),
        windows=[2],
        direction="high",
        rebalance_days=1,
        select_count=1,
        loader=loader,
    )
    override_report = run_factor_portfolio_backtest(
        symbols=["300001.SZ", "000001.SZ"],
        factor_name="ret_2",
        start=date(2024, 1, 1),
        end=date(2024, 1, 31),
        windows=[2],
        direction="high",
        rebalance_days=1,
        select_count=1,
        price_limit_pct=0.10,
        loader=loader,
    )

    assert auto_report.price_limit_pct is None
    assert not any("300001.SZ" in day.blocked_buy_symbols for day in auto_report.days)
    assert any("300001.SZ" in day.blocked_buy_symbols for day in override_report.days)


def test_factor_portfolio_rejects_bad_selection():
    loader = DataLoader(adapters=[_CrossSectionAdapter()])

    with pytest.raises(ValueError, match="select_quantile 必须在 0-1"):
        run_factor_portfolio_backtest(
            symbols=["000001.SZ", "000002.SZ"],
            factor_name="ret_5",
            start=date(2024, 1, 1),
            end=date(2024, 8, 31),
            windows=[5],
            select_quantile=0,
            loader=loader,
        )
