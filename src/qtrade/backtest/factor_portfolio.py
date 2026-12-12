"""Cross-sectional factor portfolio backtests.

This module is research-only. It ranks a universe by one factor on each
rebalance date, holds the selected names for the next return period, and
applies simple turnover-based costs. It does not submit orders or touch runtime
state.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from qtrade.backtest.data_cache import ensure_in_memory_bar_loader
from qtrade.backtest.factors import compute_factor_series
from qtrade.backtest.metrics import ANNUAL_DAYS, BACKTEST_METRICS_MODEL, Metrics, compute_metrics
from qtrade.core.time import utcnow
from qtrade.data.schema import AdjustMode
from qtrade.risk.ashare_rules import ashare_price_limit_pct

if TYPE_CHECKING:
    from qtrade.data.loader import DataLoader


def get_loader() -> DataLoader:
    """Initialize IO/logging only when callers request the default loader."""
    from qtrade.data.loader import get_loader as default_loader

    return default_loader()


FACTOR_PORTFOLIO_EXECUTION_MODEL = "prior_close_signal_next_open_v1"
FACTOR_PORTFOLIO_TRADEABILITY_MODEL = "execution_open_vs_previous_close_v1"
FACTOR_PORTFOLIO_BENCHMARK_MODEL = "frictionless_daily_equal_weight_open_to_open_v1"
FACTOR_PORTFOLIO_HOLDING_MODEL = "weights_drift_between_rebalances_v2"


@dataclass(frozen=True)
class FactorPortfolioDay:
    """One open-to-next-open holding period; ``date`` is the execution date."""

    date: date
    signal_date: date | None
    return_end_date: date | None
    selected_symbols: list[str]
    blocked_buy_symbols: list[str]
    blocked_sell_symbols: list[str]
    gross_return: float
    cost_return: float
    net_return: float
    benchmark_return: float
    excess_return: float
    turnover: float
    holdings: int
    eligible_count: int
    gross_exposure: float
    traded_notional: float
    equity: float
    benchmark_equity: float
    excess_equity: float

    def to_row(self) -> dict[str, Any]:
        return {
            "date": self.date.isoformat(),
            "signal_date": self.signal_date.isoformat() if self.signal_date else "",
            "return_end_date": self.return_end_date.isoformat() if self.return_end_date else "",
            "execution_model": FACTOR_PORTFOLIO_EXECUTION_MODEL,
            "tradeability_model": FACTOR_PORTFOLIO_TRADEABILITY_MODEL,
            "benchmark_model": FACTOR_PORTFOLIO_BENCHMARK_MODEL,
            "holding_model": FACTOR_PORTFOLIO_HOLDING_MODEL,
            "selected_symbols": ",".join(self.selected_symbols),
            "blocked_buy_symbols": ",".join(self.blocked_buy_symbols),
            "blocked_sell_symbols": ",".join(self.blocked_sell_symbols),
            "gross_return": self.gross_return,
            "cost_return": self.cost_return,
            "net_return": self.net_return,
            "benchmark_return": self.benchmark_return,
            "excess_return": self.excess_return,
            "turnover": self.turnover,
            "holdings": self.holdings,
            "eligible_count": self.eligible_count,
            "gross_exposure": self.gross_exposure,
            "traded_notional": self.traded_notional,
            "equity": self.equity,
            "benchmark_equity": self.benchmark_equity,
            "excess_equity": self.excess_equity,
        }


@dataclass(frozen=True)
class FactorPortfolioReport:
    symbols: list[str]
    factor: str
    start: date
    end: date
    windows: list[int]
    direction: str
    rebalance_days: int
    select_count: int | None
    select_quantile: float
    fee_bps: float
    slippage_bps: float
    respect_tradeability: bool
    min_volume: float
    price_limit_pct: float | None
    limit_buffer_bps: float
    initial_equity: float
    metrics: Metrics
    benchmark_metrics: Metrics
    excess_metrics: Metrics
    tracking_error: float
    information_ratio: float
    days: list[FactorPortfolioDay]
    rebalance_offset: int = 0
    history_start: date | None = None
    adjust: AdjustMode = "qfq"
    execution_model: str = FACTOR_PORTFOLIO_EXECUTION_MODEL
    tradeability_model: str = FACTOR_PORTFOLIO_TRADEABILITY_MODEL
    benchmark_model: str = FACTOR_PORTFOLIO_BENCHMARK_MODEL
    holding_model: str = FACTOR_PORTFOLIO_HOLDING_MODEL
    metrics_model: str = BACKTEST_METRICS_MODEL
    generated_at: datetime = field(default_factory=utcnow)

    @property
    def rebalance_count(self) -> int:
        return sum(1 for day in self.days if day.turnover > 1e-12)

    @property
    def average_turnover(self) -> float:
        rows = [day.turnover for day in self.days if day.turnover > 1e-12]
        return float(np.mean(rows)) if rows else 0.0

    @property
    def average_holdings(self) -> float:
        rows = [day.holdings for day in self.days]
        return float(np.mean(rows)) if rows else 0.0

    @property
    def total_cost_return(self) -> float:
        return sum(day.cost_return for day in self.days)

    @property
    def blocked_buy_count(self) -> int:
        return sum(len(day.blocked_buy_symbols) for day in self.days)

    @property
    def blocked_sell_count(self) -> int:
        return sum(len(day.blocked_sell_symbols) for day in self.days)


@dataclass(frozen=True)
class FactorPortfolioHoldoutReport:
    history_start: date
    split_date: date
    end: date
    train: FactorPortfolioReport
    test: FactorPortfolioReport
    generated_at: datetime = field(default_factory=utcnow)

    @property
    def stable_excess_sign(self) -> bool:
        train_excess = self.train.excess_metrics.total_return
        test_excess = self.test.excess_metrics.total_return
        return abs(train_excess) > 1e-12 and train_excess * test_excess > 0

    @property
    def test_outperformed(self) -> bool:
        return self.test.excess_metrics.total_return > 0

    @property
    def actual_test_start(self) -> date:
        return self.test.days[0].date


@dataclass(frozen=True)
class FactorPortfolioWalkForwardFold:
    fold: int
    train_start: date
    train_end: date
    test_start: date
    test_end: date
    train: FactorPortfolioReport
    test: FactorPortfolioReport

    @property
    def stable_excess_sign(self) -> bool:
        train_excess = self.train.excess_metrics.total_return
        test_excess = self.test.excess_metrics.total_return
        return abs(train_excess) > 1e-12 and train_excess * test_excess > 0

    @property
    def test_outperformed(self) -> bool:
        return self.test.excess_metrics.total_return > 0

    def to_row(self) -> dict[str, Any]:
        return {
            "fold": self.fold,
            "train_start": self.train_start.isoformat(),
            "train_end": self.train_end.isoformat(),
            "test_start": self.test_start.isoformat(),
            "test_end": self.test_end.isoformat(),
            "actual_test_execution_start": self.test.days[0].date.isoformat(),
            "train_strategy_return": self.train.metrics.total_return,
            "train_benchmark_return": self.train.benchmark_metrics.total_return,
            "train_excess_return": self.train.excess_metrics.total_return,
            "train_information_ratio": self.train.information_ratio,
            "test_strategy_return": self.test.metrics.total_return,
            "test_benchmark_return": self.test.benchmark_metrics.total_return,
            "test_excess_return": self.test.excess_metrics.total_return,
            "test_annual_excess_return": self.test.excess_metrics.annual_return,
            "test_information_ratio": self.test.information_ratio,
            "test_tracking_error": self.test.tracking_error,
            "test_max_drawdown": self.test.metrics.max_drawdown,
            "test_turnover": self.test.metrics.turnover,
            "test_rebalance_count": self.test.rebalance_count,
            "stable_excess_sign": self.stable_excess_sign,
            "test_outperformed": self.test_outperformed,
        }


@dataclass(frozen=True)
class FactorPortfolioWalkForwardReport:
    symbols: list[str]
    factor: str
    start: date
    end: date
    train_days: int
    test_days: int
    step_days: int
    skipped_partial_fold_count: int
    continuous_test: FactorPortfolioReport
    folds: list[FactorPortfolioWalkForwardFold]
    generated_at: datetime = field(default_factory=utcnow)

    @property
    def outperformed_fold_count(self) -> int:
        return sum(fold.test_outperformed for fold in self.folds)

    @property
    def outperformance_rate(self) -> float:
        return self.outperformed_fold_count / len(self.folds) if self.folds else 0.0

    @property
    def stable_excess_fold_count(self) -> int:
        return sum(fold.stable_excess_sign for fold in self.folds)

    @property
    def stable_excess_rate(self) -> float:
        return self.stable_excess_fold_count / len(self.folds) if self.folds else 0.0

    @property
    def average_test_information_ratio(self) -> float:
        if not self.folds:
            return 0.0
        return float(np.mean([fold.test.information_ratio for fold in self.folds]))

    @property
    def median_test_excess_return(self) -> float:
        if not self.folds:
            return 0.0
        return float(np.median([fold.test.excess_metrics.total_return for fold in self.folds]))

    @property
    def worst_test_excess_return(self) -> float:
        if not self.folds:
            return 0.0
        return min(fold.test.excess_metrics.total_return for fold in self.folds)

    @property
    def average_test_turnover(self) -> float:
        if not self.folds:
            return 0.0
        return float(np.mean([fold.test.metrics.turnover for fold in self.folds]))


@dataclass(frozen=True)
class FactorPortfolioRebalanceStressRun:
    rebalance_offset: int
    report: FactorPortfolioReport

    @property
    def first_rebalance_date(self) -> date | None:
        row = next((day for day in self.report.days if day.turnover > 1e-12), None)
        return row.date if row else None

    @property
    def outperformed(self) -> bool:
        return self.report.excess_metrics.total_return > 0

    def to_row(self) -> dict[str, Any]:
        report = self.report
        return {
            "rebalance_offset": self.rebalance_offset,
            "initial_cash_sample_days": self.rebalance_offset,
            "first_rebalance_date": (
                self.first_rebalance_date.isoformat() if self.first_rebalance_date else ""
            ),
            "strategy_return": report.metrics.total_return,
            "benchmark_return": report.benchmark_metrics.total_return,
            "excess_return": report.excess_metrics.total_return,
            "annual_excess_return": report.excess_metrics.annual_return,
            "information_ratio": report.information_ratio,
            "tracking_error": report.tracking_error,
            "max_drawdown": report.metrics.max_drawdown,
            "turnover": report.metrics.turnover,
            "rebalance_count": report.rebalance_count,
            "total_cost_return": report.total_cost_return,
            "outperformed": self.outperformed,
        }


@dataclass(frozen=True)
class FactorPortfolioRebalanceStressReport:
    symbols: list[str]
    factor: str
    history_start: date
    evaluation_start: date
    end: date
    rebalance_days: int
    runs: list[FactorPortfolioRebalanceStressRun]
    generated_at: datetime = field(default_factory=utcnow)

    @property
    def best_run(self) -> FactorPortfolioRebalanceStressRun:
        return max(self.runs, key=lambda run: run.report.excess_metrics.total_return)

    @property
    def worst_run(self) -> FactorPortfolioRebalanceStressRun:
        return min(self.runs, key=lambda run: run.report.excess_metrics.total_return)

    @property
    def mean_strategy_return(self) -> float:
        return float(np.mean([run.report.metrics.total_return for run in self.runs]))

    @property
    def strategy_return_std(self) -> float:
        return float(np.std([run.report.metrics.total_return for run in self.runs]))

    @property
    def strategy_return_range(self) -> float:
        values = [run.report.metrics.total_return for run in self.runs]
        return max(values) - min(values)

    @property
    def mean_excess_return(self) -> float:
        return float(np.mean([run.report.excess_metrics.total_return for run in self.runs]))

    @property
    def excess_return_std(self) -> float:
        return float(np.std([run.report.excess_metrics.total_return for run in self.runs]))

    @property
    def excess_return_range(self) -> float:
        values = [run.report.excess_metrics.total_return for run in self.runs]
        return max(values) - min(values)

    @property
    def outperformed_count(self) -> int:
        return sum(run.outperformed for run in self.runs)

    @property
    def outperformance_rate(self) -> float:
        return self.outperformed_count / len(self.runs)

    @property
    def mean_information_ratio(self) -> float:
        return float(np.mean([run.report.information_ratio for run in self.runs]))

    @property
    def worst_information_ratio(self) -> float:
        return min(run.report.information_ratio for run in self.runs)

    @property
    def mean_turnover(self) -> float:
        return float(np.mean([run.report.metrics.turnover for run in self.runs]))

    @property
    def worst_max_drawdown(self) -> float:
        return min(run.report.metrics.max_drawdown for run in self.runs)


@dataclass(frozen=True)
class FactorPortfolioCostStressScenario:
    fee_bps: float
    slippage_bps: float
    phase_report: FactorPortfolioRebalanceStressReport

    @property
    def total_cost_bps(self) -> float:
        return self.fee_bps + self.slippage_bps

    def to_row(self) -> dict[str, Any]:
        report = self.phase_report
        return {
            "fee_bps": self.fee_bps,
            "slippage_bps": self.slippage_bps,
            "total_cost_bps": self.total_cost_bps,
            "mean_strategy_return": report.mean_strategy_return,
            "worst_strategy_return": report.worst_run.report.metrics.total_return,
            "mean_excess_return": report.mean_excess_return,
            "worst_excess_return": report.worst_run.report.excess_metrics.total_return,
            "excess_return_std": report.excess_return_std,
            "outperformed_count": report.outperformed_count,
            "outperformance_rate": report.outperformance_rate,
            "mean_information_ratio": report.mean_information_ratio,
            "worst_information_ratio": report.worst_information_ratio,
            "mean_turnover": report.mean_turnover,
            "worst_max_drawdown": report.worst_max_drawdown,
        }


@dataclass(frozen=True)
class FactorPortfolioCostStressReport:
    symbols: list[str]
    factor: str
    history_start: date
    evaluation_start: date
    end: date
    rebalance_days: int
    scenarios: list[FactorPortfolioCostStressScenario]
    generated_at: datetime = field(default_factory=utcnow)

    @property
    def lowest_cost_scenario(self) -> FactorPortfolioCostStressScenario:
        return self.scenarios[0]

    @property
    def highest_cost_scenario(self) -> FactorPortfolioCostStressScenario:
        return self.scenarios[-1]

    @property
    def first_nonpositive_worst_scenario(self) -> FactorPortfolioCostStressScenario | None:
        return next(
            (
                scenario
                for scenario in self.scenarios
                if scenario.phase_report.worst_run.report.excess_metrics.total_return <= 0
            ),
            None,
        )

    @property
    def monotonic_by_offset(self) -> bool:
        for offset in range(self.rebalance_days):
            values = [
                scenario.phase_report.runs[offset].report.metrics.total_return
                for scenario in self.scenarios
            ]
            if any(
                current > previous + 1e-12
                for previous, current in zip(values, values[1:], strict=False)
            ):
                return False
        return True

    def mean_strategy_return_drag(self, scenario: FactorPortfolioCostStressScenario) -> float:
        return (
            self.lowest_cost_scenario.phase_report.mean_strategy_return
            - scenario.phase_report.mean_strategy_return
        )


def run_factor_portfolio_backtest(
    *,
    symbols: list[str],
    factor_name: str,
    start: date,
    end: date,
    windows: list[int] | None = None,
    direction: str = "high",
    rebalance_days: int = 5,
    rebalance_offset: int = 0,
    select_count: int | None = None,
    select_quantile: float = 0.2,
    initial_equity: float = 100_000.0,
    fee_bps: float = 3.0,
    slippage_bps: float = 1.0,
    respect_tradeability: bool = True,
    min_volume: float = 1.0,
    price_limit_pct: float | None = None,
    limit_buffer_bps: float = 5.0,
    include_interactions: bool = False,
    max_interactions: int = 50,
    adjust: AdjustMode = "qfq",
    evaluation_start: date | None = None,
    loader: DataLoader | None = None,
) -> FactorPortfolioReport:
    evaluation_start, windows, sample_by_day = _prepare_factor_portfolio_sample(
        symbols=symbols,
        factor_name=factor_name,
        start=start,
        end=end,
        evaluation_start=evaluation_start,
        windows=windows,
        direction=direction,
        rebalance_days=rebalance_days,
        rebalance_offset=rebalance_offset,
        select_count=select_count,
        select_quantile=select_quantile,
        initial_equity=initial_equity,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        min_volume=min_volume,
        price_limit_pct=price_limit_pct,
        limit_buffer_bps=limit_buffer_bps,
        include_interactions=include_interactions,
        max_interactions=max_interactions,
        adjust=adjust,
        respect_tradeability=respect_tradeability,
        loader=loader,
    )
    return _build_factor_portfolio_report_from_sample(
        sample_by_day=sample_by_day,
        symbols=symbols,
        factor_name=factor_name,
        start=start,
        end=end,
        evaluation_start=evaluation_start,
        windows=windows,
        direction=direction,
        rebalance_days=rebalance_days,
        rebalance_offset=rebalance_offset,
        select_count=select_count,
        select_quantile=select_quantile,
        initial_equity=initial_equity,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        respect_tradeability=respect_tradeability,
        min_volume=min_volume,
        price_limit_pct=price_limit_pct,
        limit_buffer_bps=limit_buffer_bps,
        adjust=adjust,
    )


def run_factor_portfolio_holdout(
    *,
    symbols: list[str],
    factor_name: str,
    start: date,
    split_date: date,
    end: date,
    windows: list[int] | None = None,
    direction: str = "high",
    rebalance_days: int = 5,
    select_count: int | None = None,
    select_quantile: float = 0.2,
    initial_equity: float = 100_000.0,
    fee_bps: float = 3.0,
    slippage_bps: float = 1.0,
    respect_tradeability: bool = True,
    min_volume: float = 1.0,
    price_limit_pct: float | None = None,
    limit_buffer_bps: float = 5.0,
    include_interactions: bool = False,
    max_interactions: int = 50,
    adjust: AdjustMode = "qfq",
    loader: DataLoader | None = None,
) -> FactorPortfolioHoldoutReport:
    if not start < split_date < end:
        raise ValueError("split_date 必须严格位于 start 与 end 之间")

    shared_loader = ensure_in_memory_bar_loader(loader or get_loader())
    common = {
        "symbols": symbols,
        "factor_name": factor_name,
        "windows": windows,
        "direction": direction,
        "rebalance_days": rebalance_days,
        "select_count": select_count,
        "select_quantile": select_quantile,
        "initial_equity": initial_equity,
        "fee_bps": fee_bps,
        "slippage_bps": slippage_bps,
        "respect_tradeability": respect_tradeability,
        "min_volume": min_volume,
        "price_limit_pct": price_limit_pct,
        "limit_buffer_bps": limit_buffer_bps,
        "include_interactions": include_interactions,
        "max_interactions": max_interactions,
        "adjust": adjust,
        "loader": shared_loader,
    }
    train = run_factor_portfolio_backtest(
        start=start,
        end=split_date - timedelta(days=1),
        **common,
    )
    test = run_factor_portfolio_backtest(
        start=start,
        evaluation_start=split_date,
        end=end,
        **common,
    )
    return FactorPortfolioHoldoutReport(
        history_start=start,
        split_date=split_date,
        end=end,
        train=train,
        test=test,
    )


def run_factor_portfolio_walk_forward(
    *,
    symbols: list[str],
    factor_name: str,
    start: date,
    end: date,
    train_days: int,
    test_days: int,
    step_days: int | None = None,
    windows: list[int] | None = None,
    direction: str = "high",
    rebalance_days: int = 5,
    select_count: int | None = None,
    select_quantile: float = 0.2,
    initial_equity: float = 100_000.0,
    fee_bps: float = 3.0,
    slippage_bps: float = 1.0,
    respect_tradeability: bool = True,
    min_volume: float = 1.0,
    price_limit_pct: float | None = None,
    limit_buffer_bps: float = 5.0,
    include_interactions: bool = False,
    max_interactions: int = 50,
    adjust: AdjustMode = "qfq",
    loader: DataLoader | None = None,
) -> FactorPortfolioWalkForwardReport:
    from qtrade.backtest.comparison import build_walk_forward_windows

    if train_days <= 0 or test_days <= 0:
        raise ValueError("train_days 和 test_days 必须为正数")
    resolved_step_days = step_days or test_days
    if resolved_step_days < test_days:
        raise ValueError("step_days 必须大于等于 test_days，避免测试窗口重叠")
    _, resolved_windows = _validate_factor_portfolio_inputs(
        symbols=symbols,
        factor_name=factor_name,
        start=start,
        end=end,
        evaluation_start=start,
        windows=windows,
        direction=direction,
        rebalance_days=rebalance_days,
        rebalance_offset=0,
        select_count=select_count,
        select_quantile=select_quantile,
        initial_equity=initial_equity,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        min_volume=min_volume,
        price_limit_pct=price_limit_pct,
        limit_buffer_bps=limit_buffer_bps,
        adjust=adjust,
    )
    candidate_windows = build_walk_forward_windows(
        start=start,
        end=end,
        train_days=train_days,
        test_days=test_days,
        step_days=resolved_step_days,
    )
    fold_windows = [
        window
        for window in candidate_windows
        if (window[3] - window[2]).days + 1 >= test_days
    ]
    if not fold_windows:
        raise ValueError("没有生成完整 walk-forward 测试折，请检查时间区间和窗口长度")

    shared_loader = ensure_in_memory_bar_loader(loader or get_loader())
    for symbol in symbols:
        shared_loader.get_daily_bars(symbol, start=start, end=end, adjust=adjust)

    common = {
        "symbols": symbols,
        "factor_name": factor_name,
        "windows": resolved_windows,
        "direction": direction,
        "rebalance_days": rebalance_days,
        "select_count": select_count,
        "select_quantile": select_quantile,
        "initial_equity": initial_equity,
        "fee_bps": fee_bps,
        "slippage_bps": slippage_bps,
        "respect_tradeability": respect_tradeability,
        "min_volume": min_volume,
        "price_limit_pct": price_limit_pct,
        "limit_buffer_bps": limit_buffer_bps,
        "include_interactions": include_interactions,
        "max_interactions": max_interactions,
        "adjust": adjust,
        "loader": shared_loader,
    }
    folds: list[FactorPortfolioWalkForwardFold] = []
    for fold_no, (train_start, train_end, test_start, test_end) in enumerate(fold_windows, start=1):
        if test_start >= test_end:
            raise ValueError(f"第 {fold_no} 折测试区间过短：{test_start} → {test_end}")
        try:
            holdout = run_factor_portfolio_holdout(
                start=train_start,
                split_date=test_start,
                end=test_end,
                **common,
            )
        except ValueError as exc:
            raise ValueError(f"第 {fold_no} 折无法完成：{exc}") from exc
        folds.append(
            FactorPortfolioWalkForwardFold(
                fold=fold_no,
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                train=holdout.train,
                test=holdout.test,
            )
        )
    continuous_test = run_factor_portfolio_backtest(
        start=start,
        evaluation_start=folds[0].test_start,
        end=folds[-1].test_end,
        **common,
    )
    return FactorPortfolioWalkForwardReport(
        symbols=list(symbols),
        factor=factor_name,
        start=start,
        end=end,
        train_days=train_days,
        test_days=test_days,
        step_days=resolved_step_days,
        skipped_partial_fold_count=len(candidate_windows) - len(fold_windows),
        continuous_test=continuous_test,
        folds=folds,
    )


def run_factor_portfolio_rebalance_stress(
    *,
    symbols: list[str],
    factor_name: str,
    start: date,
    end: date,
    evaluation_start: date | None = None,
    windows: list[int] | None = None,
    direction: str = "high",
    rebalance_days: int = 5,
    select_count: int | None = None,
    select_quantile: float = 0.2,
    initial_equity: float = 100_000.0,
    fee_bps: float = 3.0,
    slippage_bps: float = 1.0,
    respect_tradeability: bool = True,
    min_volume: float = 1.0,
    price_limit_pct: float | None = None,
    limit_buffer_bps: float = 5.0,
    include_interactions: bool = False,
    max_interactions: int = 50,
    adjust: AdjustMode = "qfq",
    loader: DataLoader | None = None,
) -> FactorPortfolioRebalanceStressReport:
    resolved_evaluation_start, resolved_windows, sample_by_day = _prepare_factor_portfolio_sample(
        symbols=symbols,
        factor_name=factor_name,
        start=start,
        end=end,
        evaluation_start=evaluation_start,
        windows=windows,
        direction=direction,
        rebalance_days=rebalance_days,
        rebalance_offset=0,
        select_count=select_count,
        select_quantile=select_quantile,
        initial_equity=initial_equity,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        min_volume=min_volume,
        price_limit_pct=price_limit_pct,
        limit_buffer_bps=limit_buffer_bps,
        include_interactions=include_interactions,
        max_interactions=max_interactions,
        adjust=adjust,
        respect_tradeability=respect_tradeability,
        loader=loader,
    )
    return _build_rebalance_stress_report_from_sample(
        sample_by_day=sample_by_day,
        symbols=symbols,
        factor_name=factor_name,
        start=start,
        end=end,
        evaluation_start=resolved_evaluation_start,
        windows=resolved_windows,
        direction=direction,
        rebalance_days=rebalance_days,
        select_count=select_count,
        select_quantile=select_quantile,
        initial_equity=initial_equity,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        respect_tradeability=respect_tradeability,
        min_volume=min_volume,
        price_limit_pct=price_limit_pct,
        limit_buffer_bps=limit_buffer_bps,
        adjust=adjust,
    )


def run_factor_portfolio_cost_stress(
    *,
    symbols: list[str],
    factor_name: str,
    start: date,
    end: date,
    evaluation_start: date | None = None,
    windows: list[int] | None = None,
    direction: str = "high",
    rebalance_days: int = 5,
    select_count: int | None = None,
    select_quantile: float = 0.2,
    initial_equity: float = 100_000.0,
    fee_bps: float = 3.0,
    slippage_scenarios_bps: list[float] | None = None,
    respect_tradeability: bool = True,
    min_volume: float = 1.0,
    price_limit_pct: float | None = None,
    limit_buffer_bps: float = 5.0,
    include_interactions: bool = False,
    max_interactions: int = 50,
    adjust: AdjustMode = "qfq",
    loader: DataLoader | None = None,
) -> FactorPortfolioCostStressReport:
    raw_slippage = (
        [1.0, 5.0, 10.0, 20.0]
        if slippage_scenarios_bps is None
        else slippage_scenarios_bps
    )
    resolved_slippage = sorted(set(raw_slippage))
    if not resolved_slippage:
        raise ValueError("至少需要一个 slippage 场景")
    if not math.isfinite(fee_bps) or any(
        not math.isfinite(value) for value in resolved_slippage
    ):
        raise ValueError("fee_bps 和 slippage 场景必须是有限数值")
    if fee_bps < 0 or any(value < 0 for value in resolved_slippage):
        raise ValueError("fee_bps 和 slippage 场景不能为负数")
    if any(fee_bps + value >= 10_000 for value in resolved_slippage):
        raise ValueError("每个场景的总交易成本必须小于 10000bp")

    resolved_evaluation_start, resolved_windows, sample_by_day = _prepare_factor_portfolio_sample(
        symbols=symbols,
        factor_name=factor_name,
        start=start,
        end=end,
        evaluation_start=evaluation_start,
        windows=windows,
        direction=direction,
        rebalance_days=rebalance_days,
        rebalance_offset=0,
        select_count=select_count,
        select_quantile=select_quantile,
        initial_equity=initial_equity,
        fee_bps=fee_bps,
        slippage_bps=resolved_slippage[0],
        min_volume=min_volume,
        price_limit_pct=price_limit_pct,
        limit_buffer_bps=limit_buffer_bps,
        include_interactions=include_interactions,
        max_interactions=max_interactions,
        adjust=adjust,
        respect_tradeability=respect_tradeability,
        loader=loader,
    )
    scenarios: list[FactorPortfolioCostStressScenario] = []
    for slippage_bps in resolved_slippage:
        try:
            phase_report = _build_rebalance_stress_report_from_sample(
                sample_by_day=sample_by_day,
                symbols=symbols,
                factor_name=factor_name,
                start=start,
                end=end,
                evaluation_start=resolved_evaluation_start,
                windows=resolved_windows,
                direction=direction,
                rebalance_days=rebalance_days,
                select_count=select_count,
                select_quantile=select_quantile,
                initial_equity=initial_equity,
                fee_bps=fee_bps,
                slippage_bps=slippage_bps,
                respect_tradeability=respect_tradeability,
                min_volume=min_volume,
                price_limit_pct=price_limit_pct,
                limit_buffer_bps=limit_buffer_bps,
                adjust=adjust,
            )
        except ValueError as exc:
            raise ValueError(f"滑点场景 {slippage_bps:g}bp 无法完成：{exc}") from exc
        scenarios.append(
            FactorPortfolioCostStressScenario(
                fee_bps=fee_bps,
                slippage_bps=slippage_bps,
                phase_report=phase_report,
            )
        )
    first_report = scenarios[0].phase_report
    return FactorPortfolioCostStressReport(
        symbols=list(symbols),
        factor=factor_name,
        history_start=start,
        evaluation_start=first_report.evaluation_start,
        end=end,
        rebalance_days=rebalance_days,
        scenarios=scenarios,
    )


def factor_portfolio_report_to_markdown(report: FactorPortfolioReport) -> str:
    m = report.metrics
    lines = [
        "# 因子组合回测报告",
        "",
        f"- 生成时间: {report.generated_at.isoformat()}",
        f"- 标的: {','.join(report.symbols)}",
        f"- 因子: {report.factor}",
        f"- 评估区间: {report.start.isoformat()} → {report.end.isoformat()}",
        f"- 因子历史起点: {(report.history_start or report.start).isoformat()}",
        f"- 复权: {report.adjust}",
        f"- 窗口: {report.windows}",
        f"- 方向: {report.direction}",
        f"- 成交模型: {report.execution_model}",
        f"- 持仓模型: {report.holding_model}",
        f"- 可交易性模型: {report.tradeability_model}",
        f"- 基准模型: {report.benchmark_model}",
        "- 基准说明: 同一可用股票池每日等权，不计交易成本与可交易性限制，仅作研究参考",
        "- 相对收益口径: 策略财富 / 基准财富 - 1；信息比率使用日策略收益减日基准收益",
        f"- 指标模型: {report.metrics_model}",
        f"- 调仓间隔: {report.rebalance_days} 个交易样本日",
        f"- 调仓起始偏移: {report.rebalance_offset} 个交易样本日",
        f"- 选股: {_selection_desc(report)}",
        f"- 交易成本: fee {report.fee_bps:.2f}bp + slippage {report.slippage_bps:.2f}bp",
        f"- 可交易性约束: {'on' if report.respect_tradeability else 'off'}",
        f"- 停牌/无量阈值: volume <= {report.min_volume:g}",
        f"- 涨跌停近似: {_price_limit_desc(report)} ± {report.limit_buffer_bps:.1f}bp",
        f"- 总收益: {m.total_return:.2%}",
        f"- 基准总收益: {report.benchmark_metrics.total_return:.2%}",
        f"- 相对基准收益: {report.excess_metrics.total_return:.2%}",
        f"- 年化收益: {m.annual_return:.2%}",
        f"- 年化相对收益: {report.excess_metrics.annual_return:.2%}",
        f"- Sharpe: {m.sharpe:.2f}",
        f"- 信息比率: {report.information_ratio:.2f}",
        f"- 年化跟踪误差: {report.tracking_error:.2%}",
        f"- 最大回撤: {m.max_drawdown:.2%}",
        f"- 期间换手: {m.turnover:.2%}",
        f"- 平均仓位暴露: {m.average_exposure:.2%}",
        f"- 调仓次数: {report.rebalance_count}",
        f"- 平均换手: {report.average_turnover:.2%}",
        f"- 平均持仓数: {report.average_holdings:.2f}",
        f"- 拦截买入次数: {report.blocked_buy_count}",
        f"- 拦截卖出次数: {report.blocked_sell_count}",
        "",
        "| 信号日 | 执行日 | 收益截止 | 持仓数 | 可选数 | 换手 | 成本收益 | 组合收益 | 基准收益 | 相对收益 | 权益 | 持仓 | 买入拦截 | 卖出拦截 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for day in _rebalance_rows(report):
        lines.append(
            "| "
            f"{day.signal_date.isoformat() if day.signal_date else '-'} | "
            f"{day.date.isoformat()} | "
            f"{day.return_end_date.isoformat() if day.return_end_date else '-'} | "
            f"{day.holdings} | "
            f"{day.eligible_count} | "
            f"{day.turnover:.2%} | "
            f"{day.cost_return:.4%} | "
            f"{day.net_return:.4%} | "
            f"{day.benchmark_return:.4%} | "
            f"{day.excess_return:.4%} | "
            f"{day.equity:,.2f} | "
            f"{','.join(day.selected_symbols)} | "
            f"{','.join(day.blocked_buy_symbols)} | "
            f"{','.join(day.blocked_sell_symbols)} |"
        )
    lines.append("")
    return "\n".join(lines)


def factor_portfolio_holdout_to_markdown(report: FactorPortfolioHoldoutReport) -> str:
    train = report.train
    test = report.test
    lines = [
        "# 因子组合时间留出验证",
        "",
        f"- 生成时间: {report.generated_at.isoformat()}",
        f"- 标的: {','.join(train.symbols)}",
        f"- 因子: {train.factor}",
        f"- 因子历史起点: {report.history_start.isoformat()}",
        f"- 请求测试起点: {report.split_date.isoformat()}",
        f"- 实际首个测试执行日: {report.actual_test_start.isoformat()}",
        f"- 结束日: {report.end.isoformat()}",
        f"- 参数: direction={train.direction}, rebalance_days={train.rebalance_days}, "
        f"rebalance_offset={train.rebalance_offset}, {_selection_desc(train)}",
        "- 验证口径: 训练期与测试期分别从空仓和相同初始资金开始；参数固定，测试期不参与参数选择",
        "- 测试期预热: 允许使用测试日前的历史数据计算滚动因子，不使用测试日之后的数据",
        f"- 样本内/样本外相对收益同向: {'yes' if report.stable_excess_sign else 'no'}",
        f"- 样本外跑赢基准: {'yes' if report.test_outperformed else 'no'}",
        "",
        "| 阶段 | 评估区间 | 策略收益 | 基准收益 | 相对收益 | 年化相对收益 | 信息比率 | 最大回撤 | 期间换手 | 调仓次数 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _holdout_markdown_row("样本内", train),
        _holdout_markdown_row("样本外", test),
        "",
    ]
    return "\n".join(lines)


def factor_portfolio_walk_forward_to_markdown(
    report: FactorPortfolioWalkForwardReport,
) -> str:
    config = report.folds[0].train
    continuous = report.continuous_test
    continuous_actual_end = continuous.days[-1].return_end_date or continuous.days[-1].date
    lines = [
        "# 因子组合滚动样本外验证",
        "",
        f"- 生成时间: {report.generated_at.isoformat()}",
        f"- 标的: {','.join(report.symbols)}",
        f"- 因子: {report.factor}",
        f"- 总区间: {report.start.isoformat()} → {report.end.isoformat()}",
        f"- 训练/测试/步长: {report.train_days}/{report.test_days}/{report.step_days} 日历日",
        f"- 固定参数: direction={config.direction}, rebalance_days={config.rebalance_days}, "
        f"rebalance_offset={config.rebalance_offset}, {_selection_desc(config)}",
        "- 连续样本外口径: 固定参数、单一账户，从首个完整测试折起点连续运行至末个完整测试折终点",
        "- 独立折口径: 每折从空仓和相同初始资金开始，仅用于跨时段稳定性检查；独立折收益不做复合",
        "- 测试窗口互不重叠；参数未在任何测试折上选择或调整",
        f"- 折数: {len(report.folds)}",
        f"- 跳过末尾残缺测试折: {report.skipped_partial_fold_count}",
        f"- 连续样本外实际区间: {continuous.days[0].date.isoformat()} → {continuous_actual_end.isoformat()}",
        f"- 连续样本外策略收益: {continuous.metrics.total_return:.2%}",
        f"- 连续样本外基准收益: {continuous.benchmark_metrics.total_return:.2%}",
        f"- 连续样本外相对收益: {continuous.excess_metrics.total_return:.2%}",
        f"- 连续样本外信息比率: {continuous.information_ratio:.2f}",
        f"- 连续样本外最大回撤: {continuous.metrics.max_drawdown:.2%}",
        f"- 连续样本外换手: {continuous.metrics.turnover:.2%}",
        f"- 跑赢基准折数: {report.outperformed_fold_count}/{len(report.folds)} ({report.outperformance_rate:.2%})",
        f"- 样本内/外超额同向折数: {report.stable_excess_fold_count}/{len(report.folds)} ({report.stable_excess_rate:.2%})",
        f"- 测试折相对收益中位数: {report.median_test_excess_return:.2%}",
        f"- 最差测试折相对收益: {report.worst_test_excess_return:.2%}",
        f"- 平均测试信息比率: {report.average_test_information_ratio:.2f}",
        f"- 平均测试换手: {report.average_test_turnover:.2%}",
        "",
        "| 折 | 训练区间 | 测试区间 | 训练相对 | 测试策略 | 测试基准 | 测试相对 | 测试 IR | 测试最大回撤 | 测试换手 | 跑赢 |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for fold in report.folds:
        lines.append(
            "| "
            f"{fold.fold} | "
            f"{fold.train_start.isoformat()} → {fold.train_end.isoformat()} | "
            f"{fold.test_start.isoformat()} → {fold.test_end.isoformat()} | "
            f"{fold.train.excess_metrics.total_return:.2%} | "
            f"{fold.test.metrics.total_return:.2%} | "
            f"{fold.test.benchmark_metrics.total_return:.2%} | "
            f"{fold.test.excess_metrics.total_return:.2%} | "
            f"{fold.test.information_ratio:.2f} | "
            f"{fold.test.metrics.max_drawdown:.2%} | "
            f"{fold.test.metrics.turnover:.2%} | "
            f"{'yes' if fold.test_outperformed else 'no'} |"
        )
    lines.append("")
    return "\n".join(lines)


def factor_portfolio_rebalance_stress_to_markdown(
    report: FactorPortfolioRebalanceStressReport,
) -> str:
    config = report.runs[0].report
    actual_end = config.days[-1].return_end_date or config.days[-1].date
    best = report.best_run
    worst = report.worst_run
    lines = [
        "# 因子组合调仓偏移压力测试",
        "",
        f"- 生成时间: {report.generated_at.isoformat()}",
        f"- 标的: {','.join(report.symbols)}",
        f"- 因子: {report.factor}",
        f"- 因子历史起点: {report.history_start.isoformat()}",
        f"- 请求评估起点: {report.evaluation_start.isoformat()}",
        f"- 实际评估区间: {config.days[0].date.isoformat()} → {actual_end.isoformat()}",
        f"- 调仓间隔/相位数: {report.rebalance_days}/{len(report.runs)} 个交易样本日",
        f"- 固定参数: direction={config.direction}, {_selection_desc(config)}",
        f"- 交易成本: fee {config.fee_bps:.2f}bp + slippage {config.slippage_bps:.2f}bp",
        "- 测试口径: 所有相位使用相同行情、评估区间、初始资金和空仓状态，只改变首次调仓偏移",
        "- 偏移含义: offset=N 时，评估开始后的前 N 个交易样本日保持现金，此后按固定间隔调仓",
        "- 使用原则: 这是稳定性压力测试，不应从结果中挑选最佳偏移作为新参数",
        f"- 策略收益均值/标准差: {report.mean_strategy_return:.2%}/{report.strategy_return_std:.2%}",
        f"- 策略收益极差: {report.strategy_return_range:.2%}",
        f"- 相对收益均值/标准差: {report.mean_excess_return:.2%}/{report.excess_return_std:.2%}",
        f"- 相对收益极差: {report.excess_return_range:.2%}",
        f"- 最差偏移: {worst.rebalance_offset} ({worst.report.excess_metrics.total_return:.2%})",
        f"- 最佳偏移: {best.rebalance_offset} ({best.report.excess_metrics.total_return:.2%})",
        f"- 跑赢基准相位: {report.outperformed_count}/{len(report.runs)} ({report.outperformance_rate:.2%})",
        f"- 平均/最差信息比率: {report.mean_information_ratio:.2f}/{report.worst_information_ratio:.2f}",
        f"- 平均换手: {report.mean_turnover:.2%}",
        f"- 最差最大回撤: {report.worst_max_drawdown:.2%}",
        "",
        "| 偏移 | 首次调仓 | 策略收益 | 基准收益 | 相对收益 | 信息比率 | 最大回撤 | 换手 | 跑赢 |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for run in report.runs:
        row = run.report
        lines.append(
            "| "
            f"{run.rebalance_offset} | "
            f"{run.first_rebalance_date.isoformat() if run.first_rebalance_date else '-'} | "
            f"{row.metrics.total_return:.2%} | "
            f"{row.benchmark_metrics.total_return:.2%} | "
            f"{row.excess_metrics.total_return:.2%} | "
            f"{row.information_ratio:.2f} | "
            f"{row.metrics.max_drawdown:.2%} | "
            f"{row.metrics.turnover:.2%} | "
            f"{'yes' if run.outperformed else 'no'} |"
        )
    lines.append("")
    return "\n".join(lines)


def factor_portfolio_cost_stress_to_markdown(
    report: FactorPortfolioCostStressReport,
) -> str:
    config = report.lowest_cost_scenario.phase_report.runs[0].report
    actual_end = config.days[-1].return_end_date or config.days[-1].date
    first_failure = report.first_nonpositive_worst_scenario
    lines = [
        "# 因子组合成本与滑点压力测试",
        "",
        f"- 生成时间: {report.generated_at.isoformat()}",
        f"- 标的: {','.join(report.symbols)}",
        f"- 因子: {report.factor}",
        f"- 因子历史起点: {report.history_start.isoformat()}",
        f"- 请求评估起点: {report.evaluation_start.isoformat()}",
        f"- 实际评估区间: {config.days[0].date.isoformat()} → {actual_end.isoformat()}",
        f"- 调仓间隔/相位数: {report.rebalance_days}/{report.rebalance_days}",
        f"- 固定参数: direction={config.direction}, {_selection_desc(config)}",
        f"- 成本场景数: {len(report.scenarios)}",
        "- 成本口径: 每次按组合换手 × (fee_bps + slippage_bps) 对称扣减",
        "- 模型边界: 暂未单独建模最低佣金、卖出印花税、买卖价差、成交量容量和非线性冲击",
        "- 使用原则: 所有成本场景均覆盖全部调仓相位；关注最高成本与最差相位，不从结果中择优",
        f"- 各相位收益随成本单调不升: {'yes' if report.monotonic_by_offset else 'no'}",
        "- 首个出现最差相位不跑赢的总成本: "
        + (
            f"{first_failure.total_cost_bps:.2f}bp"
            if first_failure is not None
            else "未在已测场景出现"
        ),
        "",
        "| Fee | 滑点 | 总成本 | 平均策略 | 最差策略 | 平均相对 | 最差相对 | 相对标准差 | 跑赢相位 | 平均/最差 IR | 最差回撤 | 相对最低成本拖累 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for scenario in report.scenarios:
        phase = scenario.phase_report
        lines.append(
            "| "
            f"{scenario.fee_bps:.2f}bp | "
            f"{scenario.slippage_bps:.2f}bp | "
            f"{scenario.total_cost_bps:.2f}bp | "
            f"{phase.mean_strategy_return:.2%} | "
            f"{phase.worst_run.report.metrics.total_return:.2%} | "
            f"{phase.mean_excess_return:.2%} | "
            f"{phase.worst_run.report.excess_metrics.total_return:.2%} | "
            f"{phase.excess_return_std:.2%} | "
            f"{phase.outperformed_count}/{len(phase.runs)} | "
            f"{phase.mean_information_ratio:.2f}/{phase.worst_information_ratio:.2f} | "
            f"{phase.worst_max_drawdown:.2%} | "
            f"{report.mean_strategy_return_drag(scenario):.2%} |"
        )
    lines.extend(
        [
            "",
            "| 总成本 | 滑点 | 偏移 | 策略收益 | 相对收益 | 信息比率 | 最大回撤 | 换手 |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for scenario in report.scenarios:
        for run in scenario.phase_report.runs:
            row = run.report
            lines.append(
                "| "
                f"{scenario.total_cost_bps:.2f}bp | "
                f"{scenario.slippage_bps:.2f}bp | "
                f"{run.rebalance_offset} | "
                f"{row.metrics.total_return:.2%} | "
                f"{row.excess_metrics.total_return:.2%} | "
                f"{row.information_ratio:.2f} | "
                f"{row.metrics.max_drawdown:.2%} | "
                f"{row.metrics.turnover:.2%} |"
            )
    lines.append("")
    return "\n".join(lines)


def write_factor_portfolio_markdown(report: FactorPortfolioReport, path: str | Path) -> Path:
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(factor_portfolio_report_to_markdown(report), encoding="utf-8")
    return out


def write_factor_portfolio_holdout_markdown(
    report: FactorPortfolioHoldoutReport,
    path: str | Path,
) -> Path:
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(factor_portfolio_holdout_to_markdown(report), encoding="utf-8")
    return out


def write_factor_portfolio_holdout_csv(
    report: FactorPortfolioHoldoutReport,
    path: str | Path,
) -> Path:
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        _holdout_summary_row("train", report.train, holdout=report),
        _holdout_summary_row("test", report.test, holdout=report),
    ]
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return out


def write_factor_portfolio_walk_forward_markdown(
    report: FactorPortfolioWalkForwardReport,
    path: str | Path,
) -> Path:
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(factor_portfolio_walk_forward_to_markdown(report), encoding="utf-8")
    return out


def write_factor_portfolio_walk_forward_csv(
    report: FactorPortfolioWalkForwardReport,
    path: str | Path,
) -> Path:
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    config = report.folds[0].train
    rows = [
        {
            **fold.to_row(),
            "factor": report.factor,
            "symbols": ",".join(report.symbols),
            "windows": ",".join(str(window) for window in config.windows),
            "direction": config.direction,
            "rebalance_days": config.rebalance_days,
            "rebalance_offset": config.rebalance_offset,
            "select_count": config.select_count if config.select_count is not None else "",
            "select_quantile": config.select_quantile,
            "adjust": config.adjust,
            "execution_model": config.execution_model,
            "benchmark_model": config.benchmark_model,
            "metrics_model": config.metrics_model,
            "skipped_partial_fold_count": report.skipped_partial_fold_count,
            "continuous_history_start": (
                report.continuous_test.history_start or report.start
            ).isoformat(),
            "continuous_evaluation_start": report.continuous_test.start.isoformat(),
            "continuous_actual_execution_start": report.continuous_test.days[0].date.isoformat(),
            "continuous_actual_return_end": (
                report.continuous_test.days[-1].return_end_date
                or report.continuous_test.days[-1].date
            ).isoformat(),
            "continuous_strategy_return": report.continuous_test.metrics.total_return,
            "continuous_benchmark_return": report.continuous_test.benchmark_metrics.total_return,
            "continuous_excess_return": report.continuous_test.excess_metrics.total_return,
            "continuous_information_ratio": report.continuous_test.information_ratio,
            "continuous_tracking_error": report.continuous_test.tracking_error,
            "continuous_max_drawdown": report.continuous_test.metrics.max_drawdown,
            "continuous_turnover": report.continuous_test.metrics.turnover,
        }
        for fold in report.folds
    ]
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return out


def write_factor_portfolio_rebalance_stress_markdown(
    report: FactorPortfolioRebalanceStressReport,
    path: str | Path,
) -> Path:
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(factor_portfolio_rebalance_stress_to_markdown(report), encoding="utf-8")
    return out


def write_factor_portfolio_rebalance_stress_csv(
    report: FactorPortfolioRebalanceStressReport,
    path: str | Path,
) -> Path:
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    config = report.runs[0].report
    rows = [
        {
            **run.to_row(),
            "factor": report.factor,
            "symbols": ",".join(report.symbols),
            "history_start": report.history_start.isoformat(),
            "evaluation_start": report.evaluation_start.isoformat(),
            "actual_execution_start": config.days[0].date.isoformat(),
            "actual_return_end": (
                config.days[-1].return_end_date or config.days[-1].date
            ).isoformat(),
            "windows": ",".join(str(window) for window in config.windows),
            "direction": config.direction,
            "rebalance_days": config.rebalance_days,
            "select_count": config.select_count if config.select_count is not None else "",
            "select_quantile": config.select_quantile,
            "fee_bps": config.fee_bps,
            "slippage_bps": config.slippage_bps,
            "respect_tradeability": config.respect_tradeability,
            "adjust": config.adjust,
            "execution_model": config.execution_model,
            "benchmark_model": config.benchmark_model,
            "metrics_model": config.metrics_model,
        }
        for run in report.runs
    ]
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return out


def write_factor_portfolio_cost_stress_markdown(
    report: FactorPortfolioCostStressReport,
    path: str | Path,
) -> Path:
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(factor_portfolio_cost_stress_to_markdown(report), encoding="utf-8")
    return out


def write_factor_portfolio_cost_stress_csv(
    report: FactorPortfolioCostStressReport,
    path: str | Path,
) -> Path:
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    config = report.lowest_cost_scenario.phase_report.runs[0].report
    rows = []
    for scenario in report.scenarios:
        scenario_summary = scenario.to_row()
        for run in scenario.phase_report.runs:
            rows.append(
                {
                    "fee_bps": scenario.fee_bps,
                    "slippage_bps": scenario.slippage_bps,
                    "total_cost_bps": scenario.total_cost_bps,
                    **run.to_row(),
                    "scenario_mean_strategy_return": scenario_summary["mean_strategy_return"],
                    "scenario_worst_strategy_return": scenario_summary["worst_strategy_return"],
                    "scenario_mean_excess_return": scenario_summary["mean_excess_return"],
                    "scenario_worst_excess_return": scenario_summary["worst_excess_return"],
                    "scenario_excess_return_std": scenario_summary["excess_return_std"],
                    "scenario_outperformance_rate": scenario_summary["outperformance_rate"],
                    "mean_strategy_drag_vs_lowest_cost": report.mean_strategy_return_drag(scenario),
                    "monotonic_by_offset": report.monotonic_by_offset,
                    "factor": report.factor,
                    "symbols": ",".join(report.symbols),
                    "history_start": report.history_start.isoformat(),
                    "evaluation_start": report.evaluation_start.isoformat(),
                    "windows": ",".join(str(window) for window in config.windows),
                    "direction": config.direction,
                    "rebalance_days": config.rebalance_days,
                    "select_count": (
                        config.select_count if config.select_count is not None else ""
                    ),
                    "select_quantile": config.select_quantile,
                    "respect_tradeability": config.respect_tradeability,
                    "adjust": config.adjust,
                    "execution_model": config.execution_model,
                    "benchmark_model": config.benchmark_model,
                    "metrics_model": config.metrics_model,
                }
            )
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return out


def write_factor_portfolio_csv(report: FactorPortfolioReport, path: str | Path) -> Path:
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            **day.to_row(),
            "adjust": report.adjust,
            "history_start": (report.history_start or report.start).isoformat(),
            "evaluation_start": report.start.isoformat(),
            "rebalance_offset": report.rebalance_offset,
        }
        for day in report.days
    ]
    fieldnames = list(rows[0]) if rows else []
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return out


def _validate_factor_portfolio_inputs(
    *,
    symbols: list[str],
    factor_name: str,
    start: date,
    end: date,
    evaluation_start: date | None,
    windows: list[int] | None,
    direction: str,
    rebalance_days: int,
    rebalance_offset: int,
    select_count: int | None,
    select_quantile: float,
    initial_equity: float,
    fee_bps: float,
    slippage_bps: float,
    min_volume: float,
    price_limit_pct: float | None,
    limit_buffer_bps: float,
    adjust: AdjustMode,
) -> tuple[date, list[int]]:
    if not symbols:
        raise ValueError("至少需要一个标的")
    if start >= end:
        raise ValueError("start 必须早于 end")
    resolved_evaluation_start = evaluation_start or start
    if not start <= resolved_evaluation_start < end:
        raise ValueError("evaluation_start 必须在 start（含）与 end（不含）之间")
    if not factor_name:
        raise ValueError("factor_name 不能为空")
    if direction not in {"high", "low"}:
        raise ValueError("direction 只能是 high 或 low")
    if rebalance_days <= 0:
        raise ValueError("rebalance_days 必须为正数")
    if not 0 <= rebalance_offset < rebalance_days:
        raise ValueError("rebalance_offset 必须在 0（含）与 rebalance_days（不含）之间")
    if select_count is not None and select_count <= 0:
        raise ValueError("select_count 必须为正数")
    if not 0 < select_quantile <= 1:
        raise ValueError("select_quantile 必须在 0-1 之间")
    if initial_equity <= 0:
        raise ValueError("initial_equity 必须为正数")
    if fee_bps < 0 or slippage_bps < 0:
        raise ValueError("fee_bps 和 slippage_bps 不能为负数")
    if fee_bps + slippage_bps >= 10_000:
        raise ValueError("总交易成本必须小于 10000bp")
    if min_volume < 0:
        raise ValueError("min_volume 不能为负数")
    if price_limit_pct is not None and not 0 < price_limit_pct < 1:
        raise ValueError("price_limit_pct 必须在 0-1 之间")
    if limit_buffer_bps < 0:
        raise ValueError("limit_buffer_bps 不能为负数")
    if adjust not in {"none", "qfq", "hfq"}:
        raise ValueError("adjust 必须是 none/qfq/hfq")
    resolved_windows = sorted(set(windows or [5, 20, 60]))
    if any(window <= 1 for window in resolved_windows):
        raise ValueError("window 必须大于 1")
    return resolved_evaluation_start, resolved_windows


def _prepare_factor_portfolio_sample(
    *,
    symbols: list[str],
    factor_name: str,
    start: date,
    end: date,
    evaluation_start: date | None,
    windows: list[int] | None,
    direction: str,
    rebalance_days: int,
    rebalance_offset: int,
    select_count: int | None,
    select_quantile: float,
    initial_equity: float,
    fee_bps: float,
    slippage_bps: float,
    min_volume: float,
    price_limit_pct: float | None,
    limit_buffer_bps: float,
    include_interactions: bool,
    max_interactions: int,
    adjust: AdjustMode,
    respect_tradeability: bool,
    loader: DataLoader | None,
) -> tuple[date, list[int], list[tuple[date, pd.DataFrame]]]:
    resolved_evaluation_start, resolved_windows = _validate_factor_portfolio_inputs(
        symbols=symbols,
        factor_name=factor_name,
        start=start,
        end=end,
        evaluation_start=evaluation_start,
        windows=windows,
        direction=direction,
        rebalance_days=rebalance_days,
        rebalance_offset=rebalance_offset,
        select_count=select_count,
        select_quantile=select_quantile,
        initial_equity=initial_equity,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        min_volume=min_volume,
        price_limit_pct=price_limit_pct,
        limit_buffer_bps=limit_buffer_bps,
        adjust=adjust,
    )
    resolved_loader = ensure_in_memory_bar_loader(loader or get_loader())
    sample = _load_portfolio_factor_sample(
        symbols=symbols,
        start=start,
        end=end,
        windows=resolved_windows,
        factor_name=factor_name,
        include_interactions=include_interactions,
        max_interactions=max_interactions,
        adjust=adjust,
        respect_tradeability=respect_tradeability,
        min_volume=min_volume,
        price_limit_pct=price_limit_pct,
        limit_buffer_bps=limit_buffer_bps,
        loader=resolved_loader,
    )
    if sample.empty:
        raise ValueError("没有可用因子样本，无法进行组合回测")
    sample = sample[sample["date"] >= resolved_evaluation_start].reset_index(drop=True)
    if sample.empty:
        raise ValueError("评估区间没有可用因子样本，无法进行组合回测")
    sample_by_day = [
        (day, day_sample.reset_index(drop=True))
        for day, day_sample in sample.groupby("date", sort=True)
    ]
    return resolved_evaluation_start, resolved_windows, sample_by_day


def _build_factor_portfolio_report_from_sample(
    *,
    sample_by_day: list[tuple[date, pd.DataFrame]],
    symbols: list[str],
    factor_name: str,
    start: date,
    end: date,
    evaluation_start: date,
    windows: list[int],
    direction: str,
    rebalance_days: int,
    rebalance_offset: int,
    select_count: int | None,
    select_quantile: float,
    initial_equity: float,
    fee_bps: float,
    slippage_bps: float,
    respect_tradeability: bool,
    min_volume: float,
    price_limit_pct: float | None,
    limit_buffer_bps: float,
    adjust: AdjustMode,
) -> FactorPortfolioReport:
    days = _simulate_factor_portfolio(
        sample_by_day=sample_by_day,
        direction=direction,
        rebalance_days=rebalance_days,
        rebalance_offset=rebalance_offset,
        select_count=select_count,
        select_quantile=select_quantile,
        initial_equity=initial_equity,
        total_cost_bps=fee_bps + slippage_bps,
        respect_tradeability=respect_tradeability,
    )
    if not days:
        raise ValueError("没有生成可用组合权益曲线")

    equity_curve = _portfolio_equity_curve(days, initial_equity=initial_equity, field="equity")
    benchmark_curve = _portfolio_equity_curve(
        days,
        initial_equity=initial_equity,
        field="benchmark_equity",
    )
    excess_curve = _portfolio_equity_curve(
        days,
        initial_equity=initial_equity,
        field="excess_equity",
    )
    metrics = compute_metrics(
        equity_curve,
        traded_notional=sum(day.traded_notional for day in days),
        exposures=[day.gross_exposure for day in days],
    )
    benchmark_metrics = compute_metrics(
        benchmark_curve,
        exposures=[1.0 for _ in days],
    )
    excess_metrics = compute_metrics(excess_curve, risk_free=0.0)
    tracking_error, information_ratio = _active_return_metrics(days)
    return FactorPortfolioReport(
        symbols=list(symbols),
        factor=factor_name,
        start=evaluation_start,
        end=end,
        windows=windows,
        direction=direction,
        rebalance_days=rebalance_days,
        rebalance_offset=rebalance_offset,
        select_count=select_count,
        select_quantile=select_quantile,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        respect_tradeability=respect_tradeability,
        min_volume=min_volume,
        price_limit_pct=price_limit_pct,
        limit_buffer_bps=limit_buffer_bps,
        initial_equity=initial_equity,
        metrics=metrics,
        benchmark_metrics=benchmark_metrics,
        excess_metrics=excess_metrics,
        tracking_error=tracking_error,
        information_ratio=information_ratio,
        days=days,
        history_start=start,
        adjust=adjust,
    )


def _build_rebalance_stress_report_from_sample(
    *,
    sample_by_day: list[tuple[date, pd.DataFrame]],
    symbols: list[str],
    factor_name: str,
    start: date,
    end: date,
    evaluation_start: date,
    windows: list[int],
    direction: str,
    rebalance_days: int,
    select_count: int | None,
    select_quantile: float,
    initial_equity: float,
    fee_bps: float,
    slippage_bps: float,
    respect_tradeability: bool,
    min_volume: float,
    price_limit_pct: float | None,
    limit_buffer_bps: float,
    adjust: AdjustMode,
) -> FactorPortfolioRebalanceStressReport:
    runs: list[FactorPortfolioRebalanceStressRun] = []
    for offset in range(rebalance_days):
        try:
            result = _build_factor_portfolio_report_from_sample(
                sample_by_day=sample_by_day,
                symbols=symbols,
                factor_name=factor_name,
                start=start,
                end=end,
                evaluation_start=evaluation_start,
                windows=windows,
                direction=direction,
                rebalance_days=rebalance_days,
                rebalance_offset=offset,
                select_count=select_count,
                select_quantile=select_quantile,
                initial_equity=initial_equity,
                fee_bps=fee_bps,
                slippage_bps=slippage_bps,
                respect_tradeability=respect_tradeability,
                min_volume=min_volume,
                price_limit_pct=price_limit_pct,
                limit_buffer_bps=limit_buffer_bps,
                adjust=adjust,
            )
        except ValueError as exc:
            raise ValueError(f"调仓偏移 {offset} 无法完成：{exc}") from exc
        runs.append(
            FactorPortfolioRebalanceStressRun(
                rebalance_offset=offset,
                report=result,
            )
        )
    return FactorPortfolioRebalanceStressReport(
        symbols=list(symbols),
        factor=factor_name,
        history_start=start,
        evaluation_start=evaluation_start,
        end=end,
        rebalance_days=rebalance_days,
        runs=runs,
    )


def _load_portfolio_factor_sample(
    *,
    symbols: list[str],
    start: date,
    end: date,
    windows: list[int],
    factor_name: str,
    include_interactions: bool,
    max_interactions: int,
    adjust: AdjustMode,
    respect_tradeability: bool,
    min_volume: float,
    price_limit_pct: float | None,
    limit_buffer_bps: float,
    loader: DataLoader,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for symbol in symbols:
        df = loader.get_daily_bars(symbol, start=start, end=end, adjust=adjust)
        if df.empty:
            continue
        work = df.copy().sort_values("date").reset_index(drop=True)
        work["date"] = pd.to_datetime(work["date"]).dt.date
        open_price = work["open"].astype(float)
        close = work["close"].astype(float)
        volume = work["volume"].astype(float)
        amount = work["amount"].astype(float) if "amount" in work else pd.Series(0.0, index=work.index)
        suspended = _suspended_mask(volume=volume, amount=amount, min_volume=min_volume)

        # The factor is known only after this row closes. Execution therefore
        # happens at the next available open, and the holding return spans from
        # that open to the following available open.
        execution_date = work["date"].shift(-1)
        return_end_date = work["date"].shift(-2)
        execution_open = open_price.shift(-1)
        next_open = open_price.shift(-2)
        execution_open_return = execution_open / close - 1
        execution_suspended = suspended.shift(-1).fillna(True).astype(bool)
        symbol_limit_pct = price_limit_pct
        if symbol_limit_pct is None:
            symbol_limit_pct = ashare_price_limit_pct(symbol)
        limit_up, limit_down = _price_limit_masks(
            bar_return=execution_open_return,
            price_limit_pct=symbol_limit_pct,
            limit_buffer_bps=limit_buffer_bps,
        )
        if respect_tradeability:
            buyable = ~(execution_suspended | limit_up)
            sellable = ~(execution_suspended | limit_down)
        else:
            buyable = pd.Series(True, index=work.index)
            sellable = pd.Series(True, index=work.index)
        factor = compute_factor_series(
            work,
            factor_name=factor_name,
            windows=windows,
            include_interactions=include_interactions,
            max_interactions=max_interactions,
        ).reset_index(drop=True)
        frame = pd.DataFrame(
            {
                "date": execution_date,
                "signal_date": work["date"],
                "return_end_date": return_end_date,
                "symbol": work["symbol"].astype(str),
                "factor": factor,
                "next_return": next_open / execution_open - 1,
                "execution_open": execution_open,
                "execution_prev_close": close,
                "execution_open_return": execution_open_return,
                "buyable": buyable,
                "sellable": sellable,
                "is_suspended": execution_suspended,
                "is_limit_up": limit_up,
                "is_limit_down": limit_down,
            }
        )
        frames.append(frame)
    if not frames:
        raise ValueError("没有可用历史 K 线，无法进行组合回测")
    sample = pd.concat(frames, ignore_index=True)
    sample = sample.replace([np.inf, -np.inf], np.nan).dropna()
    return sample.sort_values(["date", "symbol"]).reset_index(drop=True)


def _simulate_factor_portfolio(
    *,
    sample_by_day: list[tuple[date, pd.DataFrame]],
    direction: str,
    rebalance_days: int,
    rebalance_offset: int,
    select_count: int | None,
    select_quantile: float,
    initial_equity: float,
    total_cost_bps: float,
    respect_tradeability: bool,
) -> list[FactorPortfolioDay]:
    current_weights: dict[str, float] = {}
    equity = initial_equity
    benchmark_equity = initial_equity
    excess_equity = initial_equity
    out: list[FactorPortfolioDay] = []
    for idx, (day, day_sample) in enumerate(sample_by_day):
        signal_date = _single_date(day_sample, "signal_date")
        return_end_date = _single_date(day_sample, "return_end_date")
        eligible_count = int(day_sample["buyable"].sum()) if "buyable" in day_sample else len(day_sample)
        blocked_buy_symbols: list[str] = []
        blocked_sell_symbols: list[str] = []
        cost_return = 0.0
        turnover = 0.0
        if idx >= rebalance_offset and (idx - rebalance_offset) % rebalance_days == 0:
            raw_target_weights = _select_equal_weights(
                day_sample,
                direction=direction,
                select_count=select_count,
                select_quantile=select_quantile,
                require_buyable=False,
            )
            target_weights = _tradeable_target_weights(
                day_sample=day_sample,
                current_weights=current_weights,
                raw_target_weights=raw_target_weights,
                direction=direction,
                select_count=select_count,
                select_quantile=select_quantile,
                respect_tradeability=respect_tradeability,
            )
            blocked_buy_symbols = sorted(set(raw_target_weights) - set(target_weights))
            blocked_sell_symbols = sorted(
                symbol
                for symbol in current_weights
                if symbol in target_weights and symbol not in raw_target_weights
            )
            turnover = _portfolio_turnover(current_weights, target_weights)
            cost_return = turnover * total_cost_bps / 10_000
            current_weights = target_weights

        returns = dict(zip(day_sample["symbol"].astype(str), day_sample["next_return"].astype(float), strict=False))
        benchmark_returns = [_finite_return(value) for value in returns.values()]
        benchmark_return = float(np.mean(benchmark_returns)) if benchmark_returns else 0.0
        gross_return = sum(weight * _finite_return(returns.get(symbol, 0.0)) for symbol, weight in current_weights.items())
        equity_before = equity
        net_return = (1 - cost_return) * (1 + gross_return) - 1
        excess_return = _relative_return(net_return, benchmark_return)
        traded_notional = equity_before * turnover
        equity *= 1 + net_return
        benchmark_equity *= 1 + benchmark_return
        excess_equity *= 1 + excess_return
        out.append(
            FactorPortfolioDay(
                date=day,
                signal_date=signal_date,
                return_end_date=return_end_date,
                selected_symbols=sorted(current_weights),
                blocked_buy_symbols=blocked_buy_symbols,
                blocked_sell_symbols=blocked_sell_symbols,
                gross_return=gross_return,
                cost_return=cost_return,
                net_return=net_return,
                benchmark_return=benchmark_return,
                excess_return=excess_return,
                turnover=turnover,
                holdings=len(current_weights),
                eligible_count=eligible_count,
                gross_exposure=sum(abs(weight) for weight in current_weights.values()),
                traded_notional=traded_notional,
                equity=equity,
                benchmark_equity=benchmark_equity,
                excess_equity=excess_equity,
            )
        )
        # Keep quantities fixed between rebalances. Constant daily weights
        # would imply uncharged daily trading and understate future turnover.
        if 1 + gross_return <= 0:
            raise ValueError("portfolio wealth must remain positive")
        current_weights = {
            symbol: weight * (1 + _finite_return(returns.get(symbol, 0.0))) / (1 + gross_return)
            for symbol, weight in current_weights.items()
        }
    return out


def _portfolio_equity_curve(
    days: list[FactorPortfolioDay],
    *,
    initial_equity: float,
    field: str,
) -> list[tuple[datetime, Decimal]]:
    first_day = days[0].date
    curve = [(datetime.combine(first_day, datetime.min.time()), Decimal(str(initial_equity)))]
    curve.extend(
        (
            datetime.combine(day.return_end_date or day.date, datetime.min.time()),
            Decimal(str(getattr(day, field))),
        )
        for day in days
    )
    return curve


def _active_return_metrics(days: list[FactorPortfolioDay]) -> tuple[float, float]:
    active_returns = np.asarray(
        [day.net_return - day.benchmark_return for day in days],
        dtype=float,
    )
    if len(active_returns) < 2:
        return 0.0, 0.0
    daily_tracking_error = float(np.std(active_returns, ddof=1))
    tracking_error = daily_tracking_error * math.sqrt(ANNUAL_DAYS)
    information_ratio = (
        float(np.mean(active_returns)) / daily_tracking_error * math.sqrt(ANNUAL_DAYS)
        if daily_tracking_error > 1e-12
        else 0.0
    )
    return tracking_error, information_ratio


def _relative_return(strategy_return: float, benchmark_return: float) -> float:
    if benchmark_return <= -1:
        raise ValueError("基准单期收益不能小于等于 -100%")
    return (1 + strategy_return) / (1 + benchmark_return) - 1


def _select_equal_weights(
    sample: pd.DataFrame,
    *,
    direction: str,
    select_count: int | None,
    select_quantile: float,
    require_buyable: bool = True,
) -> dict[str, float]:
    if sample.empty:
        return {}
    if require_buyable and "buyable" in sample:
        sample = sample[sample["buyable"].astype(bool)]
        if sample.empty:
            return {}
    ascending = direction == "low"
    ranked = sample.sort_values(["factor", "symbol"], ascending=[ascending, True])
    n = len(ranked)
    count = select_count if select_count is not None else max(1, math.ceil(n * select_quantile))
    count = min(max(count, 1), n)
    selected = ranked.head(count)["symbol"].astype(str).tolist()
    weight = 1.0 / len(selected)
    return {symbol: weight for symbol in selected}


def _tradeable_target_weights(
    *,
    day_sample: pd.DataFrame,
    current_weights: dict[str, float],
    raw_target_weights: dict[str, float],
    direction: str,
    select_count: int | None,
    select_quantile: float,
    respect_tradeability: bool,
) -> dict[str, float]:
    if not respect_tradeability:
        return raw_target_weights

    sellable_by_symbol = _bool_by_symbol(day_sample, "sellable")
    blocked_keeps = {
        symbol: weight
        for symbol, weight in current_weights.items()
        if not sellable_by_symbol.get(symbol, False)
    }
    available_weight = max(0.0, 1.0 - sum(blocked_keeps.values()))
    if available_weight <= 1e-12:
        return blocked_keeps
    buyable_target = _select_equal_weights(
        day_sample,
        direction=direction,
        select_count=select_count,
        select_quantile=select_quantile,
        require_buyable=True,
    )
    buyable_target = {symbol: weight for symbol, weight in buyable_target.items() if symbol not in blocked_keeps}
    if not buyable_target:
        return blocked_keeps

    scaled = {
        symbol: weight * available_weight
        for symbol, weight in buyable_target.items()
        if weight * available_weight > 1e-12
    }
    return {**blocked_keeps, **scaled}


def _bool_by_symbol(sample: pd.DataFrame, column: str) -> dict[str, bool]:
    if column not in sample:
        return {}
    return dict(zip(sample["symbol"].astype(str), sample[column].astype(bool), strict=False))


def _single_date(sample: pd.DataFrame, column: str) -> date | None:
    if column not in sample:
        return None
    values = sorted({value for value in sample[column].dropna()})
    return values[0] if len(values) == 1 else None


def _suspended_mask(*, volume: pd.Series, amount: pd.Series, min_volume: float) -> pd.Series:
    # Some adapters cannot provide turnover and encode the missing amount as
    # zero. A positive volume is therefore the authoritative tradability signal.
    volume_values = pd.to_numeric(volume, errors="coerce")
    amount_values = pd.to_numeric(amount, errors="coerce")
    return volume_values.le(min_volume).where(
        volume_values.notna(),
        amount_values.fillna(0).le(0),
    ).astype(bool)


def _price_limit_masks(
    *,
    bar_return: pd.Series,
    price_limit_pct: float | None,
    limit_buffer_bps: float,
) -> tuple[pd.Series, pd.Series]:
    if price_limit_pct is None:
        return pd.Series(False, index=bar_return.index), pd.Series(False, index=bar_return.index)
    buffer = limit_buffer_bps / 10_000
    limit_up = bar_return >= price_limit_pct - buffer
    limit_down = bar_return <= -price_limit_pct + buffer
    return limit_up.fillna(False), limit_down.fillna(False)


def _portfolio_turnover(old: dict[str, float], new: dict[str, float]) -> float:
    symbols = set(old) | set(new)
    return sum(abs(new.get(symbol, 0.0) - old.get(symbol, 0.0)) for symbol in symbols)


def _finite_return(value: float) -> float:
    return value if math.isfinite(value) else 0.0


def _holdout_markdown_row(label: str, report: FactorPortfolioReport) -> str:
    last_date = report.days[-1].return_end_date or report.days[-1].date
    period = f"{report.days[0].date.isoformat()} → {last_date.isoformat()}"
    return (
        f"| {label} | {period} | {report.metrics.total_return:.2%} | "
        f"{report.benchmark_metrics.total_return:.2%} | "
        f"{report.excess_metrics.total_return:.2%} | "
        f"{report.excess_metrics.annual_return:.2%} | "
        f"{report.information_ratio:.2f} | {report.metrics.max_drawdown:.2%} | "
        f"{report.metrics.turnover:.2%} | {report.rebalance_count} |"
    )


def _holdout_summary_row(
    period: str,
    report: FactorPortfolioReport,
    *,
    holdout: FactorPortfolioHoldoutReport,
) -> dict[str, Any]:
    last_date = report.days[-1].return_end_date or report.days[-1].date
    return {
        "period": period,
        "history_start": (report.history_start or report.start).isoformat(),
        "evaluation_start": report.start.isoformat(),
        "actual_execution_start": report.days[0].date.isoformat(),
        "actual_return_end": last_date.isoformat(),
        "split_date": holdout.split_date.isoformat(),
        "factor": report.factor,
        "symbols": ",".join(report.symbols),
        "adjust": report.adjust,
        "rebalance_offset": report.rebalance_offset,
        "execution_model": report.execution_model,
        "benchmark_model": report.benchmark_model,
        "metrics_model": report.metrics_model,
        "strategy_total_return": report.metrics.total_return,
        "benchmark_total_return": report.benchmark_metrics.total_return,
        "excess_total_return": report.excess_metrics.total_return,
        "annual_excess_return": report.excess_metrics.annual_return,
        "information_ratio": report.information_ratio,
        "tracking_error": report.tracking_error,
        "max_drawdown": report.metrics.max_drawdown,
        "turnover": report.metrics.turnover,
        "rebalance_count": report.rebalance_count,
        "stable_excess_sign": holdout.stable_excess_sign,
        "test_outperformed": holdout.test_outperformed,
    }


def _selection_desc(report: FactorPortfolioReport) -> str:
    if report.select_count is not None:
        return f"Top {report.select_count}"
    return f"Top {report.select_quantile:.0%}"


def _price_limit_desc(report: FactorPortfolioReport) -> str:
    if report.price_limit_pct is None:
        return "prefix board defaults (ST/listing metadata unavailable)"
    return f"{report.price_limit_pct:.2%}"


def _rebalance_rows(report: FactorPortfolioReport) -> list[FactorPortfolioDay]:
    rows = [day for day in report.days if day.turnover > 1e-12]
    return rows or report.days[:1]
