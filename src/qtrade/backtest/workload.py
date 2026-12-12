"""Lightweight workload and cache preflight estimates for factor research."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from math import comb

from qtrade.data.schema import AdjustMode

DEFAULT_MAX_RESEARCH_SYMBOLS = 30
DEFAULT_MAX_ESTIMATED_SAMPLE_ROWS = 100_000
DEFAULT_MAX_ESTIMATED_ROW_VISITS = 2_000_000

_TRADING_DAYS_PER_YEAR = 252
_CALENDAR_DAYS_PER_YEAR = 365
_ESTIMATED_SAMPLE_BYTES_PER_ROW = 2_048
_ESTIMATED_RESULT_BYTES_PER_DAY_RUN = 512
_CACHE_START_TOLERANCE_DAYS = 7
_CACHE_END_TOLERANCE_DAYS = 3


@dataclass(frozen=True)
class ResearchWorkloadEstimate:
    symbol_count: int
    calendar_days: int
    estimated_trading_days: int
    estimated_sample_rows: int
    backtest_runs: int
    estimated_row_visits: int
    estimated_working_set_mib: float


@dataclass(frozen=True)
class CacheCoverageSummary:
    complete_symbols: tuple[str, ...]
    partial_symbols: tuple[str, ...]
    missing_symbols: tuple[str, ...]
    unreadable_symbols: tuple[str, ...]

    @property
    def refresh_count(self) -> int:
        return (
            len(self.partial_symbols)
            + len(self.missing_symbols)
            + len(self.unreadable_symbols)
        )


def estimate_factor_workload(
    *,
    symbol_count: int,
    start: date,
    end: date,
    backtest_runs: int = 1,
) -> ResearchWorkloadEstimate:
    """Estimate factor-research size without loading market data.

    The estimate intentionally uses a simple 252/365 trading-day ratio. It is
    a safety budget, not an exact runtime or memory benchmark.
    """
    if symbol_count <= 0:
        raise ValueError("symbol_count 必须为正数")
    if start > end:
        raise ValueError("start 不能晚于 end")
    if backtest_runs <= 0:
        raise ValueError("backtest_runs 必须为正数")

    calendar_days = (end - start).days + 1
    estimated_trading_days = _estimate_trading_days(calendar_days)
    estimated_sample_rows = symbol_count * estimated_trading_days
    estimated_row_visits = estimated_sample_rows * backtest_runs
    estimated_bytes = (
        estimated_sample_rows * _ESTIMATED_SAMPLE_BYTES_PER_ROW
        + estimated_trading_days
        * backtest_runs
        * _ESTIMATED_RESULT_BYTES_PER_DAY_RUN
    )
    return ResearchWorkloadEstimate(
        symbol_count=symbol_count,
        calendar_days=calendar_days,
        estimated_trading_days=estimated_trading_days,
        estimated_sample_rows=estimated_sample_rows,
        backtest_runs=backtest_runs,
        estimated_row_visits=estimated_row_visits,
        estimated_working_set_mib=estimated_bytes / (1024 * 1024),
    )


def estimate_expanding_history_workload(
    *,
    symbol_count: int,
    start: date,
    end: date,
    backtest_runs: int = 1,
) -> ResearchWorkloadEstimate:
    """Estimate engines that recompute indicators over growing history each bar."""
    estimate = estimate_factor_workload(
        symbol_count=symbol_count,
        start=start,
        end=end,
        backtest_runs=backtest_runs,
    )
    per_symbol_run_visits = (
        estimate.estimated_trading_days * (estimate.estimated_trading_days + 1) // 2
    )
    return ResearchWorkloadEstimate(
        symbol_count=estimate.symbol_count,
        calendar_days=estimate.calendar_days,
        estimated_trading_days=estimate.estimated_trading_days,
        estimated_sample_rows=estimate.estimated_sample_rows,
        backtest_runs=estimate.backtest_runs,
        estimated_row_visits=per_symbol_run_visits * symbol_count * backtest_runs,
        estimated_working_set_mib=estimate.estimated_working_set_mib,
    )


def estimate_walk_forward_workload(
    *,
    symbol_count: int,
    start: date,
    end: date,
    fold_count: int,
    train_days: int,
    test_days: int,
    param_combinations: int,
) -> ResearchWorkloadEstimate:
    """Estimate incremental bar visits across walk-forward train/test folds."""
    if fold_count <= 0:
        raise ValueError("fold_count 必须为正数")
    if train_days <= 0 or test_days <= 0:
        raise ValueError("train_days 和 test_days 必须为正数")
    if param_combinations <= 0:
        raise ValueError("param_combinations 必须为正数")

    backtest_runs = fold_count * (param_combinations + 1)
    estimate = estimate_factor_workload(
        symbol_count=symbol_count,
        start=start,
        end=end,
        backtest_runs=backtest_runs,
    )
    train_trading_days = _estimate_trading_days(train_days)
    test_trading_days = _estimate_trading_days(test_days)
    # Each validation run scans the training window once to warm indicators,
    # then starts trading and measuring performance in the test window.
    fold_visits = (param_combinations + 1) * train_trading_days + test_trading_days
    return ResearchWorkloadEstimate(
        symbol_count=estimate.symbol_count,
        calendar_days=estimate.calendar_days,
        estimated_trading_days=estimate.estimated_trading_days,
        estimated_sample_rows=estimate.estimated_sample_rows,
        backtest_runs=estimate.backtest_runs,
        estimated_row_visits=fold_visits * symbol_count * fold_count,
        estimated_working_set_mib=estimate.estimated_working_set_mib,
    )


def guard_factor_workload(
    estimate: ResearchWorkloadEstimate,
    *,
    max_estimated_rows: int = DEFAULT_MAX_ESTIMATED_SAMPLE_ROWS,
    max_row_visits: int = DEFAULT_MAX_ESTIMATED_ROW_VISITS,
) -> None:
    """Reject an oversized research workload before cache/network access."""
    if max_estimated_rows <= 0:
        raise ValueError("max_estimated_rows 必须为正数")
    if max_row_visits <= 0:
        raise ValueError("max_row_visits 必须为正数")
    if estimate.estimated_sample_rows > max_estimated_rows:
        raise ValueError(
            f"预计历史样本行数 {estimate.estimated_sample_rows:,} "
            f"超过资源保护上限 {max_estimated_rows:,}；"
            "请减少 --symbol、缩短日期，或确认机器可承受后调高 "
            "--max-estimated-rows"
        )
    if estimate.estimated_row_visits > max_row_visits:
        raise ValueError(
            f"预计重复扫描量 {estimate.estimated_row_visits:,} 行 "
            f"超过资源保护上限 {max_row_visits:,}；"
            "请减少内部回测次数/标的/历史区间，或确认机器可承受后调高 "
            "--max-row-visits"
        )


def estimate_factor_candidate_count(
    *,
    windows: list[int],
    include_interactions: bool,
    max_interactions: int,
) -> int:
    """Return the number of factor series built by ``build_factor_candidates``."""
    resolved_windows = sorted(set(windows))
    if not resolved_windows or any(window <= 1 for window in resolved_windows):
        raise ValueError("window 必须大于 1")
    if max_interactions < 0:
        raise ValueError("max_interactions 不能为负数")

    base_factors = len(resolved_windows) * 5
    transformed_factors = base_factors * 3
    if not include_interactions:
        return transformed_factors
    interaction_factors = min(comb(base_factors, 2), max_interactions)
    return transformed_factors + interaction_factors


def inspect_daily_cache_coverage(
    *,
    symbols: list[str],
    start: date,
    end: date,
    adjust: AdjustMode,
) -> CacheCoverageSummary:
    """Inspect local daily cache coverage without fetching market data."""
    from qtrade.data import cache as bar_cache

    complete: list[str] = []
    partial: list[str] = []
    missing: list[str] = []
    unreadable: list[str] = []
    required_start = start + timedelta(days=_CACHE_START_TOLERANCE_DAYS)
    required_end = end - timedelta(days=_CACHE_END_TOLERANCE_DAYS)

    for symbol in symbols:
        try:
            coverage = bar_cache.cache_coverage(symbol, adjust=adjust, period="daily")
        except Exception:
            # Parquet readers may raise backend-specific exceptions. Surface the
            # symbol as unreadable instead of hiding the preflight result.
            unreadable.append(symbol)
            continue
        if coverage is None:
            missing.append(symbol)
            continue
        starts_in_time = coverage[0] <= required_start
        ends_in_time = coverage[1] >= required_end
        if starts_in_time and ends_in_time:
            complete.append(symbol)
        else:
            partial.append(symbol)

    return CacheCoverageSummary(
        complete_symbols=tuple(complete),
        partial_symbols=tuple(partial),
        missing_symbols=tuple(missing),
        unreadable_symbols=tuple(unreadable),
    )


def _estimate_trading_days(calendar_days: int) -> int:
    return max(
        1,
        (calendar_days * _TRADING_DAYS_PER_YEAR + _CALENDAR_DAYS_PER_YEAR - 1)
        // _CALENDAR_DAYS_PER_YEAR,
    )
