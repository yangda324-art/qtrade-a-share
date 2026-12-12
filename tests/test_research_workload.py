from __future__ import annotations

from datetime import date

import pytest

from qtrade.backtest.workload import (
    estimate_expanding_history_workload,
    estimate_factor_candidate_count,
    estimate_factor_workload,
    estimate_walk_forward_workload,
    guard_factor_workload,
    inspect_daily_cache_coverage,
)
from qtrade.core.config import get_settings
from qtrade.data import cache as bar_cache


def test_factor_workload_estimate_counts_rows_runs_and_memory():
    estimate = estimate_factor_workload(
        symbol_count=10,
        start=date(2024, 1, 1),
        end=date(2024, 12, 31),
        backtest_runs=20,
    )

    assert estimate.calendar_days == 366
    assert estimate.estimated_trading_days == 253
    assert estimate.estimated_sample_rows == 2_530
    assert estimate.estimated_row_visits == 50_600
    assert estimate.estimated_working_set_mib > 0


def test_factor_workload_guard_checks_sample_rows_before_row_visits():
    estimate = estimate_factor_workload(
        symbol_count=10,
        start=date(2024, 1, 1),
        end=date(2024, 12, 31),
        backtest_runs=20,
    )

    with pytest.raises(ValueError, match="预计历史样本行数 2,530"):
        guard_factor_workload(
            estimate,
            max_estimated_rows=2_000,
            max_row_visits=100_000,
        )

    with pytest.raises(ValueError, match="预计重复扫描量 50,600"):
        guard_factor_workload(
            estimate,
            max_estimated_rows=10_000,
            max_row_visits=50_000,
        )


def test_factor_candidate_count_matches_transforms_and_interaction_cap():
    assert estimate_factor_candidate_count(
        windows=[5, 20, 60, 20],
        include_interactions=False,
        max_interactions=50,
    ) == 45
    assert estimate_factor_candidate_count(
        windows=[5, 20, 60],
        include_interactions=True,
        max_interactions=50,
    ) == 95


def test_expanding_history_workload_counts_cumulative_history():
    estimate = estimate_expanding_history_workload(
        symbol_count=1,
        start=date(2024, 1, 1),
        end=date(2024, 12, 31),
        backtest_runs=2,
    )

    assert estimate.estimated_trading_days == 253
    assert estimate.estimated_row_visits == 64_262


def test_walk_forward_workload_includes_validation_warmup_history():
    estimate = estimate_walk_forward_workload(
        symbol_count=1,
        start=date(2024, 1, 1),
        end=date(2025, 12, 31),
        fold_count=2,
        train_days=365,
        test_days=90,
        param_combinations=3,
    )

    assert estimate.backtest_runs == 8
    assert estimate.estimated_row_visits == 2_142


def test_daily_cache_inspection_classifies_coverage_without_network(monkeypatch):
    coverage = {
        "000001.SZ": (date(2023, 12, 29), date(2025, 1, 2)),
        "000002.SZ": (date(2024, 2, 1), date(2025, 1, 2)),
        "000003.SZ": None,
    }

    def _coverage(symbol, *, adjust, period):
        assert adjust == "qfq"
        assert period == "daily"
        if symbol == "000004.SZ":
            raise OSError("broken parquet")
        return coverage[symbol]

    monkeypatch.setattr(bar_cache, "cache_coverage", _coverage)
    summary = inspect_daily_cache_coverage(
        symbols=["000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ"],
        start=date(2024, 1, 1),
        end=date(2024, 12, 31),
        adjust="qfq",
    )

    assert summary.complete_symbols == ("000001.SZ",)
    assert summary.partial_symbols == ("000002.SZ",)
    assert summary.missing_symbols == ("000003.SZ",)
    assert summary.unreadable_symbols == ("000004.SZ",)
    assert summary.refresh_count == 3


def test_cache_coverage_read_does_not_create_symbol_directory():
    settings = get_settings()
    symbol_dir = settings.paths.cache_dir / "bars" / "000001.SZ"

    assert not symbol_dir.exists()
    assert bar_cache.cache_coverage("000001.SZ") is None
    assert not symbol_dir.exists()
