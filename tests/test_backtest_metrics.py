"""Deterministic tests for backtest metric definitions."""
from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal

import numpy as np
import pytest

from qtrade.backtest.metrics import ANNUAL_DAYS, compute_metrics


def test_metrics_use_daily_excess_returns_and_report_resource_usage():
    returns = np.array([0.01, -0.005, 0.002], dtype=float)
    equities = [100_000.0]
    for daily_return in returns:
        equities.append(equities[-1] * (1 + daily_return))
    start = datetime(2024, 1, 1)
    curve = [
        (start + timedelta(days=index), Decimal(str(equity)))
        for index, equity in enumerate(equities)
    ]

    metrics = compute_metrics(
        curve,
        trade_pnls=[100.0, -50.0],
        fill_count=5,
        traded_notional=250_000.0,
        exposures=[0.0, 0.25, 0.5, 0.75],
        risk_free=0.0,
    )

    expected_sharpe = returns.mean() / returns.std(ddof=1) * np.sqrt(ANNUAL_DAYS)
    downside = np.minimum(returns, 0.0)
    expected_sortino = (
        returns.mean() * ANNUAL_DAYS
        / (np.sqrt(np.mean(np.square(downside))) * np.sqrt(ANNUAL_DAYS))
    )

    assert metrics.sharpe == pytest.approx(expected_sharpe)
    assert metrics.sortino == pytest.approx(expected_sortino)
    assert metrics.n_fills == 5
    assert metrics.n_trades == 2
    assert metrics.win_rate == 0.5
    assert metrics.profit_loss_ratio == 2.0
    assert metrics.turnover == pytest.approx(250_000.0 / np.mean(equities))
    assert metrics.average_exposure == pytest.approx(0.375)
    assert metrics.max_exposure == pytest.approx(0.75)
    assert metrics.raw["daily_observations"] == 3
