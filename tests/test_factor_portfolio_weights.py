"""Hand-computable portfolio accounting, independent of data providers."""
from datetime import date, timedelta

import pandas as pd
import pytest

from qtrade.backtest.factor_portfolio import _simulate_factor_portfolio


def _run(returns, *, rebalance_days=5, cost=0., buyable=True):
    samples = []
    for i, values in enumerate(returns):
        day = date(2024, 1, 2) + timedelta(days=i)
        samples.append((day, pd.DataFrame({
            "symbol": ["000001.SZ", "600036.SH"], "factor": [1., 2.],
            "next_return": values, "signal_date": day - timedelta(days=1),
            "return_end_date": day + timedelta(days=1),
            "buyable": [True, buyable], "sellable": True,
        })))
    return _simulate_factor_portfolio(
        sample_by_day=samples, direction="low", rebalance_days=rebalance_days,
        rebalance_offset=0, select_count=2, select_quantile=.2,
        initial_equity=100., total_cost_bps=cost, respect_tradeability=True,
    )


def test_non_rebalance_day_keeps_quantities_not_equal_weights():
    days = _run([(1., 0.), (-.5, 0.)])
    # A doubles then halves; unchanged A/B quantities finish at their cost.
    assert days[0].equity == pytest.approx(150)
    assert days[1].gross_return == pytest.approx(-1 / 3)
    assert days[1].equity == pytest.approx(100)
    assert days[1].turnover == 0
    # The explicitly daily rebalanced reference is different (150 * .75).
    assert days[1].benchmark_equity == pytest.approx(112.5)


def test_rebalance_turnover_uses_drifted_weights_and_charges_cost():
    days = _run([(1., 0.), (0., 0.)], rebalance_days=1, cost=10)
    assert days[1].turnover == pytest.approx(1 / 3)
    assert days[1].cost_return == pytest.approx(.001 / 3)
    assert days[1].equity == pytest.approx(100 * .999 * 1.5 * (1 - .001 / 3))


def test_weight_drift_preserves_cash_and_exposure():
    # An unbuyable half stays in cash; no hidden leverage or cash reinvestment.
    from unittest.mock import patch

    from qtrade.backtest import factor_portfolio

    with patch.object(factor_portfolio, "_tradeable_target_weights", return_value={"000001.SZ": .5}):
        days = _run([(1., 0.), (-.5, 0.)])
    assert days[0].gross_exposure == pytest.approx(.5)
    assert days[1].gross_exposure == pytest.approx(2 / 3)
    assert days[1].equity == pytest.approx(100)
