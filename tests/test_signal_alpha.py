"""Synthetic checks for three separate historical hypotheses."""

from datetime import date, timedelta

import numpy as np
import pytest

from qtrade.backtest.signal_alpha import admitted_plans, diagnostics
from qtrade.strategies.research_signal_alpha import FACTORS, features, historical_arrays
from scripts.study_signal_alpha import gated_accounts


def test_latest_peak_and_excess_down_volume():
    r = np.zeros((240, 2))
    r[-4:, 0] = [0.25, -0.2, 0.25, -0.2]
    r[-4:, 1] = [0.25, -0.2, 0.0, 0.0]
    volume = np.ones((20, 2))
    volume[-1, 0] = 11
    raw = features(r, np.linspace(-0.03, 0.03, 120), volume)
    np.testing.assert_allclose(raw["proximity"], [0.8, 0.8])
    np.testing.assert_array_equal(raw["recency"], [-1, -3])
    np.testing.assert_allclose(raw["down_volume"], [12 / 30 - 2 / 20, 0])


def test_down_beta_compares_two_slopes_not_downside_volatility():
    market = np.linspace(-0.02, 0.02, 120)
    returns = np.zeros((240, 2))
    returns[-120:, 0] = 1.5 * market + 0.002
    returns[-120:, 1] = np.where(market < 0, 2 * market, market)
    volume = np.ones((20, 2))
    result = features(returns, market, volume)
    np.testing.assert_allclose(result["down_beta"], [0, 0.5], atol=1e-12)
    with pytest.raises(ValueError, match="market variation"):
        features(returns, abs(market), volume)


def test_only_past_volume_converted_and_ex_day_cash_applied_once():
    days = [str(date(2021, 1, 1) + timedelta(days=i)) for i in range(241)]
    data = {d: {"a": dict(close=10.0, preclose=10.0, volume=100, adjustflag="3")} for d in days}
    for d in days[-2:]:
        data[d]["a"].update(close=4.5, preclose=4.5, volume=200)
    event = dict(announcement_date=days[-3], share_multiplier=2.0, cash_per_share_before_tax=1.0)
    actions = {("a", days[-2]): event}
    r, vol = historical_arrays(days, ["a"], data, actions)
    np.testing.assert_allclose(r, 0)
    np.testing.assert_allclose(vol, 200)
    event["announcement_date"] = days[-1]
    with pytest.raises(ValueError, match="unavailable"):
        historical_arrays(days, ["a"], data, actions)


def test_gate_excludes_negative_or_unprofitable_direction(tmp_path):
    def row():
        result = dict(eligible=160, pool=0.0)
        for k in FACTORS:
            result[k] = dict(
                raw_ic=0.05,
                ic=0.04,
                partial=0.03,
                top=0.002,
                lift=0.002,
                spread=0.01,
                quintiles=[0.0] * 5,
            )
        result["down_beta"]["partial"] = -0.01
        result["down_volume"]["lift"] = -0.001
        return result

    records = {
        k: {i: row() for i in range(n)} for k, n in (("dev", 48), ("2023", 23), ("2024", 23))
    }
    stats = diagnostics(records)
    assert stats["gates"]["recency"]["passed"]
    plans = admitted_plans(stats, {y: {k: {} for k in FACTORS} for y in ("2023", "2024")})
    assert all(list(p) == ["recency"] for p in plans.values())
    for obs in records["dev"].values():
        obs["recency"]["partial"] = -0.02
    stats = diagnostics(records)
    out = tmp_path / "signals"
    assert not gated_accounts(out, stats, {}, ())["replayed"]
    assert not out.exists()
