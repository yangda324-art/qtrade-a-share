"""Synthetic paths and date blocks only. No historical database or external clients."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.volatility_alpha import YEARS, block_test, factor_panel, prediction, verdict
from qtrade.strategies.research_volatility import (
    ARMS,
    FACTORS,
    cross_section,
    low_risk,
    remove_controls,
)


def test_downside_uses_all_dates_and_only_negative_moves():
    market = np.linspace(-0.02, 0.02, 60)
    paths = np.array([[0.02, -0.02], [-0.01, 0.01]] * 30)
    scores = low_risk(paths, market)
    assert scores[:, 0] == pytest.approx(-paths.std(axis=0, ddof=1))
    assert scores[:, 1] == pytest.approx(-np.array([0.01, 0.02]) / np.sqrt(2))
    with pytest.raises(ValueError, match="60 finite"):
        low_risk(paths[1:], market[1:])


def test_market_and_intercept_removed_without_erasing_noise():
    market = np.random.default_rng(12).normal(0, 0.012, 60)
    common = 0.001 + market * 1.5
    noise = np.cos(np.arange(60)) * 0.01
    x = low_risk(np.column_stack((common, common + noise, noise)), market)
    assert abs(x[0, 2]) < 1e-12
    assert x[1, 2] == pytest.approx(x[2, 2]) and x[2, 2] < 0
    with pytest.raises(ValueError, match="variation"):
        low_risk(common[:, None], np.ones(60))


def panel():
    days = [(date(2021, 1, 1) + timedelta(days=i)).isoformat() for i in range(61)]
    rng = np.random.default_rng(34)
    names = [str(i) for i in range(50)]
    market = dict(zip(days, rng.normal(100, 1, 61), strict=True))
    prices = rng.integers(50, 100, size=(61, 50))
    history = {
        d: {c: dict(close=prices[i, j], preclose=prices[i - 1, j]) for j, c in enumerate(names)}
        for i, d in enumerate(days)
    }
    caps = {
        c: dict(
            status="ok", notice=days[1], effective=days[2], total=100 + i, float=20 + (7 * i) % 51
        )
        for i, c in enumerate(names)
    }
    return days, history, market, {}, caps


def test_split_dividend_and_point_in_time_guards():
    days, history, market, actions, caps = panel()
    old, _ = cross_section(days, history, market, actions, caps)
    d = days[-1]
    # Final price after a 2-for-1 split and 1 cash per original share.
    history[d]["0"]["close"] = (history[d]["0"]["close"] - 1) / 2
    actions["0", d] = dict(
        announcement_date=days[-4], share_multiplier=2, cash_per_share_before_tax=1
    )
    new, _ = cross_section(days, history, market, actions, caps)
    pd.testing.assert_frame_equal(new, old)
    actions["0", d]["announcement_date"] = "2021-04-01"
    with pytest.raises(ValueError, match="Unpublished"):
        cross_section(days, history, market, actions, caps)
    caps["1"]["notice"] = d
    with pytest.raises(ValueError, match="controls"):
        cross_section(days, history, market, actions, caps)


def test_partial_rank_not_reranked_or_used_as_future_portfolio_weight():
    scores, ranks = cross_section(*panel())
    future = pd.Series(np.random.default_rng(9).permutation(50), index=ranks.index)
    stats = prediction(scores, ranks, future[::-1])
    reversed_label = prediction(scores, ranks, -future)
    for k in FACTORS:
        # Independent check from the inverse joint rank correlation matrix.
        joint = ranks.assign(outcome=future).corr()
        inv = np.linalg.inv(joint.to_numpy())
        i = joint.columns.get_loc(k)
        expected = -inv[i, -1] / np.sqrt(inv[i, i] * inv[-1, -1])
        assert stats[k]["partial"] == pytest.approx(expected)
        assert reversed_label[k]["partial"] == pytest.approx(-expected)
        assert 0 < stats[k]["retained"] < 1
        assert np.allclose(ranks.drop(columns=k).T @ scores["unique_" + k], 0)
    for arm in ARMS:
        assert stats[arm]["target"] == reversed_label[arm]["target"]


def test_no_fallback_on_degenerate_controls_or_unsealed_calendar():
    sizes = pd.DataFrame(dict(cap=[1, 2, 3], free=[2, 4, 6]))
    with pytest.raises(ValueError, match="Degenerate"):
        remove_controls(pd.Series([1, 3, 2]), sizes)
    with pytest.raises(ValueError, match="calendar"):
        factor_panel({}, {}, [], {}, ["2024-12-30"], {})


def test_date_block_and_profit_gates_are_separate():
    x = np.array([[0.2] * 23, [-0.05] * 23])
    ci = block_test(x)
    assert ci["interval"] == pytest.approx([0.075, 0.075])
    assert not ci["passed"]
    assert block_test(abs(x))["passed"]
    with pytest.raises(ValueError):
        block_test(x[:, :-1])
    accounts = {y: {k: dict(net=10, reverse_matched=True) for k in ARMS} for y in YEARS}
    stats = {y: {k: dict(lift=0.001) for k in ARMS} for y in YEARS}
    stats["independent"] = {k: dict(passed=k != "total") for k in FACTORS}
    accounts["2024"]["unique_idio"] = dict(invalid="outstanding")
    decision = verdict(stats, accounts)
    assert not decision["total"]["keep"] and decision["total"]["raw_profit"]
    assert decision["downside"]["keep"] and not decision["idio"]["keep"]
    stats["2023"]["unique_downside"]["lift"] = -0.01
    assert not verdict(stats, accounts)["downside"]["keep"]
