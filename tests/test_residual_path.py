"""Causal and statistical invariants; no market data needed."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.residual_path import YEARS, paired_delta, verdict
from qtrade.strategies.research_residual_path import cross_section, path_scores


def test_market_loading_drops_out_and_formation_does_not_refit():
    rng = np.random.default_rng(8)
    index = rng.normal(0, 0.01, 220)
    path = rng.normal(0.001, 0.01, 100)
    returns = np.vstack([np.zeros((120, 2)), np.column_stack([path, path])])
    returns += index[:, None] * [0.3, 2.0] + [0.001, -0.002]
    scores, q = path_scores(returns, index)
    assert scores[0, 0] != pytest.approx(scores[1, 0])
    assert scores[:, 1] == pytest.approx([path.mean() / path.std(ddof=1)] * 2)
    assert q[0] == q[1]
    with pytest.raises(ValueError, match="variation"):
        path_scores(returns, np.zeros(220))


def test_persistent_and_jumpy_paths_with_same_sum():
    market = np.linspace(-0.02, 0.02, 220)
    steady = np.array([0.002] * 80 + [-0.003] * 20)
    jumpy = np.array([-0.001] * 90 + [0.019] * 10)
    assert steady.sum() == pytest.approx(jumpy.sum())
    paths = np.vstack([np.zeros((120, 3)), np.column_stack([steady, jumpy, -steady])])
    scores, q = path_scores(paths, market)
    assert q == pytest.approx([0.6, -0.8, 0.6])
    assert scores[0, 2] > scores[0, 1] > 0
    assert 0 < scores[1, 2] < scores[1, 1]
    assert scores[2, 2] < scores[2, 1] < 0


def test_skip_recent_returns_adjust_split_and_neutralize_both_sizes():
    days = [(date(2021, 1, 1) + timedelta(days=i)).isoformat() for i in range(241)]
    rng = np.random.default_rng(34)
    names = [str(i) for i in range(40)]
    market = dict(zip(days, rng.normal(100, 1, 241), strict=True))
    prices = rng.integers(10, 60, size=(241, 40))
    history = {
        d: {c: dict(close=prices[i, j], preclose=prices[i - 1, j]) for j, c in enumerate(names)}
        for i, d in enumerate(days)
    }
    caps = {
        c: dict(
            status="ok", notice=days[5], effective=days[5], total=100 + i, float=20 + (7 * i) % 41
        )
        for i, c in enumerate(names)
    }
    x, q = cross_section(days, history, market, {}, caps)
    assert np.allclose(pd.DataFrame(caps).T[["total", "float"]].rank().T @ x, 0)
    split = {
        (names[0], days[159]): dict(
            announcement_date=days[155], share_multiplier=2, cash_per_share_before_tax=0
        )
    }
    for d in days[159:]:
        history[d][names[0]]["close"] /= 2
        history[d][names[0]]["preclose"] /= 2
    for d in days[-20:]:
        del history[d]
        del market[d]
    after, q2 = cross_section(days, history, market, split, caps)
    pd.testing.assert_frame_equal(x, after)
    pd.testing.assert_series_equal(q, q2)
    caps[names[1]]["notice"] = days[-1]
    with pytest.raises(ValueError, match="controls"):
        cross_section(days, history, market, split, caps)


def test_gate_cannot_choose_on_profits_and_blocks_do_not_pool_stocks():
    ci = paired_delta([[0.1] * 23, [-0.08] * 23])
    assert ci["ci975"] == pytest.approx([0.01, 0.01])
    with pytest.raises(ValueError):
        paired_delta([[1] * 22, [1] * 23])
    accounts = {
        y: {
            k: dict(net=i, drawdown=0.1, sharpe=1, reverse_matched=True)
            for i, k in enumerate(["raw", "residual", "quality"])
        }
        for y in YEARS
    }
    stats = dict(delta_residual=dict(passed=False), delta_quality=dict(passed=True))
    decision = verdict(stats, accounts)
    assert not decision["residual"]["keep"] and decision["quality"]["keep"]
    accounts["2024"]["quality"] = {"invalid": "unsettled"}
    assert not verdict(stats, accounts)["quality"]["keep"]
