"""Offline checks for the two-sleeve optimizer and temporal split."""

import json

import numpy as np
import pandas as pd
import pytest

from qtrade.strategies import research_sleeve_mpt as model
from scripts import study_g150_frontier as f


@pytest.mark.parametrize(
    "mu", [[0.065, 0.045], [0.05, 0.10], [-0.07, -0.09], [0.31, -0.13], [0.0, 0.0]]
)
def test_closed_form_against_feasible_portfolios(mu):
    u = np.asarray(mu)
    c = np.array([[0.03, 0.004], [0.004, 0.02]])
    weights = model.solve(u, c)
    g = np.linspace(0.20, 0.80, 3001)
    w = np.column_stack([g, 1 - g])
    mean = w @ u
    var = (w @ c * w).sum(axis=1)
    assert model.point(weights["gmv"], u, c)["vol"] <= np.sqrt(var.min()) + 1e-12
    assert model.point(weights["msr"], u, c)["sharpe"] >= (mean / np.sqrt(var)).max() - 1e-12
    assert model.point(weights["mvo"], u, c)["utility"] >= (mean - 2 * var).max() - 1e-12
    assert weights["inverse"] == pytest.approx(np.sqrt(0.02) / (np.sqrt(0.02) + np.sqrt(0.03)))
    for value in weights.values():
        assert 0.20 <= value <= 0.80 and sum(f.split(value)) == 1_000_000


def test_reject_invalid_and_no_future():
    with pytest.raises(ValueError):
        model.solve([1, 1], np.ones((2, 2)))
    with pytest.raises(ValueError):
        model.moments(np.array([[0.0, 0.1], [0.01, np.nan], [0.2, 0.31]]))
    with pytest.raises(ValueError):
        f.estimate(pd.DataFrame([[0.02, 0.01]], index=["2024-01-02"], columns=f.LEGS))
    with pytest.raises(ValueError):
        f.split(0.90)


def test_dates_and_estimation_error():
    returns = np.random.default_rng(4).normal(0.0002, 0.01, size=(400, 2))
    raw, centered, cov = model.moments(returns)
    np.testing.assert_allclose(np.diff(raw), 2 * np.diff(centered))
    np.testing.assert_allclose(cov, np.cov(returns.T) * 252)
    dates = [f"{year}-{i:03d}" for year in range(2020, 2024) for i in range(100)]
    frame = pd.DataFrame(returns, index=dates, columns=f.LEGS)
    first = f.expanding(frame)
    frame.iloc[-100:, 0] += 0.01
    second = f.expanding(frame)
    assert len(first) == 15 and all(a["train_end"] < a["start"] for a in first)
    assert [r["weight"] for r in first] == [r["weight"] for r in second]
    assert first[-1]["net"] != second[-1]["net"]
    assert model.bootstrap(returns) == model.bootstrap(returns)


def test_gate_accepts_only_joint_improvement():
    years = {str(i): {"sharpe": np.float64(0.8)} for i in range(4)}
    old = dict(cagr=0.09, drawdown=0.15, sharpe=0.80, years=years)
    new = dict(
        cagr=0.10, drawdown=0.151, sharpe=np.float64(0.9), years={y: {"sharpe": 0.9} for y in years}
    )
    assert json.loads(json.dumps(f.judge(new, old)))["passed"]
    assert not f.judge(new | {"drawdown": 0.16}, old)["passed"]
    assert not f.judge(new | {"years": years}, old)["passed"]


@pytest.mark.parametrize("spread", [0.05, -0.05, 0.0])
def test_frontier_excludes_dominated_and_infeasible_weights(spread):
    from scripts.report_g150_frontier import frontier

    mu = np.array([0.08 + spread, 0.08])
    cov = np.array([[0.03, 0.004], [0.004, 0.02]])
    weights = model.solve(mu, cov)
    frame = frontier(
        dict(mu=mu, cov=cov, weights=weights, unrestricted=model.solve(mu, cov, (0, 1)))
    )
    active = frame[frame.efficient]
    assert active.allowed.all()
    assert weights["gmv"] in set(active.g150)
    assert (
        active["mean"].is_monotonic_increasing
        if spread >= 0
        else active["mean"].is_monotonic_decreasing
    )
    if spread == 0:
        assert len(active) == 1
    else:
        assert (model.HIGH if spread > 0 else model.LOW) in set(active.g150)
        assert active.sort_values("vol")["mean"].is_monotonic_increasing
        assert (frame.allowed & ~frame.efficient).any()
