"""Synthetic-only attribution, signal boundary and isolated budget tests."""

import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.g150_common import GROUPS, explain, market_dominates
from qtrade.strategies.research_g150_breadth import budget, trailing


def design() -> pd.DataFrame:
    n = np.arange(1, 101, dtype=float)
    return pd.DataFrame(dict(industry="all", board="one", total=n, amount=n, impact=1 / n))


def test_shapley_shared_effect_not_counted_twice():
    x = design()
    ret = (x.total.to_numpy() / 1000 - 0.06)[:, None]
    held = np.zeros_like(ret)
    held[:10] = 100
    parts = explain(x, ret, held).iloc[0]
    assert parts["market"] == pytest.approx(ret.mean() * held.sum())
    assert parts["size"] == pytest.approx(parts["liquidity"])
    assert parts["industry"] == pytest.approx(0)
    assert parts["board"] == pytest.approx(0)
    assert parts["remaining"] == pytest.approx(0)
    assert parts.sum() == pytest.approx((ret * held).sum())


def test_equal_returns_across_industries_are_only_market():
    x = design()
    x["industry"] = np.arange(100) % 5
    held = np.eye(100, 2) * 1000
    out = explain(x, np.full_like(held, -0.03), held, weighted=True)
    np.testing.assert_allclose(out.market, [-30, -30])
    np.testing.assert_allclose(out[list(GROUPS)], 0, atol=1e-9)
    with pytest.raises(ValueError):
        explain(x, np.full_like(held, np.nan), held)


def test_gate_needs_both_periods_and_impact_proxy():
    table = pd.DataFrame(
        [
            dict(period=p, method=m, market=-10, **dict.fromkeys(GROUPS, -2))
            for p in ("feb", "ytd")
            for m in ("amount", "impact")
        ]
    )
    assert market_dominates(table)
    table.loc[3, "size"] = -11
    assert not market_dominates(table)
    with pytest.raises(ValueError):
        market_dominates(table.iloc[:3])


def test_breadth_boundary_and_unchanged_prices():
    assert budget(np.r_[-np.ones(75), np.zeros(25)])["cap"] == 0.60
    assert budget(np.r_[-np.ones(74), np.zeros(26)])["cap"] == 0.80
    with pytest.raises(ValueError):
        budget(np.array([np.nan, -0.1]))


@pytest.mark.skipif(not os.environ.get("HOLDOUT_ROOT"), reason="isolated Phase 22 runner")
def test_budget_effect_clips_exposure_and_preserves_empty_legs():
    from scripts.report_g150_common import budget_effect

    base = np.array([0.0, 0.8, 0.8, 0.4])
    trial = np.array([0.1, 0.4, 0.9, 0.2])
    changes = np.array([0.0, -0.1, 0.05, 0.02])
    stats = budget_effect(base, changes, trial)
    assert stats["average_common"] == pytest.approx(0.35)
    assert stats["constant_multiplier"] == pytest.approx(0.7)
    assert stats["fixed_dd"] == pytest.approx(0.07)
    assert stats["varying_dd"] == pytest.approx(0.05)
    assert stats["varying_gross"] == pytest.approx(0.95 * 1.05 * 1.01 - 1)


def test_trailing_ex_date_and_future_invariance():
    p = SimpleNamespace(
        codes=["a", "b"],
        dates=[f"{i:03}" for i in range(22)],
        bars=np.ones((2, 22, 9)),
        cash=np.zeros((2, 22)),
        multiplier=np.ones((2, 22)),
        anomalies=np.zeros((2, 22), bool),
    )
    p.bars[0, 5:, 3] = 0.45
    p.cash[0, 5] = 0.1
    p.multiplier[0, 5] = 2
    p.bars[1, 20, 3] = 0.9
    ids = np.array([0, 1])
    notices = {("a", "005"): "004"}
    t = trailing(p, ids, "020", notices)
    np.testing.assert_allclose(t, [0, -0.1])
    p.bars[:, 21, :] = np.nan
    np.testing.assert_equal(trailing(p, ids, "020", notices), t)
    with pytest.raises(ValueError):
        trailing(p, ids, "020", {("a", "005"): "006"})


@pytest.mark.skipif(not os.environ.get("HOLDOUT_ROOT"), reason="isolated Phase 22 runner")
def test_budget_reduction_and_recovery():
    from qtrade.backtest import batch_swing, size_diversification
    from scripts.replay_g150_breadth import validate

    days = [f"2024-{i // 20 + 1:02}-{i % 20 + 1:02}" for i in range(69)]
    names = [f"sh.60{i:04}" for i in range(20)]
    schedule = {d: names for d in days[:60:20]}
    schedule[days[60]] = []
    caps = dict(zip(days[:60:20], [0.80, 0.60, 0.80], strict=True))
    targets = dict(caps=caps, weights={d: dict.fromkeys(names, v / 20) for d, v in caps.items()})
    validate(schedule, targets)
    with pytest.raises(ValueError):
        validate(schedule, dict(targets, caps=caps | {days[20]: 0.80}))
    tape = {
        d: {
            c: dict(
                open=10,
                close=10,
                preclose=10,
                vendor_trade_status="1",
                vendor_is_st="0",
                observed_activity_blocked=False,
                volume=4000000,
            )
            for c in names
        }
        for d in days
    }
    tape["2023-12-29"] = {}
    stats, book = batch_swing.batch_replay(
        tape, [], {}, ["2023-12-29", *days], days, schedule, **targets
    )
    stats.update(unpaid=0, total_cost=round(sum(stats["costs"].values()), 2))
    size_diversification.audit(book, stats, tape, set(), 20)
    w = [m["market_value"] / m["net_assets"] for m in book["marks"]]
    np.testing.assert_allclose([w[2], w[22], w[42], w[-1]], [0.8, 0.6, 0.8, 0], atol=0.01)
