"""Offline return/risk invariants with synthetic histories."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.return_risk import YEARS, compare, partial_ic, select
from qtrade.strategies.research_return_risk import ARMS, CANDIDATES, candidates, signals, targets


def test_volume_in_signal_units_and_economic_link():
    days = [f"2021-01-{i:02}" for i in range(1, 22)]
    cap = {
        "a": dict(
            status="ok",
            notice=days[1],
            effective=days[10],
            listed=2000,
            shares=3000,
            total="33000",
            float="22000",
        )
    }
    rows = {d: {"a": dict(close=20, preclose=20, volume=100, adjustflag="3")} for d in days}
    for d in days[10:]:
        rows[d]["a"].update(close=10, preclose=10, volume=200)
    rows[days[-1]]["a"]["close"] = 11
    e = dict(announcement_date=days[9], share_multiplier=2, cash_per_share_before_tax=1)
    data = candidates(days, rows, {("a", days[10]): e}, cap)
    assert data.loc["a"].tolist() == pytest.approx([-0.1, -0.155, -0.1])
    with pytest.raises(ValueError, match="Unresolved"):
        candidates(days, rows, {}, cap)


def test_conditional_signal_has_no_linear_control_rank_exposure():
    rng = np.random.default_rng(71)
    days = [(date(2021, 1, 1) + timedelta(days=i)).isoformat() for i in range(61)]
    names = [str(i) for i in range(80)]
    m = dict(zip(days, rng.uniform(90, 105, 61), strict=True))
    prices = rng.integers(60, 100, size=(61, 80))
    tape = {
        d: {
            c: dict(
                close=int(prices[i, j]),
                preclose=int(prices[i - 1, j]),
                volume=int(rng.integers(10, 10000)),
                adjustflag="3",
            )
            for j, c in enumerate(names)
        }
        for i, d in enumerate(days)
    }
    caps = {
        c: dict(
            status="ok",
            notice=days[1],
            effective=days[3],
            listed=j + 100,
            shares=500,
            total=str(prices[-1, j] * 500),
            float=str(prices[-1, j] * (j + 100)),
        )
        for j, c in enumerate(names)
    }
    scores, ranks, risk = signals(days, tape, m, {}, caps, CANDIDATES)
    y = pd.Series(rng.normal(size=80), index=names)
    precision = np.linalg.inv(ranks.assign(outcome=y.rank()).corr())
    for k in CANDIDATES:
        assert np.allclose(ranks.drop(columns=k).T @ scores[k], 0)
        assert abs(scores[k].corr(risk)) < 1e-10
        i = ranks.columns.get_loc(k)
        expected = -precision[i, -1] / np.sqrt(precision[i, i] * precision[-1, -1])
        assert partial_ic(k, scores, ranks, y[::-1]) == pytest.approx(expected)
        assert partial_ic(k, scores, ranks, -y) == pytest.approx(-expected)


def test_only_worst_fifth_is_excluded_and_ranking_is_preserved():
    risk = pd.Series(range(52))
    score = -risk
    fixed = targets(score, risk)
    assert fixed == targets(score[::-1], risk[::-1])
    assert fixed["base"] == list(range(20))
    assert fixed["screened"] == list(range(10, 30))
    assert targets(risk, risk)["screened"] == targets(risk, risk)["base"]
    with pytest.raises(ValueError, match="Unaligned"):
        targets(score, risk[::-1])


def test_train_only_choice_with_cross_boundary_rejection():
    rows = {
        (date(2021, 1, 1) + timedelta(days=10 * i)).isoformat(): {
            k: dict(partial=v) for k, v in zip(CANDIDATES, [0.07, 0.07, 0.03], strict=True)
        }
        | {"exit": "2022-12-27"}
        for i in range(48)
    }
    assert select(rows)["winner"] == "turnover"
    rows["2021-01-01"]["exit"] = "2023-01-02"
    with pytest.raises(ValueError, match="purged"):
        select(rows)


def test_net_gain_does_not_pass_with_worse_drawdown_or_market_adjusted_return():
    accounts = {
        y: {
            k: dict(reverse_matched=True, drawdown=0.1 - i * 0.01, **{"return": 0.01 + i * 0.02})
            for i, k in enumerate(ARMS)
        }
        for y in YEARS
    }
    paths = {
        y: {
            k: [
                dict(date=j, strategy=a["return"] if not j else 0.0, benchmark=0.0)
                for j in range(242)
            ]
            for k, a in annual.items()
        }
        for y, annual in accounts.items()
    }
    stats = {"predictive": True}
    assert compare(stats, accounts, paths)["adopt"]
    assert not compare({"predictive": False}, accounts, paths)["adopt"]
    accounts["2023"]["screened"]["drawdown"] = 0.11
    assert not compare(stats, accounts, paths)["adopt"]
    accounts["2023"]["screened"]["drawdown"] = 0.09
    paths["2023"]["screened"][0]["benchmark"] = 0.05
    assert not compare(stats, accounts, paths)["adopt"]
    accounts["2023"]["base"] = {"invalid": "unknown_close"}
    assert compare(stats, accounts, paths)["interval"] is None
