"""Synthetic checks for date-level market risk inference."""

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.market_concentration import (
    block_indices,
    correlations,
    gates,
    risk_label,
    sufficient,
    windows,
)
from qtrade.strategies.research_market_concentration import concentration, formation


def test_amount_scale_and_concentration_are_distinct():
    amounts = np.ones((25, 4))
    amounts[-5:] *= 8
    same = concentration(amounts)
    assert same["signal"] == pytest.approx(0)
    assert same["activity"] == pytest.approx(np.log(8))
    amounts[-5:] = [5, 1, 1, 1]
    spread = concentration(amounts)
    assert spread["recent"] == pytest.approx(28 / 64)
    assert spread["signal"] == pytest.approx(np.log((28 / 64) / 0.25))
    amounts[-1, 0] = 0
    with pytest.raises(ValueError):
        concentration(amounts)


def test_match_both_periods_ignore_future_and_drop_recent_largest():
    days = pd.bdate_range("2021-01-04", periods=26).strftime("%Y-%m-%d").tolist()
    names = [f"c{i:03}" for i in range(200)]
    market = {d: 1000 + i for i, d in enumerate(days)}
    tape = {
        d: {
            c: dict(
                session_date=d,
                vendor_code=c,
                adjustflag="3",
                amount=1.0,
                vendor_trade_status="1",
                observed_activity_blocked=False,
            )
            for c in names
        }
        for d in days
    }
    tape[days[2]][names[0]]["observed_activity_blocked"] = True
    tape[days[24]][names[0]]["amount"] = 1e10
    tape[days[22]][names[4]]["amount"] = 50.0

    def build():
        return formation(days[:25], tape, market, names, set(names[:100]))

    r = build()
    assert r["excluded"] == [names[0]] and r["largest"] == names[4]
    assert r["arms"]["full"]["n"] == 199
    assert r["arms"]["full"]["signal"] > 0
    assert r["arms"]["without_largest"]["signal"] == pytest.approx(0)
    del tape[days[-1]]
    market[days[-1]] = 0
    assert build() == r


def test_non_overlapping_yearly_schedule():
    calendar = [
        str(d.date()) for y in [2021, 2022] for d in pd.bdate_range(f"{y}-01-01", periods=242)
    ]
    calendar[-1] = "2022-12-30"
    schedule = windows(calendar)
    moves = set()
    for t, w in schedule.items():
        assert calendar.index(w[0]) == calendar.index(t) + 1 and w[-1][:4] == t[:4]
        assert moves.isdisjoint(w[1:])
        moves.update(w[1:])
    assert len(moves) == 480
    with pytest.raises(ValueError):
        windows([*calendar, "2023-01-03"])


def test_downside_not_net_loss_or_drawdown():
    prices = 100 * np.cumprod([1, 0.97, 1.05, 0.96, 1.02, 1.04])
    s = risk_label(prices)
    assert s["risk"] == pytest.approx(0.05)
    assert s["drawdown"] == pytest.approx(0.04)
    assert s["change"] > 0
    assert risk_label(np.arange(1, 7))["risk"] == 0


def test_rank_controls_and_stratified_blocks():
    rng = np.random.default_rng(8)
    a = rng.normal(size=(96, 9))
    a[:, -1] = np.repeat([2021, 2022], 48)
    a[:, 7] = np.round(a[:, 7])
    idx = block_indices(100)
    assert np.array_equal(idx, block_indices(100))
    assert (idx[:, :48] < 48).all() and (idx[:, 48:] >= 48).all()
    assert (np.diff(idx.reshape(-1, 4), axis=1) % 48 == 1).all()
    b = a[idx[1]]
    r = pd.DataFrame(b).rank().to_numpy()
    q, _ = np.linalg.qr(np.column_stack([np.ones(len(b)), r[:, 2:]]))
    z = r[:, :2] - q @ (q.T @ r[:, :2])
    assert correlations(b)[1] == pytest.approx(np.corrcoef(z.T)[0, 1])


def test_coverage_and_one_failing_year_block_advancement():
    signals = {
        f"{year}-{j:02}": dict(arms={"full": dict(signal=1 if j < 12 else -1)})
        for year in [2021, 2022]
        for j in range(48)
    }
    assert sufficient(signals)
    signals["2021-01"]["arms"]["full"]["signal"] = 0
    assert not sufficient(signals)
    overall = dict(partial=0.2)
    annual = {"2021": dict(partial=0.1, gap=0.01), "2022": dict(partial=0.3, gap=0.02)}
    ci = dict(partial=[0.01, 0.3])
    assert all(gates(overall, annual, ci).values())
    annual["2021"]["gap"] = -0.001
    assert not all(gates(overall, annual, ci).values())
