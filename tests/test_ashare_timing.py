"""Synthetic clock, market risk and leakage tests; no archives or network."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest import ashare_timing as bt
from qtrade.strategies import research_ashare_timing as s
from scripts import study_ashare_timing as study


def test_correlation_and_signed_amount():
    rng = np.random.default_rng(11)
    changes = rng.normal(size=(25, 20))
    reference = np.corrcoef(changes)[np.triu_indices(len(changes), 1)].mean()
    assert s.average_correlation(np.vstack([changes, np.ones(20)])) == pytest.approx(reference)
    close = np.ones((25, 26))
    close[:, 1:] = np.exp(np.cumsum(rng.normal(size=(25, 25)) * 0.01, axis=1))
    close[:, -5:] = close[:, [-6]] * np.linspace(0.98, 0.9, 5)
    amount = np.ones((25, 25))
    amount[:, -5:] = 2
    state = s.market_state(close, np.zeros_like(amount), np.ones_like(amount), amount)
    assert state["selling"] == pytest.approx(2)
    assert state["weak_breadth"] == 1


def test_post_signal_prices_cannot_affect_state():
    names = [f"sh.{600000 + i}" for i in range(1000)]
    dates = pd.bdate_range("2024-01-02", periods=55).strftime("%Y-%m-%d").tolist()
    bars = np.ones((1000, len(dates), 9))
    bars[:, :, 3] = np.exp(np.random.default_rng(6).normal(scale=0.01, size=bars.shape[:2]))
    panel = SimpleNamespace(
        codes=names,
        dates=dates,
        bars=bars,
        cash=np.zeros(bars.shape[:2]),
        multiplier=np.ones(bars.shape[:2]),
        anomalies=np.zeros(bars.shape[:2], bool),
    )

    def read():
        return study.features(panel, dates[26], dates[47], np.asarray(names), set())[0]

    before = read()
    bars[:, 27:] = np.nan
    panel.cash[:, 27:] = 100
    panel.anomalies[:, 27:] = True
    assert read() == before


def test_development_only_cut_and_embargo():
    train = pd.DataFrame({k: np.arange(9.0) for k in s.FACTORS}).assign(exit="2023-12-27")
    trial = pd.DataFrame({k: [1.0, 7.0, 3.0] for k in s.FACTORS}).assign(
        signal=["2024-01-03", "2024-01-10", "2024-01-17"],
        entry="x",
        exit="x",
        scheduled=False,
        cohort=0,
    )
    a, t = s.stress_score(train, trial)
    trial.loc[2, list(s.FACTORS)] = 1e8
    trial["market"] = -1
    b, u = s.stress_score(train, trial)
    assert t == u and a.alarm.tolist() == [False, True, False]
    pd.testing.assert_frame_equal(a.iloc[:2], b.iloc[:2])
    with pytest.raises(ValueError, match="Purged"):
        s.stress_score(train.assign(exit="2024-01-03"), trial)


def test_forward_actions_mark_and_missing():
    bars = np.ones((100, 21, 9)) * 100
    cash = np.zeros((100, 21))
    mult = np.ones_like(cash)
    cash[:, 0] = 25
    bars[:, 2, 3] = 80
    mult[:, 3] = 2
    bars[:, 3:, 3] = 50
    bars[:, -1, 0] = 51
    cash[:, -1] = 1
    gross = np.full(100, 0.04)
    gross[0] = np.nan
    res = bt.market_outcome(bars, cash, mult, gross)
    assert res["drawdown"] == pytest.approx(0.20)
    assert res["market"] == pytest.approx(0.04)
    assert res["loss_fill"] == pytest.approx(0.0296)
    gross[1:3] = np.nan
    with pytest.raises(ValueError, match="Incomplete"):
        bt.market_outcome(bars, cash, mult, gross)


def test_aucs_and_calendar_blocks():
    score = np.array([1.0, 1.0, 2.0, 3.0])
    event = np.array([False, True, False, True])
    assert bt.auc(score, event) == pytest.approx(0.625)
    assert bt.auc(-score, event) == pytest.approx(0.375)
    assert np.isnan(bt.auc(score, ~np.ones(4, dtype=bool)))
    years = np.repeat([2024, 2025, 2026], [44, 44, 32])
    ix = bt.blocks(years, 4, draws=30)
    assert np.array_equal(ix, bt.blocks(years, 4, draws=30))
    assert (years[ix] == years).all()


def test_gate_requires_scheduled_support_and_disjoint_windows():
    rows = []
    for year, n in zip([2024, 2025, 2026], [44, 44, 32], strict=True):
        dates = pd.bdate_range(str(year) + "-01-02", periods=n * 5 + 21).strftime("%Y-%m-%d")
        for i in range(n):
            bad = bool(i // 4 % 2)
            y = -0.08 if bad else 0.03
            rows.append(
                dict(
                    signal=dates[i * 5],
                    entry=dates[i * 5 + 1],
                    exit=dates[i * 5 + 21],
                    scheduled=i % 4 == 0,
                    cohort=i % 4,
                    market=y,
                    drawdown=abs(y),
                    score=float(bad),
                    alarm=bad,
                    loss_fill=y,
                    flat_fill=y,
                    gain_fill=y,
                    **dict.fromkeys(s.FACTORS, float(bad)),
                )
            )
    frame = pd.DataFrame(rows)
    assert bt.evaluate(frame)[1]["passed"]
    frame.loc[frame.scheduled, "alarm"] = False
    assert not bt.evaluate(frame)[1]["passed"]
    frame.loc[0, "exit"] = frame.exit.iloc[1]
    with pytest.raises(ValueError, match="Overlapping"):
        bt.evaluate(frame)
