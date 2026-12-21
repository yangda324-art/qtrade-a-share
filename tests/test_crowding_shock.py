"""Synthetic coverage, timing and interaction tests; no local market data."""

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.crowding_shock import (
    contrast,
    coverage,
    partial,
    period,
    sufficient,
    summarize,
)
from qtrade.strategies.research_crowding_shock import ADJUST, exposure, formation
from qtrade.strategies.research_leverage import CONTROLS


def _prior(n):
    x = pd.DataFrame(1.0, index=range(n), columns=CONTROLS)
    x["debt"] = np.arange(1, n + 1)
    x["sh"] = x.index % 2
    return x


def test_current_amount_changes_only_current_shock_not_prior_crowding():
    x = _prior(4)
    amt = np.full((61, 4), 100.0)
    r = np.full((21, 4), 0.01)
    r[-1] = [0, 0.04, 0.005, -0.02]

    def panel():
        return exposure(x, np.ones(4), amt, r)

    z = panel()
    assert np.allclose(z.shock, [0, 4, 0.5, 2])
    assert z.interaction.tolist() == pytest.approx([0, 0, 0, 0.375 * np.log(2)])
    amt[-1, 3] = 1000
    assert np.allclose(panel().crowd, z.crowd)
    assert panel().interaction.sum() == 0
    r[:-1, 1] = 0
    with pytest.raises(ValueError, match="baseline"):
        panel()


def test_late_snapshot_is_not_backfilled():
    dates = pd.bdate_range("2020-01-02", periods=241).strftime("%Y-%m-%d").tolist()
    x = _prior(3)
    x["amount60"] = 100
    x["signal_return"] = 0.01
    tape = {
        d: {
            0: dict(
                close=10 * 1.01**j,
                preclose=10 * 1.01 ** (j - 1),
                amount=100,
                volume=100,
                adjustflag="3",
            )
        }
        for j, d in enumerate(dates)
    }
    caps = {c: dict(notice=dates[0], effective=dates[0], listed=100) for c in x.index}
    caps[1]["notice"] = dates[-2]
    caps[2]["effective"] = dates[-1]
    panel, excluded = formation(dates, x, caps, tape, {})
    assert excluded == [1, 2] and list(panel.index) == [0]
    assert panel.burden_pre.iloc[0] == pytest.approx(1 / (100 * tape[dates[-2]][0]["close"]))


def test_four_cell_difference_removes_additive_effects():
    x = pd.DataFrame(dict(high=[0, 0, 1, 1, 1], hit=[0, 1, 0, 1, 1]))
    y = -0.03 * x.high - 0.05 * x.hit
    assert contrast(x, y)["gap"] == pytest.approx(0)
    y.iloc[-1] -= 0.02
    assert contrast(x, y)["gap"] == pytest.approx(-0.01)
    with pytest.raises(ValueError, match="Empty"):
        contrast(x.iloc[:3], y.iloc[:3])
    with pytest.raises(ValueError, match="misaligned"):
        contrast(x, y[::-1])


def test_partial_projection_and_missing_future_debt():
    rng = np.random.default_rng(42)
    x = _prior(84)
    x[CONTROLS] = rng.normal(size=(84, len(CONTROLS)))
    amt = rng.uniform(10, 100, size=(61, 84))
    r = rng.normal(size=(21, 84))
    x = exposure(x, rng.uniform(20, 80, size=84), amt, r)
    y = pd.Series(rng.normal(size=len(x)))
    a = np.column_stack([np.ones(len(x)), x[ADJUST].rank()])
    raw = np.column_stack([x.interaction.rank(), y.rank()])
    q, _ = np.linalg.qr(a)
    assert partial(x, y) == pytest.approx(np.corrcoef((raw - q @ (q.T @ raw)).T)[0, 1])
    debt = dict(enumerate(rng.uniform(1, 90, size=83)))
    item = period(x, y, debt, set(range(42)))
    assert item["debt"]["n"] == 83 and item["n"] == 84
    assert item["partial"] == period(x, y, None, set())["partial"]
    assert coverage(x)["ok"]


def test_gate_requires_both_years_and_coverage():
    rows = {}
    for j in range(48):
        t = f"{2021 + j // 24}-01-{j % 24 + 1:02d}"
        # 19 dates with 83 and 29 with 82 observations.
        good = dict(n=82 + int(j < 19), partial=0.1)

        def gap(v):
            return dict(base=0, crowd_only=0, shock_only=0, both=v, gap=v)

        rows[t] = dict(
            **good,
            raw=0.1,
            sub={},
            ok=True,
            thick=True,
            returns=gap(-0.01),
            loss=gap(0.02),
            debt=dict(**good, change=gap(0.1), frequency=gap(0.1)) if j < 47 else None,
        )
    assert summarize(rows)["passed"]
    for t, r in rows.items():
        if t.startswith("2022"):
            r["returns"]["gap"] = 0.01
    assert not summarize(rows)["passed"]
    for r in list(rows.values())[:9]:
        r["thick"] = False
    assert not sufficient(list(rows.values()))
