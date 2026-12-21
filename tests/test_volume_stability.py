"""Small synthetic panels for the development-only volume stability study."""

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.volume_stability import date_metrics, summarize, windows
from qtrade.strategies.research_volume_stability import (
    CONTROLS,
    formation,
    residual_score,
    stability,
)


def test_relative_not_absolute_volume():
    v = np.arange(1.0, 21)
    scores = stability(np.column_stack((v, v * 9, np.ones(20))))
    np.testing.assert_allclose(scores, [-np.sqrt(35) / 10.5] * 2 + [0])
    for bad in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError):
            stability(np.r_[v[1:], bad][:, None])
    with pytest.raises(ValueError):
        stability(v[1:, None])


def test_split_is_not_a_volume_shock_and_future_is_ignored():
    rng = np.random.default_rng(411)
    days = pd.bdate_range("2020-08-01", periods=241).strftime("%Y-%m-%d").tolist()
    market = dict(zip(days, 100 + rng.normal(size=len(days)), strict=True))
    tape = {d: {} for d in days}
    caps = {}
    for i in range(45):
        c = str(i)
        prices = np.r_[50, 50 * np.cumprod(1 + rng.normal(0, 0.01, len(days)))]
        volumes = rng.integers(1000, 30000, len(days))
        for j, d in enumerate(days):
            volume = volumes[j] if i else 100 * (1 + int(j >= 231))
            tape[d][c] = dict(
                vendor_code=c,
                session_date=d,
                close=prices[j + 1],
                preclose=prices[j],
                volume=volume,
                amount=prices[j + 1] * volume,
                adjustflag="3",
                vendor_trade_status="1",
                vendor_is_st="0",
                observed_activity_blocked=False,
            )
        caps[c] = dict(
            notice=days[0],
            effective=days[1],
            shares=100000,
            listed=50000,
            status="ok",
            total=rng.uniform(2, 4),
            float=rng.uniform(1, 2),
        )
    for d in days[-10:]:
        tape[d]["0"]["close"] /= 2
        tape[d]["0"]["preclose"] /= 2
        tape[d]["0"]["amount"] /= 2
    event = dict(share_multiplier=2, announcement_date=days[229], cash_per_share_before_tax=0)
    actions = {("0", days[231]): event}
    x = formation(days, tape, actions, market, caps)
    assert x.loc["0", "stability"] == 0
    tape["2022-01-04"] = {"0": {"volume": -1}}
    actions["0", "2022-01-04"] = dict(share_multiplier=50)
    pd.testing.assert_frame_equal(x, formation(days, tape, actions, market, caps))
    caps["0"]["notice"] = days[-1]
    with pytest.raises(ValueError, match="capital"):
        formation(days, tape, actions, market, caps)


def test_partial_is_two_sided_and_selection_does_not_see_labels():
    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.normal(size=(100, len(CONTROLS))), columns=CONTROLS)
    x["stability"] = x.vol + rng.normal(size=len(x))
    x["score"] = residual_score(x)
    y = x.stability.copy()
    original = set(x.index[:50])
    a = date_metrics(x, y, original)
    b = date_metrics(x, -y, original)
    assert a["partial"] == pytest.approx(1)
    assert b["partial"] == pytest.approx(-1)
    assert a["target"] == b["target"]
    assert not np.isclose(a["ic"], 1)
    with pytest.raises(ValueError, match="Unaligned"):
        date_metrics(x, y[::-1], original)
    with pytest.raises(ValueError, match="Unaligned"):
        date_metrics(x.assign(score=y), y, original)


def test_windows_reject_outside_development_and_overlap():
    days = pd.bdate_range("2020-01-01", "2022-12-30").strftime("%Y-%m-%d").tolist()
    with pytest.raises(ValueError, match="boundary"):
        windows(days + ["2023-01-03"], {})
    with pytest.raises(ValueError, match="Overlapping"):
        windows(days, {days[-30]: {}, days[-21]: {}})
    with pytest.raises(ValueError, match="incomplete"):
        windows(days, {days[-11]: {}})


def test_gate_requires_both_years_and_equal_year_weights():
    def row(value: float) -> dict:
        return dict(
            raw_ic=0.02,
            ic=0.02,
            partial=value,
            retained=0.7,
            pool=0,
            top=0.01,
            lift=0.01,
            spread=0.02,
            quintiles=[0.01] * 5,
            original=0,
            expansion=0,
            overlap=dict.fromkeys(CONTROLS, 0.1),
            flags={},
            actions=0,
        )

    records = {f"2021-{i}": row(0.04) for i in range(24)}
    records.update({f"2022-{i}": row(0.02) for i in range(23)})
    result = summarize(records)
    assert result["passed"]
    assert result["pooled"]["partial"] == pytest.approx(0.03)
    for key in ("partial", "lift", "ic"):
        neg = {d: r if d.startswith("2021") else r | {key: -0.001} for d, r in records.items()}
        assert not summarize(neg)["passed"]
    records.pop("2021-0")
    with pytest.raises(ValueError, match="47"):
        summarize(records)
