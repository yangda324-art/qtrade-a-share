"""Synthetic checks for the weak-response directional contrast."""

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.weak_direction import date_metrics, evaluate, summarize
from qtrade.strategies.research_weak_direction import BASE, formation


def mock_returns(x: pd.DataFrame) -> pd.Series:
    return pd.Series(np.random.default_rng(25).normal(0, 0.03, len(x)), index=x.index)


def panel():
    rng = np.random.default_rng(91)
    x = pd.DataFrame(rng.normal(size=(120, len(BASE))), columns=BASE)
    x["strong_move"] = False
    x["high_volume"] = x.index % 4 >= 2
    x["ret5"] = np.where(x.index % 2 == 0, 1, -1) * rng.uniform(0.001, 0.03, len(x))
    return x


def test_grouping_ties_and_whole_pool():
    x = panel()
    x.loc[:3, "ret5"] = [0, 1e-12, -1e-12, 0]
    x.loc[4:7, "strong_move"] = True
    a = formation(x)
    assert a["flat"] == 4 and a["flat_high"] == 2
    assert list(a["counts"].values()) == [28] * 4
    assert len(a["universe"]) == 120
    y = mock_returns(x)
    before = date_metrics(a, y)
    y.iloc[0] += 120
    after = date_metrics(a, y)
    assert after["pool"] == pytest.approx(before["pool"] + 1)
    assert after["partial"] == pytest.approx(before["partial"])
    assert after["difference"] == pytest.approx(before["difference"])


def test_reversal_cancels_and_extra_down_effect_survives():
    x = panel()
    a = formation(x)
    noise = np.tile(np.linspace(-0.001, 0.001, 30)[:, None], (1, 4)).ravel()
    y = (x.ret5 < 0) * 0.02 + x.high_volume * 0.01 + noise
    r = date_metrics(a, y)
    assert r["high_gap"] == pytest.approx(0.02)
    assert r["difference"] == pytest.approx(0, abs=1e-12)
    delta = date_metrics(a, y + 0.04 * (x.high_volume & (x.ret5 < 0)))
    assert delta["difference"] == pytest.approx(0.04)
    assert delta["down_effect"] - delta["up_effect"] == pytest.approx(0.04)
    z = (x.high_volume & (x.ret5 < 0)).astype(float)
    assert date_metrics(a, z)["partial"] == pytest.approx(1)
    assert date_metrics(a, -z)["expanded"] == pytest.approx(-1)


def test_thin_group_missing_group_and_unaligned_labels():
    x = panel()
    x.loc[(x.index % 4 == 3) & (x.index >= 16), "strong_move"] = True
    a = formation(x)
    assert not a["thick"]
    y = mock_returns(x)
    assert "expanded" not in date_metrics(a, y)
    with pytest.raises(ValueError, match="Degenerate"):
        date_metrics(a, x.vol)
    with pytest.raises(ValueError, match="Unaligned"):
        date_metrics(a, y[::-1])
    a["panel"]["data"][0][-1] += 1
    with pytest.raises(ValueError, match="changed"):
        date_metrics(a, y)
    x.loc[x.index % 4 == 3, "strong_move"] = True
    with pytest.raises(ValueError, match="coverage"):
        formation(x)


def test_reject_shifted_or_cross_year_horizons():
    days = pd.bdate_range("2022-12-20", periods=12).strftime("%Y-%m-%d").tolist()
    d = days[0]
    with pytest.raises(ValueError, match="horizon"):
        evaluate({d: {}}, {d: dict(entry=days[1], exit=days[-1])}, {d: days})
    with pytest.raises(ValueError, match="dates"):
        evaluate({d: {}}, {}, {d: days})


def test_gate_needs_increment_beyond_reversal_and_both_years():
    x = panel()
    row = date_metrics(formation(x), mock_returns(x))
    row.update(high_gap=0.02, difference=0.01, partial=0.04, expanded=0.03)
    thin = {k: v for k, v in row.items() if k != "expanded"}
    records = {
        f"{year}-{i:02}": row if i < m else thin
        for year, n, m in [(2021, 24, 21), (2022, 23, 16)]
        for i in range(n)
    }
    assert summarize(records)["passed"]
    for k in ("partial", "high_gap", "difference"):
        assert not summarize(
            {d: r if d.startswith("2021") else r | {k: -0.001} for d, r in records.items()}
        )["passed"]
    assert not summarize(
        {d: r | {"expanded": -0.01} if "expanded" in r else r for d, r in records.items()}
    )["passed"]
