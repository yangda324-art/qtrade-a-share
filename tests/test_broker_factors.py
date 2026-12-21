"""Checks with synthetic prices only."""

import numpy as np
import pandas as pd
import pytest

from qtrade.strategies.research_broker_factors import components, signed_scores
from scripts.study_broker_factors import basket, performance, rights_exposed


def sample():
    close = np.arange(10.0, 34.0)
    upper = np.ones(24)
    upper[-1] = 2.0
    bars = np.stack([close, close + upper, close - 1, close], axis=1)
    returns = close / (close - 1) - 1
    return bars[:, None], returns[:, None]


def test_shadows_include_current_and_contrast_five_days():
    bars, r = sample()
    amp, upper, lower = components(bars, r)[0]
    ranges = bars[:, 0, 1] / bars[:, 0, 2] - 1
    assert amp == pytest.approx(ranges[-5:].mean() - ranges[4:9].mean())
    assert upper == pytest.approx(np.std([1] * 19 + [2 / 1.2], ddof=1))
    assert lower == pytest.approx(1)
    # The William lower line uses close, not the lower candle body.
    bars[-1, 0, 0] -= 0.75
    assert components(bars, r)[0, 2] == pytest.approx(1)


def test_split_changes_raw_units_not_signal():
    bars, r = sample()
    normal = components(bars, r)
    bars[15:] /= 2
    np.testing.assert_allclose(components(bars, r), normal, atol=1e-12)


def test_undefined_and_corrupt_bars():
    bars, r = sample()
    bars[:5, 0, 1] = bars[:5, 0, 3]
    assert np.isnan(components(bars, r)[0, 1])
    bars[5, 0, 1] = 0
    with pytest.raises(ValueError, match="OHLC"):
        components(bars, r)


def test_direction_and_log_size_neutrality():
    x = np.linspace(1, 4, 25)
    raw = pd.DataFrame(dict(total=np.exp(x), upper=x**2, lower=np.cos(x), amplitude=x))
    raw.loc[0, "upper"] = np.nan
    scores = signed_scores(raw)
    assert 0 not in scores.index
    assert scores.amplitude.idxmax() == 1
    assert scores.upper.idxmax() == 1
    assert abs(scores.ubl.corr(np.log(raw.total))) < 1e-10
    assert abs(scores.ubl.mean()) < 1e-10


def test_basket_reuses_only_known_list_and_exits():
    frame = pd.DataFrame({"upper": [0] * 21}, index=range(20, -1, -1))
    other = pd.DataFrame({"upper": range(21)})
    dates = ["a", "b", "c", "d", "e"]
    picks = basket(dates, {"a": frame, "c": other}, "upper")
    assert picks["a"] == picks["b"] == list(range(20))
    assert picks["c"] == picks["d"] == list(range(20, 0, -1))
    assert picks["e"] == []


def test_paid_rights_gate_checks_actual_registration_holdings():
    fill = dict(kind="fill", code="sh.601236", quantity=100, date="2021-07-26", side="buy")
    assert rights_exposed([fill])
    assert not rights_exposed([fill, fill | {"side": "sell"}])
    assert not rights_exposed([fill | {"date": "2021-08-05"}])


def test_performance_includes_initial_loss_and_compounds():
    stats = performance([-0.2, 0.25])
    assert stats["drawdown"] == pytest.approx(0.2)
    assert stats["cumulative"] == pytest.approx(0)
