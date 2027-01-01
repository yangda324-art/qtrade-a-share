"""Offline Phase 36 checks: timing, units, tangency and selection boundaries."""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from qtrade.data import research_cgb as cgb
from qtrade.strategies import research_sleeve_cal as cal
from scripts import study_g150_cal as study


def test_quotes_are_not_prices():
    def parse(*rows):
        return cgb.parse_curve(
            json.dumps(dict(flag="0", heList=rows)).encode(), 2020, date(2020, 12, 31)
        )

    row = {"workTime": "2020-01-06", "threeMonth": "2.48"}
    assert parse(row) == {date(2020, 1, 6): 0.0248}
    for bad in (
        row,
        row | {"workTime": "2021-01-01"},
        row | {"threeMonth": "NaN"},
        row | {"threeMonth": ""},
    ):
        with pytest.raises(ValueError):
            parse(row, bad)


def test_after_close_quotes_and_calendar_day_gaps():
    days = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"])
    q = pd.Series([0.02, 0.03, 0.01, 0.09], index=days)
    df = cal.benchmark(days, q)
    assert list(df.index) == list(days[2:])
    assert list(df.quote_date) == list(days[:2])
    np.testing.assert_allclose(df.rf, [0.02 * 3 / 365, 0.03 / 365])
    q.iloc[2:] = 0.005
    pd.testing.assert_frame_equal(df, cal.benchmark(days, q))
    with pytest.raises(ValueError):
        cal.benchmark(days, q.iloc[1:])
    with pytest.raises(ValueError):
        cal.benchmark(days, q.iloc[::-1])
    with pytest.raises(ValueError):
        cal.benchmark(days, pd.Series([0.01], index=pd.to_datetime(["2019-11-01"])))


@pytest.mark.parametrize("rate", [0, 0.01, 0.025])
def test_sharpe_envelope_and_tangent(rate):
    mu = np.array([0.1083, 0.044])
    cov = np.array([[0.022764, 0.008172], [0.008172, 0.012527]])
    out = cal.allocation(mu, cov, rate)
    tangent = out["points"]["tangent"]
    assert out["weights"]["msr"] == 0.8
    assert tangent["g150"] > (0.8 if not rate else 1)
    for k in ("equal", "inverse", "gmv", "mvo"):
        assert out["weights"][k] == pytest.approx(cal.allocation(mu, cov, 0)["weights"][k])
    for lo, hi, name in ((0.2, 0.8, "msr"), (0, 1, "long_only"), (-1, 3, "tangent")):
        g = np.linspace(lo, hi, 10001)
        w = np.column_stack([g, 1 - g])
        score = (w @ mu - rate) / np.sqrt((w @ cov * w).sum(axis=1))
        assert score.max() <= out["points"][name]["sharpe"] + 1e-12
    assert tangent["mean"] == pytest.approx(rate + tangent["vol"] * tangent["sharpe"])


def test_daily_excess_and_gate():
    net = pd.Series([0.002, -0.005, 0.01])
    rf = pd.Series([0.001, 0.0001, 0.0002])
    actual = cal.performance(net, rf)
    assert actual["sharpe"] == pytest.approx((net - rf).mean() / (net - rf).std() * np.sqrt(252))
    assert actual["matched_zero"] == pytest.approx(cal.performance(net, rf * 0)["sharpe"])
    with pytest.raises(ValueError):
        cal.performance(net, rf.iloc[::-1])
    with pytest.raises(ValueError):
        study.estimate({}, pd.date_range("2024-01-01", periods=970), pd.DataFrame())
    with pytest.raises(ValueError):
        study.compute(study.VAL, None)
