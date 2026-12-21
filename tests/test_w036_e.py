import numpy as np
import pandas as pd
import pytest

from qtrade.strategies.research_w036_e import design, positions, price_terms, quadrants
from scripts.study_w036_e import (
    fit,
    forecast_stats,
    group_stats,
    interaction_ic,
    predict,
    summarize,
)


def test_four_states_ties_and_difference_in_differences():
    o = pd.Series(np.repeat([12.0, 12, 8, 8, 10, 8], 5))
    c = pd.Series(np.repeat([13.0, 11, 9, 7, 11, 8], 5))
    m = pd.Series(10.0, index=c.index)
    price = price_terms(o, c, m)
    assert list(quadrants(price)[::5]) == [
        "above_up",
        "above_down",
        "below_up",
        "below_down",
        "tie",
        "tie",
    ]
    assert list(price.raw[::5]) == [2, -2, -2, 2, 0, 0]
    scaled = price_terms(o * 3, c * 3, m * 3)
    np.testing.assert_allclose(scaled.percent, price.percent)
    np.testing.assert_allclose(scaled.raw, price.raw * 9)
    y = pd.Series(np.repeat([0.1, 0.07, 0.05, 0.02, 0, 0], 5))
    s = group_stats(price, y)
    assert s["eligible"] and s["tie"] == 10 and s["contrast"] == pytest.approx(0)
    assert not group_stats(price.iloc[1:], y.iloc[1:])["eligible"]
    y.iloc[15:20] += 0.03
    assert group_stats(price, y)["contrast"] == pytest.approx(0.03)


def test_previous_average_does_not_use_current_close_and_future_bar():
    days = [f"x{i:03d}" for i in range(241)]
    tape = {
        d: {"s": dict(close=10.0, open=10.0, preclose=10.0, volume=100, adjustflag="3")}
        for d in days
    }
    tape[days[-1]]["s"].update(close=14.0, open=11.0)
    tape["x241"] = {"s": {"close": float("nan")}}
    cur, prev = positions(days, pd.Index(["s"]), tape, {})
    assert cur.gap.iloc[0] == pytest.approx(0.98)
    assert prev.gap.iloc[0] == pytest.approx(1)
    assert cur.body.iloc[0] == prev.body.iloc[0] == 3.0
    assert cur.raw.iloc[0] == pytest.approx(2.94)


def make_design(seed):
    rng = np.random.default_rng(seed)
    o = pd.Series(rng.uniform(5, 60, 180))
    c = o * rng.uniform(0.93, 1.07, len(o))
    ma = o * rng.uniform(0.8, 1.2, len(o))
    parts = pd.DataFrame(rng.normal(size=(len(o), 5)), columns=list("ABCDE"))
    controls = pd.DataFrame(rng.normal(size=(len(o), 6)), columns=list("abcdef"))
    return design(price_terms(o, c, ma), controls, parts)


def test_partial_ic_and_rank_deficiency():
    x = make_design(5)
    assert interaction_ic(x, x.raw)["raw"] == pytest.approx(1)
    with pytest.raises(ValueError):
        interaction_ic(x.assign(raw=x.gap), x.percent)
    with pytest.raises(ValueError):
        interaction_ic(x, x.raw[::-1])


def test_training_and_replication_separate():
    train = {}
    for month in range(1, 12):
        x = make_design(month)
        train[f"2021-{month:02d}-01"] = (x, x.percent)
    models = fit(train)
    assert "raw" not in models["base"] and "percent" not in models["base"]
    assert "percent" not in models["raw"]
    test = make_design(23)
    predictions = predict(test, models)
    stats = forecast_stats(predictions, test.percent)
    assert stats["percent_ic"] == pytest.approx(1)
    assert stats["percent_mse"] < 1e-12
    assert stats["base_mse"] > 0.01
    with pytest.raises(ValueError):
        fit({day.replace("2021", "2022"): value for day, value in train.items()})


def test_yearly_multiplicity_and_prior_ma_guard():
    dates = pd.DataFrame(
        [
            dict(
                day=f"2021-{m:02d}-01", raw=0.06, percent=0.05, raw_prior=0.05, percent_prior=-0.01
            )
            for m in range(1, 12)
        ]
    )
    stats = summarize(dates)
    assert stats.at["raw", "holm"] == pytest.approx(2 / 64)
    assert stats.at["raw", "passed"] and not stats.at["percent", "passed"]
    with pytest.raises(ValueError):
        summarize(dates.iloc[:-1])
