"""Hand-constructed timing, persistence and admission checks; no local market data."""

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.volume_duration import date_metrics, evaluate, summarize
from qtrade.strategies.research_volatility import remove_controls
from qtrade.strategies.research_volume_duration import FULL, events


def test_same_total_and_high_days_different_order():
    v = np.full((65, 3), 10.0)
    v[40:43] = 20
    v[51] = 30
    v[52:56] = np.array([[20, 20, 10, 10], [10, 20, 10, 20], [20, 20, 20, 20]]).T
    v[58:] = 200
    r = np.zeros_like(v)
    r[51] = 0.1
    r[52:56] = 0.02
    r[56] = -0.25
    x = events(r, v, ["a", "b", "c"])
    assert list(x.duration) == [3, 1, 5]
    assert list(x.high_days) == [2, 2, 4]
    assert list(x.age) == [13] * 3
    assert x.loc["a", "follow_volume"] == x.loc["b", "follow_volume"] == 0.75
    assert x.loc["a", "jump"] == 1.5
    np.testing.assert_allclose(x.follow_return, 1.02**4 - 1)
    np.testing.assert_allclose(x.initial_return, 0.1)
    pd.testing.assert_frame_equal(x, events(r, v * 2, ["a", "b", "c"]))


def test_last_complete_event_and_no_partial_followup():
    v = np.full((65, 2), 10.0)
    v[45:48] = 20
    v[60:, 0] = 21
    v[61:, 1] = 900
    x = events(np.zeros_like(v), v, ["a", "b"])
    assert list(x.index) == ["a"]
    assert x.loc["a", "age"] == 4
    assert x.loc["a", "duration"] == 5
    v[5, 1] = 0
    with pytest.raises(ValueError):
        events(np.zeros_like(v), v, ["a", "b"])


def test_continuous_high_or_no_crossing_not_a_new_burst():
    v = np.ones((65, 2))
    v[40:, 0] = 2
    assert events(np.zeros_like(v), v, ["a", "b"]).empty


def test_frozen_selection_and_controls():
    rng = np.random.default_rng(17)
    x = pd.DataFrame(rng.normal(size=(120, len(FULL))), columns=FULL)
    x["duration"] = np.tile([1, 2, 3, 4, 5], 24)
    x["high_days"] = np.maximum(x.duration - 1, rng.integers(0, 4, len(x)))
    x["score"] = remove_controls((-x.duration).rank(), x[list(FULL)].rank())
    item = dict(
        universe=list(x.index),
        panel=x.to_dict(orient="split"),
        target=x.score.nlargest(20).index.tolist(),
    )
    y = -x.duration / 100
    a, b = date_metrics(item, y), date_metrics(item, -y)
    assert a["target"] == b["target"]
    assert a["partial"] == pytest.approx(1)
    assert b["partial"] == pytest.approx(-1)
    assert a["gap"] == pytest.approx(0.03)
    with pytest.raises(ValueError, match="label"):
        date_metrics(item, y[::-1])
    with pytest.raises(ValueError, match="score|Score"):
        date_metrics(item | {"panel": x.assign(score=1).to_dict(orient="split")}, y)
    with pytest.raises(ValueError, match="horizon"):
        evaluate({"d": item}, {"d": {"entry": "d", "exit": "b"}}, {"d": ["d", "a", "b"]})


def test_gate_does_not_admit_one_strong_year():
    row = dict.fromkeys(
        (
            "raw_ic",
            "level",
            "partial",
            "retained",
            "short",
            "middle",
            "long",
            "gap",
            "pool",
            "event_mean",
            "ic",
            "top",
            "lift",
        ),
        0.02,
    )
    row.update(short_n=12, middle_n=13, long_n=14)
    records = {f"{y}-{i:02d}": row for y, n in [(2021, 24), (2022, 23)] for i in range(n)}
    assert summarize(records)["passed"]
    for key in ("partial", "ic", "lift", "gap"):
        changed = {t: r if t.startswith("2021") else r | {key: -0.001} for t, r in records.items()}
        assert not summarize(changed)["passed"]
