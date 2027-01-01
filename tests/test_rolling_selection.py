"""Small synthetic inputs only; do not open any local market data."""

import numpy as np
import pandas as pd
import pytest

from scripts import roll_development_selection as roll


def test_inner_quarters_exclude_overlapping_labels_and_future():
    dates = pd.bdate_range("2022-01-03", periods=540)
    frame = pd.DataFrame(
        {"signal": dates[:500:5].strftime("%Y-%m-%d"), "exit": dates[21:521:5].strftime("%Y-%m-%d")}
    )
    for q, n in [("2023-01-01", 3), ("2023-04-01", 4), ("2023-10-01", 4)]:
        stop = int((frame.exit < q).sum())
        inner = roll.inner(frame, stop)
        assert len(inner) == n
        for train, val in inner:
            assert max(train) < min(val) and max(val) < stop
            assert frame.exit.iloc[train].max() < frame.signal.iloc[val].min()
            assert frame.exit.iloc[val].max() < q
            assert not set(range(min(val) - 4, min(val))).intersection(train)
    with pytest.raises(ValueError, match="Outside development"):
        roll.inner(frame.assign(exit="2025-01-01"), 45)


def test_selection_invariant_to_future_outcomes_and_unrelated_pairs():
    folds = [(np.arange(j - 4), np.arange(j, j + 8)) for j in (12, 24, 36)]
    names = pd.DataFrame(dict(factor=["A", "B", "C"]))
    sim = np.array([[1, 0.92, 0.30], [0.92, 1, 0.10], [0.30, 0.10, 1.0]])
    cluster = sim, np.ones(3), *roll.base.stats.groups(sim, np.ones(3, dtype=bool))
    n = 55
    r = np.random.default_rng(23)
    m = {
        k: r.normal(0.05, 0.018, size=(n, 3))
        for k in ["raw", "ind", "top", "bottom", "high", "low"]
    }
    m.update(good=np.ones((n, 3), bool), coverage=np.ones((n, 3)), rho=np.full((n, 3), 0.92))
    m["low"] -= 0.01
    m["ind"][:, 2] *= -1
    m["low"][:, 2] += 0.03
    pairs = np.array([1, 2, 5])
    info, extra = roll.select(m, pairs, names, folds, cluster)
    assert set(roll.admitted(info).index) >= {"C"}
    assert len(extra) == 2
    for v in m.values():
        v[44:] = 0
    m["rho"][:, 1:] = 0.01
    after, peers = roll.select(m, pairs, names, folds, cluster)
    pd.testing.assert_frame_equal(info, after)
    pd.testing.assert_frame_equal(extra, peers)
    with pytest.raises(ValueError, match="Missing conditional"):
        roll.select(m, pairs[1:], names, folds, cluster)


def test_signed_comparison_and_alternative_do_not_inflate_overlap():
    fixed = pd.Series({"A": 1, "B": -1, "C": 1})
    rolling = pd.Series({"B": -1, "C": -1, "D": 1})
    sim = pd.DataFrame(np.eye(4), index=list("ABCD"), columns=list("ABCD"))
    sim.loc["A", "D"] = 0.90
    counts, alt = roll.compare(rolling, fixed, sim)
    assert counts == dict(
        selected=3,
        shared=2,
        same_direction=1,
        opposite=1,
        only_rolling=1,
        only_fixed=1,
        similar_alternative=1,
        jaccard=0.5,
    )
    assert alt == [dict(fixed="A", rolling="D", similarity=0.9)]
    ic = np.array([[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]])
    np.testing.assert_allclose(roll.forward(ic, list("ABCD"), rolling, np.array([1])), [-10 / 3])
