import itertools

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.core_screen import _quintiles, annual, evaluate, prune
from scripts.study_core_screen import styles


def test_pruning_uses_training_only_and_drops_hub():
    meta = pd.DataFrame(
        {"min_coverage": [1.0, 1.0, 1.0, 0.96], "size": [1, 4, 1, 4]}, index=list("abcd")
    )
    pairs = pd.DataFrame(
        [
            ("2021", a, b, 11, 0.8 if a == "a" or b == "d" and a == "c" else 0.3)
            for a, b in itertools.combinations(meta.index, 2)
        ],
        columns=["year", "a", "b", "periods", "mean_abs_rho"],
    )
    keep, removed = prune(meta, pairs)
    assert keep == ["b", "c"]
    assert [x["factor"] for x in removed] == ["a", "d"]
    with pytest.raises(ValueError):
        prune(meta, pairs.assign(year="2022"))
    with pytest.raises(ValueError):
        prune(meta, pairs.iloc[1:])


def test_fractional_ties_and_group_symmetry():
    scores = np.array([0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0])
    ret = np.arange(7.0)
    mean = _quintiles(scores, ret)
    assert mean[0] == pytest.approx(1.0)
    assert mean.mean() == pytest.approx(ret.mean())
    np.testing.assert_allclose(mean, _quintiles(scores[::-1], ret[::-1]))
    np.testing.assert_allclose(mean, _quintiles(-scores, ret)[::-1])


def test_partial_spearman_and_common_mask():
    rng = np.random.default_rng(21)
    z = pd.DataFrame(rng.normal(size=(100, 6)))
    y = z[0] + rng.normal(size=100)
    x = pd.DataFrame({"identical": z[0], "score": z[0] + y, "sparse": y})
    x.loc[:4, "score"] = np.nan
    x.loc[:5, "sparse"] = np.nan
    stats = evaluate(x, z, y)
    assert stats["identical"]["invalid"] == "style_overlap"
    assert stats["sparse"]["invalid"] == "coverage_or_ties"
    assert stats["score"]["n"] == 95
    design = np.column_stack([np.ones(95), z.iloc[5:].rank()])
    both = pd.concat([x.score, y], axis=1).iloc[5:].rank().to_numpy()
    resid = both - design @ np.linalg.lstsq(design, both, rcond=None)[0]
    assert stats["score"]["partial"] == pytest.approx(np.corrcoef(resid.T)[0, 1])
    with pytest.raises(ValueError):
        evaluate(x, z, y.iloc[::-1])


def _panels(year, names, sign):
    return {
        f"{year}-{t + 1:02}-01": {
            k: dict(
                n=100,
                partial=sign * (t + 1) * 0.01,
                remaining=0.4,
                raw=sign * 0.1,
                size_ic=sign * 0.08,
                groups=(sign * np.arange(5.0)).tolist(),
            )
            for k in names
        }
        for t in range(11)
    }


def test_direction_lock_no_backfill_and_multiple_testing():
    panels = _panels(2021, "abcdef", -1)
    train, locked = annual(panels)
    assert locked == dict.fromkeys("abcde", -1)
    assert train["a"]["adjusted_p"] == 2 / 64
    with pytest.raises(ValueError):
        annual(_panels(2022, "abcdef", -1), locked)
    results, _ = annual(_panels(2022, "abcde", -1), locked)
    assert results["a"]["adjusted_p"] == 5 / 64
    assert results["a"]["positive"] == 11
    assert results["b"]["q5"] > results["b"]["q1"]
    rev, _ = annual(_panels(2022, "abcde", 1), locked)
    assert not rev["a"]["passed"] and rev["a"]["adjusted_p"] == 1
    with pytest.raises(ValueError):
        annual(panels, locked)


def test_single_period_driven_factor_and_invalid_period():
    sample = _panels(2021, "ab", 1)
    for t in list(sample)[:10]:
        sample[t]["a"]["partial"] = -0.001
    sample["2021-11-01"]["a"]["partial"] = 0.8
    sample["2021-01-01"]["b"] = {"n": 10, "invalid": "coverage_or_ties"}
    rows, locked = annual(sample)
    assert not locked
    assert rows["a"]["partial"] > 0.03 and rows["a"]["without_best"] < 0
    assert rows["b"]["invalid_periods"] == 1


def test_no_unknown_shares_or_future_notice():
    d = pd.DataFrame(
        dict(Amount_Mean_20D=[20], Volatility_60D=[1], Price_Chg20D=[0.1], Price_Chg120D=[0.5])
    )
    share = dict(
        status="ok", total=100, **{"float": 50}, notice="2021-01-03", effective="2021-01-04"
    )
    assert styles(d, {0: share}, "2021-01-04").activity.iloc[0] == 0.4
    for item in ({"notice": "2021-01-04"}, {"effective": "2021-01-05"}, {"status": "unknown"}):
        with pytest.raises(ValueError):
            styles(d, {0: share | item}, "2021-01-04")
