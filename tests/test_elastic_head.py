import numpy as np
import pandas as pd
import pytest

from qtrade.backtest import elastic_head as metrics
from qtrade.strategies import research_elastic_head as head
from qtrade.strategies.research_regularization import top


def synthetic() -> tuple:
    rng = np.random.default_rng(10)
    samples, exits = {}, {}
    for month in range(1, 12):
        d = f"2022-{month:02}-01"
        x = pd.DataFrame(rng.normal(size=(30 + month, 11)), columns=head.FEATURES)
        y = 0.06 * x.gap + 0.05 * rng.normal(size=len(x))
        samples[d] = x, y
        exits[d] = d[:-2] + "26"
    return samples, exits


def test_calendar_and_equal_signal_weights():
    samples, exits = synthetic()
    x, _, _, mass = head.training_arrays(samples, exits)
    assert x.shape[1] == 11 and mass.sum() == pytest.approx(len(x))
    np.testing.assert_allclose(np.add.reduceat(mass, np.cumsum([0, *range(31, 41)])), len(x) / 11)
    d = min(exits)
    with pytest.raises(ValueError):
        head.training_arrays(samples, exits | {d: "2023-01-03"})
    f, y = samples[d]
    with pytest.raises(ValueError):
        head.training_arrays(samples | {d: (f.assign(unused=0), y)}, exits)


def test_synthetic_rankings_use_only_active_columns():
    pytest.importorskip("sklearn")
    samples, exits = synthetic()
    frozen = pd.Series(0.01, index=head.FEATURES)
    models = head.fit(samples, exits, frozen)
    x, _ = samples[min(exits)]
    f = head.score(x, models)
    np.testing.assert_allclose(f.elastic, x @ frozen)
    assert f.logistic.between(0, 1).all()
    assert f.logistic.corr(x.gap) > 0.7 and f["quantile"].corr(x.gap) > 0.7
    with pytest.raises(ValueError):
        head.score(x[x.columns[::-1]], models)


def test_top_quintile_midrank_boundary_and_frozen_picks():
    y = pd.Series(np.arange(100.0))
    assert head.winners(y).sum() == 20
    y.iloc[79] = y.iloc[80]
    assert head.winners(y).sum() == 19
    rng = np.random.default_rng(1)
    sizes = pd.DataFrame(rng.uniform(1, 100, size=(100, 2)), columns=["total", "float"])
    f = pd.DataFrame({m: y for m in head.MODELS})
    picks = {m: top(f[m]) for m in head.MODELS}
    report = metrics.evaluate(f, sizes, y, picks)
    assert (report.hits == 19).all()
    assert (report.precision == 0.95).all()
    with pytest.raises(ValueError):
        metrics.evaluate(f, sizes, y, picks | {"elastic": picks["elastic"][::-1]})


def test_two_frozen_challengers_and_outlier_gate():
    dates = [f"2024-{i:02}-01" for i in range(1, 12)]
    data = pd.DataFrame(
        [
            dict(
                model=m,
                signal=t,
                n=100,
                positive=20,
                pool=0.0,
                precision=0.25 if m != "elastic" else 0.2,
                gross=0.01 if m != "elastic" else 0.0,
            )
            for m in head.MODELS
            for t in dates
        ]
    )
    data.loc[data.model == "quantile", "gross"] = [1.0] + [-0.001] * 10
    out = metrics.comparisons(data, "2024")
    assert out["logistic"]["holm"] == 2 / 64
    assert out["logistic"]["passed"] and not out["quantile"]["passed"]
    with pytest.raises(ValueError):
        metrics.comparisons(data.iloc[1:], "2024")


def test_paired_capital_and_drawdown_constraint():
    dates = [f"2023-{i:02}-01" for i in range(1, 12)]
    base = pd.DataFrame(
        [
            dict(date=d[:-2] + "02", signal=d, leg="day", code="a", basis=100.0, net=1.0)
            for d in dates
        ]
    )
    other = base.assign(basis=200.0, net=3.0)
    pairs = metrics.paired_book(base, other)
    assert (pairs.matched == 0.5).all() and (pairs.raw == 2.0).all()
    a = dict(net=11.0, drawdown=0.10, sharpe=1.0) | {"return": 0.01}
    b = a | {"return": 0.03, "net": 33.0}
    assert metrics.economics(a, b, pairs)["passed"]
    assert not metrics.economics(a, b | {"drawdown": 0.11}, pairs)["passed"]
    one = metrics.paired_book(base, other.iloc[1:])
    assert one.matched.iloc[0] == 0
