import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.baseline_robustness import (
    Q,
    decide,
    panel_stats,
    stratified,
    stress,
    summarize,
)
from scripts.study_baseline_robustness import verify
from scripts.study_w036_e import forecast_stats


def synthetic():
    rng = np.random.default_rng(62)
    n = 179
    cap = rng.uniform(1, 10, n)
    return pd.DataFrame(
        {
            "total": cap,
            "float": cap * rng.uniform(0.5, 1, n),
            "score": -cap + rng.normal(size=n),
            "outcome": -cap + rng.normal(size=n),
        }
    )


def test_size_attribution_uses_original_rank_scale():
    data = synthetic()
    stats = panel_stats(data)
    x = data[["score", "outcome"]].rank().values
    z = np.column_stack([np.ones(len(data)), data[["total", "float"]].rank()])
    residual = x - z @ np.linalg.lstsq(z, x, rcond=None)[0]
    assert stats["partial"] == pytest.approx(np.corrcoef(residual.T)[0, 1])
    assert stats["ic"] == pytest.approx(stats["size_component"] + stats["residual_component"])
    assert stats["size_component"] > 0.8
    assert stats["score_vs_total"] < -0.8
    with pytest.raises(ValueError):
        panel_stats(data.assign(score=data.total))


def test_matched_quintiles_conserve_each_size_band_and_ties():
    x = synthetic()
    x.score = x.score.round()
    for k in ("total", "float"):
        metrics, bands = stratified(x, k)
        assert sum(b["n"] for b in bands) == len(x)
        assert np.mean([metrics[g] for g in Q]) == pytest.approx(x.outcome.mean())
        assert metrics["spread"] < panel_stats(x)["spread"]
        rev, _ = stratified(x.iloc[::-1], k)
        for g in Q:
            assert rev[g] == pytest.approx(metrics[g])


def test_stress_uses_same_dates_not_independent_winners():
    dates = [f"2022-{m:02}-01" for m in range(1, 12)]
    data = pd.DataFrame(
        dict(day=dates, ic=np.arange(11), partial=1.0, spread=np.arange(11), lift=0.01)
    )
    orig = data.assign(ic=-data.ic)
    drops = stress({"all": data, "original": orig})
    top = drops.loc[drops.test == "top3"].set_index("scope")
    assert top.at["all", "removed"] == top.at["original", "removed"]
    assert top.at["original", "ic"] == -3.5
    assert len(drops) == 26
    with pytest.raises(ValueError):
        stress({"all": data, "original": orig.iloc[::-1]})


def test_frozen_forecast_guard():
    df = synthetic()
    predictions = df[["score"]].rename(columns={"score": "base"})
    ref = pd.Series(dict(n=len(df), **forecast_stats(predictions, df.outcome)))
    verify(predictions, df.outcome, ref)
    with pytest.raises(ValueError):
        verify(predictions * 2, df.outcome, ref)


def test_pass_requires_all_checks_and_monotonicity():
    full = pd.DataFrame(
        [
            dict(
                day=f"2022-{i + 1:02}-01",
                n=100,
                ic=0.10 + i / 1000,
                partial=0.09,
                residual_component=0.08,
                spread=0.04,
                lift=0.02,
                monotone=True,
                **dict(zip(Q, range(5), strict=True)),
            )
            for i in range(11)
        ]
    )
    summary = pd.DataFrame.from_dict(
        dict.fromkeys(
            ("all", "original", "expansion", "matched_total", "matched_float"), summarize(full)
        ),
        orient="index",
    )
    drops = stress({"all": full})
    assert decide(full, summary, drops)["passed"]
    bad = full.assign(q3=0.0)
    assert not summarize(bad)["increasing"]
    summary.loc["all", "increasing"] = False
    assert not decide(full, summary, drops)["passed"]
    summary.loc["all", "increasing"] = True
    summary.loc["expansion", "ic"] = -0.01
    assert not decide(full, summary, drops)["checks"]["pools"]
