"""Only synthetic panels. The optional sklearn dependency is never required for trading."""

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.nonlinear_alpha import admitted_plans, diagnostics
from qtrade.strategies.research_nonlinear import ARMS, COLS, fit, quadratic, score
from qtrade.strategies.research_turnover import design
from scripts.study_nonlinear_alpha import gated_accounts


def raw_frame() -> pd.DataFrame:
    return pd.DataFrame(
        np.random.default_rng(129).normal(size=(160, 5)), columns=[*COLS, "total", "listed"]
    )


def test_quadratic_uses_complete_centered_basis():
    x = design(raw_frame())
    q = quadratic(x)
    assert list(q) == [*COLS, "RR", "RT", "RV", "TT", "TV", "VV"]
    np.testing.assert_allclose(q.mean(), 0, atol=1e-12)
    np.testing.assert_allclose(q.std(ddof=0), 1)
    rt = x["R"] * x["T"]
    np.testing.assert_allclose(q["RT"], (rt - rt.mean()) / rt.std(ddof=0))


def test_pairing_rejects_unmatured_data_and_both_models_learn_curvature():
    pytest.importorskip("sklearn")
    raw = raw_frame()
    y = -(design(raw)["R"] ** 2)
    dates = pd.date_range("2021-01-04", periods=48, freq="14D")
    samples = {str(d.date()): (str((d + pd.Timedelta(days=10)).date()), raw, y) for d in dates}
    with pytest.raises(ValueError, match="matured"):
        fit(samples | {max(samples): ("2023-01-03", raw, y)})
    models, ev = fit(samples)
    assert ev["observations"] == 48 * len(y)
    assert ev["alpha"] == pytest.approx(4.8)
    assert models["forest"].n_jobs == 1 and models["forest"].max_depth == 3
    forecasts = score(models, raw)
    reverse = score(models, raw.iloc[::-1])
    for k in ARMS:
        np.testing.assert_allclose(forecasts[k], reverse[k].reindex(y.index), atol=1e-10)
        for cap in ("total", "listed"):
            assert abs(forecasts[k].corr(raw[cap].rank())) < 1e-10
    for k in ("ridge", "forest"):
        assert forecasts[k].corr(y) > 0.9


def make_pairs() -> dict:
    def arm(ic, top):
        return dict(ic=ic, top=top, lift=top - 0.002, spread=0.0, quintiles=[0.0] * 5)

    return {
        year: {
            str(d.date()): dict(
                eligible=160,
                pool=0.002,
                base=arm(0.04, 0.001),
                ridge=arm(0.06, 0.004),
                forest=arm(0.07, 0.0015),
            )
            for d in pd.bdate_range(year + "-01-02", periods=23)
        }
        for year in ("2023", "2024")
    }


def test_only_individually_admitted_candidates_can_replay():
    records = make_pairs()
    stats = diagnostics(records)
    assert stats["comparisons"]["ridge"]["passed"]
    assert not stats["comparisons"]["forest"]["checks"]["beats_pool"]
    plans = admitted_plans(stats, {y: {k: {} for k in ARMS} for y in records})
    assert all(set(p) == {"base", "ridge"} for p in plans.values())
    records["2024"].popitem()
    with pytest.raises(ValueError, match="23 paired"):
        diagnostics(records)


def test_failure_in_one_year_blocks_replay(tmp_path):
    records = make_pairs()
    for row in records["2024"].values():
        row["ridge"]["ic"] = 0.039
    stats = diagnostics(records)
    assert not stats["comparisons"]["ridge"]["checks"]["positive_each"]
    out = tmp_path / "nonlinear"
    assert not gated_accounts(out, stats, {}, (), [])["replayed"]
    assert not out.exists()
