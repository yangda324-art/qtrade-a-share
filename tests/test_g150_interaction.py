"""Synthetic offline checks for price and volume decomposition."""

import csv
from decimal import Decimal as D
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qtrade.data.research_differential_rights import check_notice
from qtrade.strategies import research_g150_interaction as m


def test_residual_matches_industry_dummies():
    rng = np.random.default_rng(24)
    y, log_m, cap = rng.normal(size=(3, 100))
    groups = np.arange(100) % 8
    controls = np.column_stack([log_m, cap, np.eye(8)[groups]])
    resid = m.residual(y, log_m, cap, groups)
    np.testing.assert_allclose(controls.T @ resid, 0, atol=1e-10)


def test_window_excludes_today_and_accounts_for_rights():
    rng = np.random.default_rng(24)
    bars = rng.uniform(1, 2, (100, 21, 9))
    bars[:, :, 7] = 1
    bars[0, :-1, 6] = 10
    bars[0, -1, 6] = 30
    bars[0, -2, 3] = 12
    bars[0, -1, 3] = 5
    shares = np.ones(100)
    shares[0] = 2
    cash = np.zeros(100)
    cash[0] = 2
    x, ratio, r = m.features(bars, cash, shares, np.arange(1, 101), np.arange(100) % 4)
    assert ratio[0] == 3
    assert r[0] == 0
    np.testing.assert_allclose(x[:, 5], m.standard(x[:, 2] * x[:, 4]))
    np.testing.assert_allclose(x.mean(axis=0), 0, atol=1e-10)
    assert x[0, 2] < 0
    bars[5, 0, 6] = 0
    with pytest.raises(ValueError):
        m.features(bars, cash, shares, np.arange(1, 101), np.arange(100) % 4)


def test_date_balanced_ridge_matches_explicit_design():
    rng = np.random.default_rng(24)
    data = [rng.normal(size=(n, 7)) for n in (100, 350)]
    grams = np.stack([t.T @ t / len(t) for t in data])
    model = m.fit(grams)
    full = np.vstack([t / np.sqrt(2 * len(t)) for t in data])
    for key, k in [("main", 5), ("cross", 6)]:
        fit = np.linalg.lstsq(
            np.vstack([full[:, :k], np.sqrt(0.1) * np.eye(k)]),
            np.r_[full[:, -1], np.zeros(k)],
            rcond=None,
        )[0]
        np.testing.assert_allclose(model[key], fit)
    x = data[0][:, :6]
    scores = m.predict(x, model)
    x[:, 5] *= -1
    np.testing.assert_allclose(m.predict(x, model)[:, :5], scores[:, :5])


@pytest.mark.parametrize("source", ["synthetic", "archive"])
def test_transfer_quote_is_not_shareholder_entitlement(source):
    if source == "archive":
        folder = Path(__file__).resolve().parents[1] / "research" / "ashare_g150_interaction_v1"
        path = folder / "notice.csv"
        if not path.is_file():
            pytest.skip("Local transfer notice not included in public checkout")
        with path.open(encoding="utf-8") as f:
            (row,) = csv.DictReader(f)
    else:
        row = dict(
            notice="2026-05-21",
            record="2026-05-26",
            ex="2026-05-27",
            listing="2026-05-27",
            total="48000",
            participating="47000",
            cash="0",
            ref_cash="0",
            transfer="0.48",
            ref_transfer="0.47",
        )
    terms = dict(
        record="2026-05-26", notice="2026-05-21", cash=D(0), cap=D("0.48"), bonus=D(0), rows=1
    )
    args = (terms, D("42.31"), D("28.78"), "2026-05-26")
    proof = check_notice(row, *args)
    assert D(proof["quoted_formula"]).quantize(D(".01")) == D("28.78")
    assert row["listing"] == row["ex"] == "2026-05-27"
    with pytest.raises(ValueError):
        check_notice(dict(row, ref_transfer="0.48"), *args)
    with pytest.raises(ValueError):
        check_notice(dict(row, transfer="0.47"), *args)


def test_block_resampling_keeps_years_separate():
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    from scripts.evaluate_g150_interaction import interval

    frame = pd.DataFrame(
        {"delta": [-1.0] * 4 + [2.0] * 8},
        index=[f"2024-{i}" for i in range(4)] + [f"2025-{i}" for i in range(8)],
    )
    assert interval(frame, 4) == [1.0, 1.0]
    with pytest.raises(ValueError):
        interval(frame, 8)


def test_interaction_requires_increment_and_both_controls():
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    from scripts.report_g150_interaction import verdict

    frame = pd.DataFrame(
        [
            dict(
                model=k,
                year=y,
                drawdown=0.1,
                independent=0.0,
                exposure=0.6,
                sharpe=1 + (k == "cross"),
                **{"return": 0.2 if k == "cross" else 0.1},
            )
            for k in ("main", "G150", "cross")
            for y in ("2024", "2025", "2026")
        ]
    )
    assert verdict(frame, True)["replace"]
    assert not verdict(frame, False)["replace"]
    assert not verdict(frame.iloc[:-1], True)["replace"]
    frame.loc[frame.model == "G150", "drawdown"] = 0.05
    assert not verdict(frame, True)["replace"]


def test_verify_includes_initial_loss_and_rejects_duplicates():
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    from scripts.verify_g150_interaction import check_paths

    daily = pd.DataFrame(
        dict(
            year="2024",
            model="G150",
            date=["2024-01-03", "2024-01-04"],
            nav=[3150000, 3465000],
            drawdown=[-0.1, -0.01],
            cumulative=[-0.1, -0.01],
            exposure=0.6,
        )
    )
    annual = pd.DataFrame(
        [
            {
                "year": "2024",
                "model": "G150",
                "return": -0.01,
                "drawdown": 0.1,
                "exposure": 0.6,
                "sharpe": 0.0,
                "annual_vol": 0.1 * np.sqrt(504),
            }
        ]
    )
    check_paths(annual, daily)
    with pytest.raises(ValueError):
        check_paths(pd.concat([annual, annual]), daily)
    with pytest.raises(ValueError):
        check_paths(annual, daily.iloc[::-1])
    with pytest.raises(AssertionError):
        check_paths(annual, daily.assign(drawdown=0))


def test_timing_diagnostic_keeps_original_anchor():
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    from scripts.verify_g150_interaction import timing_diagnostic

    offset = np.arange(120) % 4
    rows = pd.DataFrame(
        dict(
            factor="G150",
            signal=pd.date_range("2024-01-01", periods=120).strftime("%Y-%m-%d"),
            top20=offset / 100,
            observed=20,
            scheduled=offset == 0,
        )
    )
    means = timing_diagnostic(rows.iloc[::-1])
    assert means.columns.tolist() == [0, 5, 10, 15]
    np.testing.assert_allclose(means.loc["G150"], [0, 0.01, 0.02, 0.03])
    with pytest.raises(ValueError):
        timing_diagnostic(rows.assign(scheduled=offset == 1))


def test_market_plot_resets_nav_and_uses_g150_exposure():
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    from scripts.plot_g150_interaction import benchmark_paths

    base = pd.DataFrame(
        dict(
            year=["2024", "2024", "2025"],
            date=["2024-01-02", "2024-01-03", "2025-01-02"],
            model="G150",
            market=[-0.1, 0.2, -0.05],
            matched=[-0.05, 0.1, 0.0],
        )
    )
    annual = pd.DataFrame(
        dict(year=["2024", "2025"], model="G150", market=[0.08, -0.05], matched=[0.045, 0])
    )
    other = base.assign(model="main", matched=0.0)
    daily = pd.concat([other, base], ignore_index=True)
    paths = benchmark_paths(daily.iloc[::-1], annual)
    np.testing.assert_allclose(paths.cumulative, [-0.1, 0.08, -0.05, -0.05, 0.045, 0])
    np.testing.assert_allclose(paths.drawdown, [-0.1, 0, -0.05, -0.05, 0, 0])
    with pytest.raises(AssertionError):
        benchmark_paths(daily, annual.assign(market=0.0))
    daily.loc[0, "market"] = 0.4
    with pytest.raises(ValueError):
        benchmark_paths(daily, annual)
