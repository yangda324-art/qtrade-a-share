"""Synthetic peak-volume, nested projection and forecast gate checks."""

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.peak_volume import admitted_plans, diagnostics
from qtrade.strategies.research_peak_volume import ARMS, design, fit, forecasts, peak_ratios, slopes
from scripts.study_peak_volume import gated_accounts


def test_history_ends_at_peak_and_old_volume_uses_peak_share_units():
    days = [str(d.date()) for d in pd.bdate_range("2021-01-04", periods=260)]
    tape = {
        d: {
            "a": dict(
                vendor_trade_status="1",
                observed_activity_blocked=False,
                volume=100.0,
                adjustflag="3",
            )
        }
        for d in days
    }
    peak = days[20]
    tape[peak]["a"]["volume"] = 400.0
    actions = {("a", peak): dict(announcement_date=days[17], share_multiplier=2.0)}
    age = pd.Series({"a": 239})
    assert peak_ratios(days, age, tape, actions)["a"] == 2.0
    tape[days[21]]["a"]["volume"] = 80000.0
    assert peak_ratios(days, age, tape, actions)["a"] == 2.0
    assert pd.isna(peak_ratios(days[1:], age, tape, actions)["a"])
    tape[days[19]]["a"]["observed_activity_blocked"] = True
    assert pd.isna(peak_ratios(days, age, tape, actions)["a"])


def test_preserve_base_on_missing_window_and_isolate_interaction():
    rng = np.random.default_rng(20261217)
    ratios = pd.Series(rng.uniform(0.1, 5, 100))
    ratios[:15] = np.nan
    controls = pd.DataFrame(rng.normal(size=(100, 3))).rank()
    p = pd.Series(rng.normal(size=100))
    x = design(p, controls, ratios)
    np.testing.assert_allclose(x.T @ x / 100, np.eye(3), atol=1e-10)
    np.testing.assert_allclose(controls.T @ x[["V", "X"]], 0, atol=1e-9)
    assert x.P.rank().equals(p.rank())
    beta = slopes(x, x.P - x.V + x.X)
    assert beta["P"] > 0 and beta["V"] < 0 and beta["X"] > 0
    pred = forecasts(x, beta)
    np.testing.assert_allclose(pred.interaction - pred["add"], x.X * beta["X"], atol=1e-10)
    np.testing.assert_allclose(pred.interaction[:15], pred.base[:15])
    ratios[:31] = np.nan
    with pytest.raises(ValueError, match="Insufficient"):
        design(p, controls, ratios)


def test_training_cutoff():
    data = {
        str(d.date()): dict(exit="2022-12-30", beta=dict(P=0.01, V=0.03, X=0.02))
        for d in pd.bdate_range("2021-01-04", periods=48)
    }
    assert fit(data)["X"] == pytest.approx(0.02)
    data[max(data)]["exit"] = "2023-01-03"
    with pytest.raises(ValueError, match="matured"):
        fit(data)


def test_interaction_must_beat_additive_control(tmp_path):
    def arm(ic, top):
        return dict(ic=ic, top=top, lift=top, spread=0.01, quintiles=[0.0] * 5)

    rows = {
        year: {
            i: dict(
                eligible=99,
                missing=0,
                pool=0.0,
                base=arm(0.01, 0.001),
                add=arm(0.04, 0.003),
                interaction=arm(0.03, 0.002),
            )
            for i in range(23)
        }
        for year in ("2023", "2024")
    }
    plans = {y: {k: {} for k in ARMS} for y in rows}
    stats = diagnostics(rows)
    assert stats["pairs"]["interaction_vs_base"]["passed"]
    assert stats["add"] and not stats["interaction"]
    assert list(admitted_plans(stats, plans)["2023"]) == ["base", "add"]
    for year in rows.values():
        for r in year.values():
            r["add"] = arm(0.01, 0.001)
    stats = diagnostics(rows)
    assert stats["interaction"] and not stats["add"]
    assert tuple(admitted_plans(stats, plans)["2023"]) == ARMS
    for r in rows["2024"].values():
        r["interaction"] = arm(-0.02, 0.001)
    out = tmp_path / "ledgers"
    assert not gated_accounts(out, diagnostics(rows), {}, ())["replayed"]
    assert not out.exists()
