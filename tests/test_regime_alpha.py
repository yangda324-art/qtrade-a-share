"""Synthetic state, temporal leakage and replay-gate checks."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.regime_alpha import diagnostics
from qtrade.strategies.research_regime import fit, market_state, weights
from scripts.study_regime_alpha import gated_accounts


def training() -> dict:
    rows = {}
    for i, d in enumerate(pd.date_range("2021-01-04", periods=48, freq="14D")):
        g, s, h = i / 100.0, (i % 3 + 1) / 100.0, (i % 5 + 1) / 100.0
        rows[d.date().isoformat()] = dict(
            exit=(d + pd.Timedelta(days=10)).date().isoformat(),
            state=dict(G=g, S=s, H=h),
            beta=dict(R=2 * g - s, T=-3 * h, V=0.1),
        )
    return rows


def test_state_uses_returns_and_median() -> None:
    t = pd.Series([0.01, 0.02, 0.6])
    assert market_state([100.0] * 20 + [110.0], t) == pytest.approx(
        dict(G=0.1, S=0.1 / np.sqrt(20), H=0.02)
    )
    with pytest.raises(ValueError):
        market_state([100.0] * 20, t)
    with pytest.raises(ValueError):
        market_state([100.0] * 21, pd.Series([0.01, np.nan]))


def test_recovers_conditional_slopes_and_bounds_extrapolation() -> None:
    model = fit(training())
    assert weights(model, model["mean"])[0] == model["base"]
    b, clipped = weights(model, dict(G=1.0, S=0.02, H=0.03))
    assert clipped == ["G"]
    assert b == pytest.approx(dict(R=2 * 0.47 - 0.02, T=-0.09, V=0.1))
    assert model["base"]["R"] == pytest.approx(0.45)
    with pytest.raises(ValueError):
        weights(model, dict(G=0.0, S=float("nan"), H=0.03))


def test_excludes_immature_labels_and_collapsed_states() -> None:
    data = training()
    data[max(data)]["exit"] = "2023-01-03"
    with pytest.raises(ValueError, match="matured"):
        fit(data)
    data = training()
    for row in data.values():
        row["state"]["S"] = row["state"]["G"]
    with pytest.raises(ValueError, match="Collinear"):
        fit(data)


def test_gate_needs_paired_evidence_in_both_years_and_economic_lift(tmp_path: Path) -> None:
    def arm(ic: float, top: float) -> dict:
        return dict(ic=ic, top=top, lift=top, spread=0.0, quintiles=[0.0] * 5)

    model = fit(training())
    records = {
        y: {
            str(d.date()): dict(
                state=model["mean"],
                eligible=100,
                clipped=[],
                pool=0.0,
                overlap=12,
                base=arm(0.01, 0.001),
                conditional=arm(0.03, 0.002),
            )
            for d in pd.bdate_range(y + "-01-02", periods=23)
        }
        for y in ("2023", "2024")
    }
    result = diagnostics(records, model)
    assert result["prediction_pass"]
    assert result["pooled"]["n"] == 46
    for row in records["2024"].values():
        row["conditional"] = arm(0.009, 0.002)
    assert not diagnostics(records, model)["checks"]["both_years"]
    for row in records["2024"].values():
        row["conditional"] = arm(0.03, -0.003)
    result = diagnostics(records, model)
    assert result["checks"]["precision"] and not result["prediction_pass"]
    out = tmp_path / "regime-accounts"
    assert not gated_accounts(out, result, {}, (), [])["replayed"]
    assert not out.exists()
