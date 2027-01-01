import numpy as np
import pandas as pd
import pytest

from qtrade.backtest import negative_screen as ns


def test_split_boundary_missing_and_adverse():
    score = np.repeat(np.arange(4), 25)
    w = ns.groups(score)
    assert np.allclose(w[0, :25], 0.04)
    assert np.allclose(w[1, :25], 0.0025)
    y = np.zeros(100)
    y[0] = np.nan
    y[1] = -0.1
    result = ns.measure(w, np.ones((100, 1)), np.ones((100, 2)), y)
    assert result["cover_low"] == pytest.approx(0.96)
    assert result["risk_low"] == pytest.approx(1 / 24)
    assert result["risk_rest"] == pytest.approx(0.0025 / 0.9975)
    assert result["risk"] == pytest.approx(result["raw_risk"])
    assert result["adverse_gap"] == pytest.approx((0.04 - 0.0025) * 0.10 - (0.04 + 0.0025) * 0.10)
    assert result["liquid_n"] == 99
    assert result["events"] == 1
    with pytest.raises(ValueError):
        ns.groups(np.ones(20))


def test_controls_remove_spurious_gap_and_handle_zero_events():
    rng = np.random.default_rng(33)
    n = 500
    liq = rng.random((n, 2))
    liq[0, 0] = 0
    z = np.column_stack((np.ones(n), rng.normal(size=n)))
    x, known, _ = ns.controls(z, liq)
    assert not known[0]
    y = 0.01 * z[:, 1] + 0.01 * x[:, 2] - 0.01 * x[:, 3]
    w = ns.groups(y + rng.normal(0, 0.004, n))
    r = ns.measure(w, z, liq, y)
    assert r["raw_gap"] > r["style_gap"] > 0
    assert abs(r["gap"]) < 1e-12
    assert r["risk"] == 0
    assert r["cover_liquidity"] == pytest.approx(0.998)


def test_portfolios_keep_cells_without_labels_or_out_of_group_substitution():
    codes = np.array([f"s{i:03}" for i in range(100)])
    cells = np.arange(100) % 4
    score = np.arange(100)
    base = ns.portfolios(codes, score, cells)["base"]
    excluded = np.isin(codes, base)
    scores = (~excluded).astype(float)
    ix = np.random.default_rng(22).permutation(100)
    actual = ns.portfolios(codes[ix], scores[ix], cells[ix])
    assert actual["base"] == base
    assert len(set(actual["screen"])) == 20
    assert not set(actual["screen"]).intersection(base)
    assert [int(s[1:]) % 4 for s in actual["screen"]] == [int(s[1:]) % 4 for s in base]
    assert ns.portfolios(codes, scores, np.arange(100))["screen"] == []


def synthetic() -> pd.DataFrame:
    dates = pd.DatetimeIndex(
        np.concatenate(
            [
                pd.date_range(f"{year}-01-01", periods=n, freq="7D").values
                for year, n in ((2024, 44), (2025, 44), (2026, 32))
            ]
        )
    )
    step = np.arange(120)
    return pd.DataFrame(
        dict(
            signal=dates.strftime("%Y-%m-%d"),
            entry=(dates + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            exit=(dates + pd.Timedelta(days=29)).strftime("%Y-%m-%d"),
            cohort=step % 4,
            scheduled=step % 4 == 0,
            market=0.01,
            style_low=-0.01,
            low=-0.01,
            gap=0.0125,
            raw_gap=0.02,
            style_gap=0.0125,
            lift=0.0025,
            risk=0.02,
            raw_risk=0.02,
            clipped_gap=0.012,
            liquid_gap=0.011,
            liquid_risk=0.01,
            cover_low=1.0,
            cover_rest=1.0,
            cover_liquidity=1.0,
        )
    )


def test_gate_is_joint_and_stops_on_risk_or_stress_failure():
    frame = synthetic()
    assert ns.assess(frame)[1]["passed"]
    for field in ["liquid_risk", "risk", "raw_risk", "gap", "clipped_gap", "cover_low"]:
        assert not ns.assess(frame.assign(**{field: 0.0}))[1]["passed"]
    frame["gap"] = -0.001
    frame.loc[:11, "gap"] = 0.10
    table, result = ns.assess(frame)
    assert table.loc[0, "gap"] > 0
    assert not result["checks"]["without_best"]
    assert not result["passed"]


def test_overlap_and_calendar_rejected():
    frame = synthetic()
    frame.loc[0, "exit"] = frame.loc[5, "entry"]
    with pytest.raises(ValueError, match="Overlapping"):
        ns.assess(frame)
    with pytest.raises(ValueError, match="history"):
        ns.assess(frame.iloc[1:])
