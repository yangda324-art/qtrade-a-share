"""Offline Phase 5 checks on small, synthetic panels."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from qtrade.strategies import research_rolling_models as rm
from scripts import replay_rolling_models as replay
from scripts import report_rolling_models as report
from scripts.rolling_panel import outcomes


def test_outer_purge_retains_cross_quarter_predictions():
    dates = pd.bdate_range("2022-01-04", "2025-08-01")
    clock = pd.DataFrame(
        {"signal": dates[:-21:5].strftime("%Y-%m-%d"), "exit": dates[21::5].strftime("%Y-%m-%d")}
    )
    train, test, folds = rm.split(clock, "2024Q2")
    assert (clock.exit.iloc[train] < "2024-04-01").all()
    assert clock.signal.iloc[train[-1] + 1] < "2024-04-01" <= clock.exit.iloc[train[-1] + 1]
    assert clock.exit.iloc[test[-1]] > "2024-06-30"
    assert len(folds) == 4
    for fit, val in folds:
        assert clock.exit.iloc[fit[-1]] < clock.signal.iloc[val[0]]
        assert clock.exit.iloc[val[-1]] < "2024-04-01"
        assert pd.Period(clock.signal.iloc[val[0]], freq="Q") == pd.Period(
            clock.exit.iloc[val[-1]], freq="Q"
        )
    shorter = clock.iloc[: test[-1] + 1]
    a, b, inner = rm.split(shorter, "2024Q2")
    np.testing.assert_array_equal(a, train)
    np.testing.assert_array_equal(b, test)
    for newer, older in zip(inner, folds, strict=True):
        for new, old in zip(newer, older, strict=True):
            np.testing.assert_array_equal(new, old)


def test_horizon_and_rights_follow_ownership():
    dates = pd.bdate_range("2025-01-02", periods=22).strftime("%Y-%m-%d").tolist()
    p = SimpleNamespace(
        codes=list("abcd"),
        dates=dates,
        bars=np.ones((4, 22, 9)),
        anomalies=np.zeros((4, 22), bool),
        cash=np.zeros((4, 22)),
        multiplier=np.ones((4, 22)),
        endings={"d": dates[-1]},
    )
    p.bars[:, :, 0] = 100
    p.bars[:, -1, 0] = 52
    p.cash[:, 1] = 50
    p.multiplier[:, 4] = 2
    p.cash[:, -1] = 1
    p.anomalies[1, 15] = True
    p.bars[2, -1, 7] = 0
    gross = outcomes(p, 0, np.arange(4))
    assert gross[0] == pytest.approx(0.06)
    assert np.isnan(gross[1:]).all()
    with pytest.raises(ValueError, match="Immature"):
        outcomes(p, 1, np.arange(4))


def test_pure_l1_matches_full_fit_and_same_scale():
    pytest.importorskip("sklearn")
    from sklearn.linear_model import Lasso

    rng = np.random.default_rng(54)
    sample = rng.normal(size=(160, 6))
    sample[:, -1] += 0.1 * sample[:, 1]
    gram = sample.T @ sample / len(sample)
    fits = rm.fit(gram)
    for a, b in rm.GRID["lasso"]:
        w, err = fits["lasso", a, b]
        expected = (
            Lasso(alpha=a, fit_intercept=False, tol=1e-11).fit(sample[:, :-1], sample[:, -1]).coef_
        )
        np.testing.assert_allclose(w, expected, atol=1e-8)
        assert err < 1e-8


def test_annual_schedule_not_changed_by_missing_label_or_non_trade_day():
    names = [f"t{i}" for i in range(20)]
    base = {"2024-01-03": names, "2024-01-31": []}
    rows = [
        dict(
            signal=s,
            arm=a,
            model=m,
            targets=" ".join(names if s.endswith("03") else names[::-1]),
            observed=19,
        )
        for s in ("2024-01-03", "2024-01-10")
        for a in ("fixed", "rolling")
        for m in rm.MODELS
    ]
    assert list(replay.schedules(pd.DataFrame(rows), base).values()) == [base] * 10
    rows[0]["targets"] = " ".join(names[:-1])
    with pytest.raises(ValueError):
        replay.schedules(pd.DataFrame(rows), base)


def test_unresolved_results_do_not_count_as_confirmed_wins():
    records = []
    ledgers = []
    for slot, year in enumerate(["2024", "2025", "2026"]):
        for model in rm.MODELS:
            for idx, arm in enumerate(["fixed", "rolling"]):
                records.append(
                    dict(
                        arm=arm,
                        signal=year + "-01-05",
                        exit=year + "-02-03",
                        model=model,
                        tick=slot * 48,
                        ic=0.01 * idx,
                        n=100,
                        top20=0.01,
                        partial_ic=0.01,
                        year=year,
                    )
                )
                verified = slot == 0 or idx == 0
                ledgers.append(
                    {
                        "year": year,
                        "arm": arm,
                        "model": model,
                        "status": "reconciled" if verified else "unverified_reference",
                        "return": 0.01 * idx,
                        "drawdown": 0.05,
                    }
                )
    gate = report.compare(pd.DataFrame(records), pd.DataFrame(ledgers))
    assert (gate.apparent_wins == 3).all() and (gate.valid_wins == 1).all()
    assert gate.predictive_pass.all() and not gate.passed.any()
