"""No market, broker or user state is accessed by these synthetic tests."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.cost_overhang import audit_stage, quality, select
from qtrade.data.research_cost_basis import daily_panel, listed_history
from qtrade.strategies.research_cost_overhang import costs, independent
from scripts.study_cost_overhang import gated_accounts


def test_notice_strict_listing_cutoff_and_ambiguous_records() -> None:
    days = [f"2024-01-0{i}" for i in range(2, 8)]
    base = dict(notice=days[0], change=days[0], effective=days[0], listed=100, shares=200)
    later = dict(base, notice=days[1], change=days[1], effective=days[3], listed=120)
    conflict = dict(later, notice=days[3], change=days[4], effective=days[4])
    x = listed_history(days, [base, later, conflict, dict(conflict, listed=110)], days[4])
    np.testing.assert_allclose(x, [np.nan, 100, 100, 120, np.nan, np.nan])
    assert np.isnan(listed_history(days, [base], days[2])[-1])


def test_reject_bad_units_and_snapshot_mismatch() -> None:
    dates = ["2024-12-02", "2024-12-03", "2024-12-04", "2024-12-31"]
    eq = dict(
        notice="2020-01-01", change="2020-01-01", effective="2020-01-01", listed=500, shares=700
    )
    tape = {
        d: {
            "x": dict(
                session_date=d,
                vendor_code="x",
                vendor_trade_status="1",
                observed_activity_blocked=False,
                adjustflag="3",
                amount=120,
                volume=10,
                low=11,
                high=13,
            )
        }
        for d in dates
    }
    tape[dates[1]]["x"]["amount"] = 12000
    tape[dates[2]]["x"]["volume"] = 501
    caps = {dates[0]: {"x": dict(status="ok", listed=500)}}
    args = (tape, dates, caps, {"x": [eq]}, {"x": dates[-1]})
    panel, coverage = daily_panel(*args)
    np.testing.assert_allclose(panel["x"][1], [0.02, np.nan, np.nan, 0.02])
    assert coverage["totals"]["bad_turnover"] == coverage["totals"]["bad_price"] == 1
    caps[dates[0]]["x"]["listed"] = 600
    with pytest.raises(ValueError, match="mismatch"):
        daily_panel(*args)


def test_random_replacement_and_cash_split() -> None:
    # First-day known half becomes one quarter after the second day's trading.
    h = np.array([[0.5], [0.5]])
    ones = np.ones_like(h)
    listed = 100 * ones
    p = np.array([[10.0], [16.0]])
    w, c, _, a = costs(np.array([[7.0], [10.0], [16.0]]), p, h, listed, ones, ones * 0)
    np.testing.assert_allclose([w, c, a], [[0.75], [14], [12.25]])
    listed[1] = 200
    w, c, alt, a = costs(
        np.array([[10.0], [10.0], [4.5]]),
        np.array([[10.0], [4.5]]),
        h,
        listed,
        np.array([[1.0], [2.0]]),
        np.array([[0.0], [1.0]]),
    )
    np.testing.assert_allclose([w, c, alt, a], [[0.75], [4.5], [4.5], [4.5]])


def test_unlock_dilutes_known_mass_without_imputed_purchase() -> None:
    h = np.array([[1.0], [0.1]])
    p = np.array([[10.0], [20.0]])
    args = (
        np.array([[10.0], [10.0], [20.0]]),
        p,
        h,
        np.array([[100.0], [200.0]]),
        np.ones_like(h),
        0 * h,
    )
    w, c, _, a = costs(*args)
    np.testing.assert_allclose([w, c, a], [[0.55], [6.5 / 0.55], [15.5]])
    h[0] = 1.01
    with pytest.raises(ValueError, match="Invalid cost"):
        costs(*args)


def test_coverage_sensitivity_and_two_gates(tmp_path: Path) -> None:
    y = np.arange(150)
    f = pd.DataFrame(dict(cgo=y, close_cgo=y, anchor_cgo=y, mass=np.where(y < 120, 0.8, 0.79)))
    row = quality(f)
    assert row["usable"] == 120 and audit_stage({"a": row})["passed"]
    f["close_cgo"] = -y
    audit = audit_stage({"a": quality(f)})
    assert not audit["passed"]
    assert not audit_stage({"a": row, "b": dict(row, usable=99, coverage=0.66)})["passed"]
    with pytest.raises(ValueError, match="coverage"):
        select({}, {}, [], audit)
    assert not gated_accounts(tmp_path, dict(passed=False), {}, {}, ())["replayed"]


def test_control_ranks_are_recomputed_after_cost_filter() -> None:
    rng = np.random.default_rng(81)
    cols = ["cgo", "r60", "r120", "r240", "turn240"]
    frame = pd.DataFrame(rng.normal(size=(132, len(cols))), columns=cols)
    frame["mass"] = 0.85
    frame.loc[0, "mass"] = 0.78
    prior = dict(
        codes=frame.index.tolist(),
        controls={i: rng.normal(size=132) for i in range(21)},
        d1=rng.random(132),
    )
    raw, x, score = independent(frame, prior)
    assert 0 not in raw and x.shape == (131, 26)
    assert x.max().max() == 131
    np.testing.assert_allclose(score.to_numpy() @ x.to_numpy(), 0, atol=1e-7)
