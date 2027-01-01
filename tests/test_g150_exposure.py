"""Offline synthetic tests of the Phase 23 rules."""

from decimal import Decimal as D
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from qtrade.strategies import research_g150_exposure as rule


@pytest.fixture
def study():
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    from scripts import report_g150_exposure

    return report_g150_exposure


@pytest.mark.parametrize("source", ["synthetic", "archive"])
@pytest.mark.parametrize(
    ("year", "close", "ref", "cash"),
    [("2025", "12.12", "11.64", "0.50"), ("2026", "7.71", "7.40", "0.33")],
)
def test_quoted_adjustment_is_not_holder_cash(study, year, close, ref, cash, source):
    from scripts.verify_g150_exposure import PLAN, dividend, rights

    if source == "archive":
        if not PLAN.with_name("notices.csv").is_file():
            pytest.skip("Local dividend notices not included in public checkout")
        row = dividend(year)
    else:
        shares = 9600 if year == "2025" else 9400
        row = dict(
            notice=f"{year}-06-02",
            record=f"{year}-06-04",
            ex=f"{year}-06-05",
            payment=f"{year}-06-05",
            cash=cash,
            ref_cash=str(D(cash) * shares / 10000),
            total="10000",
            participating=str(shares),
            transfer="0",
            ref_transfer="0",
        )
    terms = dict(
        record=row["record"], notice=row["notice"], cash=D(cash), cap=D(0), bonus=D(0), rows=1
    )
    result = rights.check_notice(row, terms, D(close), D(ref), row["record"])
    assert D(result["cash"]) == D(cash) != D(result["ref_cash"])
    assert row["payment"] == row["ex"]
    with pytest.raises(ValueError):
        rights.check_notice(row, terms, D(close), D(ref) + D("0.01"), row["record"])


def universe():
    n = np.arange(100)
    return np.array([f"s{i:03}" for i in n]), -n.astype(float), n + 1.0, (n - 5) % 100 + 1.0


def test_both_caps_bind_without_losing_slots():
    frame = rule.ranked(*universe())
    original, small, both = [rule.select(frame, a) for a in rule.ARMS]
    assert original == frame.index[:20].tolist()
    assert small == frame.index[np.r_[0:5, 10:25]].tolist()
    assert frame.loc[small, "thin"].sum() == 5
    assert both == small
    frame = rule.ranked(*universe()[:3], (np.arange(100) - 10) % 100 + 1.0)
    assert rule.select(frame, "dual") == frame.index[np.r_[0:5, 10:15, 20:30]].tolist()


def test_overlap_counts_twice_and_ties_are_deterministic():
    codes, score, cap, amt = universe()
    amt[:5] = 0.1
    score[:5] = score[0]
    frame = rule.ranked(codes[::-1], score[::-1], cap[::-1], amt[::-1])
    assert rule.select(frame, "dual") == codes[np.r_[0:5, 10:25]].tolist()
    assert frame.iloc[:5].thin.all() and frame.iloc[:5].tiny.all()
    cap[9:11] = 10
    other = rule.ranked(codes, score, cap, amt)
    assert not other.iloc[9].tiny and not other.iloc[10].tiny


def test_no_silent_fallback_or_missing_values():
    codes, score, cap, amt = universe()
    frame = rule.ranked(codes, score, cap, amt)
    with pytest.raises(ValueError):
        rule.select(frame.iloc[:20], "size")
    with pytest.raises(ValueError):
        rule.select(frame, "other")
    amt[0] = np.nan
    with pytest.raises(ValueError):
        rule.ranked(codes, score, cap, amt)


def test_point_in_time_no_future_bars_and_no_late_disclosure(study):
    from scripts.seal_g150_exposure import snapshot

    codes, score, cap, _ = universe()
    dates = [str(i).zfill(3) for i in range(22)]
    bars = np.ones((100, 22, 9))
    bars[:, 19, 3] = cap
    event = dict(change="001", effective="001", notice="002", shares=100, listed=80)
    p = SimpleNamespace(
        dates=dates,
        codes=codes.tolist(),
        bars=bars,
        anomalies=np.zeros((100, 22), bool),
        equity={c: [event] for c in codes},
    )
    expected = snapshot(p, "019", codes, score)
    p.bars[:, 20:] = np.nan
    p.equity[codes[0]] += [
        event | dict(change="010", notice="019", shares=50000),
        event | dict(change="011", effective="020", shares=90000),
    ]
    assert expected.equals(snapshot(p, "019", codes, score))
    p.equity[codes[0]].pop(0)
    with pytest.raises(ValueError, match="Missing as-of"):
        snapshot(p, "019", codes, score)


def test_residual_holding_stays_in_actual_exposure(study):
    flags = pd.DataFrame(dict(tiny=[True, False], thin=[True, True]), index=["a", "b"])
    row = study.holding_shares({"a": 50.0, "b": 30.0, "c": 20.0}, flags, ["a"])
    assert row["tiny"] == row["both"] == pytest.approx(0.50)
    assert row["thin"] == pytest.approx(0.80)
    assert row["residual"] == pytest.approx(0.50)
    assert row["missing"] == pytest.approx(0.20)


def test_no_credit_for_lower_exposure_or_incomplete_improvement(study):
    evaluate = study.evaluate
    arms = list(rule.ARMS)
    rows = pd.DataFrame(
        dict(
            model=np.repeat(arms, 3),
            year=["2024", "2025", "2026"] * 3,
            drawdown=np.repeat([0.30, 0.25, 0.23], 3),
            annual_vol=np.repeat([0.3, 0.24, 0.2], 3),
            sharpe=np.repeat([1.0, 1.15, 1.2], 3),
            exposure=0.65,
        )
    )
    rows["return"] = 0.22
    held = pd.DataFrame(dict(model=arms, tiny=[0.5, 0.2, 0.2], thin=[0.9, 0.91, 0.25], missing=0.0))
    assert evaluate(rows, held)[1] == "dual"
    rows.loc[rows.model == "dual", "exposure"] = 0.58
    assert evaluate(rows, held)[1] == "size"
    rows.loc[rows.model == "size", "sharpe"] = 1.03
    assert evaluate(rows, held)[1] == "equal"
