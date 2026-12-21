"""Synthetic checks of the frozen event window and nested volume comparisons."""

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.asymmetric_volume import date_metrics, evaluate, summarize
from qtrade.strategies.research_asymmetric_volume import BASE, FULL, MODELS, histories, surprises
from qtrade.strategies.research_volatility import remove_controls


def test_asymmetric_fit_excludes_observation_week_and_uses_training_scale():
    r = np.tile([0.01, -0.01, 0, 0.02, -0.02], 13)
    v = 10 + 30 * r.clip(min=0) + 4 * (-r).clip(min=0)
    noise = np.repeat([0.1, -0.1], 30)
    v[:60] += noise
    v[60:] += 0.3
    result = surprises(r, np.exp(v))
    assert result["asymmetric"] == pytest.approx(-0.3 / noise.std(ddof=1))
    assert result["asymmetric_mse"] == pytest.approx(0.09)
    assert result["symmetric_mse"] > result["asymmetric_mse"]
    assert result["high_volume"]
    scaled = surprises(r, np.exp(v) * 50)
    for k in MODELS:
        assert result[k] == pytest.approx(scaled[k])
    # Holding share volume fixed, an equal-sized down day was historically less active.
    r[60] *= -1
    down = surprises(r, np.exp(v))
    assert result["asymmetric"] > down["asymmetric"]
    assert result["symmetric"] == pytest.approx(down["symmetric"])


def test_invalid_inputs_fail_closed():
    r = np.linspace(-0.02, 0.02, 65)
    v = np.arange(1.0, 66.0)
    for a, b in ((r[:-1], v), (abs(r), v), (r, v * 0), (r, v * np.nan), (r, np.ones_like(v))):
        with pytest.raises(ValueError):
            surprises(a, b)


def test_shares_normalized_before_ex_date_only_and_not_after_signal():
    days = pd.bdate_range("2020-01-01", periods=241).strftime("%Y-%m-%d").tolist()
    tape = {}
    for i, d in enumerate(days):
        after = i >= 200
        tape[d] = {
            "a": dict(
                vendor_code="a",
                session_date=d,
                adjustflag="3",
                vendor_trade_status="1",
                observed_activity_blocked=False,
                close=5 if after else 11,
                preclose=5 if after else 11,
                volume=200 if after else 100,
            )
        }
    event = dict(share_multiplier=2, announcement_date=days[195], cash_per_share_before_tax=1)
    actions = {("a", days[200]): event, ("a", "2021-01-05"): dict(share_multiplier=5)}
    returns, shares = histories(days, ["a"], tape, actions)
    np.testing.assert_array_equal(shares, 200)
    np.testing.assert_array_equal(returns, 0)
    tape[days[190]]["a"]["observed_activity_blocked"] = True
    with pytest.raises(ValueError, match="Inactive"):
        histories(days, ["a"], tape, actions)


def panel():
    rng = np.random.default_rng(119)
    x = pd.DataFrame(rng.normal(size=(120, len(BASE))), columns=BASE)
    for k in MODELS:
        x[k] = rng.normal(size=len(x))
        x[k + "_mse"] = rng.uniform(size=len(x))
    x["asymmetric"] += x["symmetric"]
    x["score"] = remove_controls(x.asymmetric.rank(), x[list(FULL)].rank())
    x["high_volume"] = np.arange(len(x)) % 4 >= 2
    x["strong_move"] = np.arange(len(x)) % 2 == 1
    return x


def test_both_sides_projected_and_locked_ranking_invariant():
    x = panel()
    a, b = (date_metrics(x, sign * x.asymmetric) for sign in (1, -1))
    assert a["partial"] == pytest.approx(1)
    assert b["partial"] == pytest.approx(-1)
    assert a["retained_full"] < a["retained_base"]
    assert a["target"] == b["target"]
    assert a["high_weak_n"] == 30
    assert a["weak_minus_strong"] == pytest.approx(
        x.asymmetric[2::4].mean() - x.asymmetric[3::4].mean()
    )
    with pytest.raises(ValueError, match="Missing"):
        date_metrics(x.assign(high_volume=False), x.asymmetric)
    with pytest.raises(ValueError, match="unaligned"):
        date_metrics(x, x.asymmetric[::-1])


def test_mismatched_dates_or_selection_cannot_score():
    x = panel()
    t = "2021-01-04"
    h = [t, "2021-01-05", "2021-01-19"]
    locked = {t: dict(panel=x.to_dict(orient="split"), target=[])}
    old = dict(entry=h[1], exit=h[-1], future=x.asymmetric.to_dict())
    with pytest.raises(ValueError, match="window"):
        evaluate(locked, {t: old | {"entry": t}}, {t: h})
    with pytest.raises(ValueError, match="Changed top"):
        evaluate(locked, {t: old}, {t: h})


def test_only_incremental_arm_may_qualify():
    x = panel()
    row = date_metrics(x, x.asymmetric) | dict(partial=0.04, asymmetric=0.05, ic=0.01, lift=0.001)
    records = {f"{year}-{i}": row for year, n in ((2021, 24), (2022, 23)) for i in range(n)}
    assert summarize(records)["passed"]
    for field in ("partial", "asymmetric", "ic", "lift"):
        altered = {
            d: r if d.startswith("2021") else r | {field: -0.0001} for d, r in records.items()
        }
        assert not summarize(altered)["passed"]
    records.pop("2022-1")
    with pytest.raises(ValueError, match="47"):
        summarize(records)
