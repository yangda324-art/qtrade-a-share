import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.elastic_conversion import (
    BUDGET,
    attribute_leg,
    bridge,
    consistency,
    ideal_legs,
    ranking,
)


def test_rank_contributions_are_not_two_subsample_correlations():
    score = pd.Series(np.arange(100, dtype=float))
    y = score.copy()
    y.iloc[-2:] = 3
    r = ranking(score, y, list(range(80, 100)))
    assert r["head_ic"] + r["rest_ic"] == pytest.approx(score.rank().corr(y.rank()))
    assert r["broad"] == pytest.approx(r["target"])


def test_entry_ex_ignored_interior_split_and_exit_cash_not_reinvested():
    names = list("abcdefghijklmnopqrst")
    days = pd.bdate_range("2024-01-02", periods=22).strftime("%Y-%m-%d").tolist()
    tape = {
        d: {c: dict(open=10 if d < days[10] else 5, close=10 if d < days[10] else 5) for c in names}
        for d in days
    }
    events = {
        (c, days[j]): dict(share_multiplier=mult, cash_per_share_before_tax=cash)
        for c in names
        for j, mult, cash in ((1, 1, 5), (10, 2, 1), (21, 1, 0.5))
    }
    seg = list(ideal_legs(names, days, tape, events))
    assert len(seg) == 40 and seg[0][:2] == (days[1], "day") and seg[-1][:2] == (days[-1], "night")
    assert sum(b * r for _, _, pos in seg for b, r in pos.values()) == pytest.approx(BUDGET * 0.2)
    assert sum(b for b, _ in seg[-1][2].values()) == pytest.approx(BUDGET)
    assert sum(b * r for b, r in seg[-1][2].values()) == pytest.approx(BUDGET * 0.1)


def test_missing_weight_and_old_position_bridge():
    ideal = {"a": (50, 0.1), "b": (50, 0.3), "c": (100, 0.5)}
    held = {"a": (120, 0.1), "b": (40, 0.3), "old": (40, -0.1)}
    r = attribute_leg(ideal, held, 100, {"a"}, {"c": "ex_date_entry"})
    assert r["ideal"] == pytest.approx(35)
    assert r["absent"] == r["ex_date"] == pytest.approx(-15)
    assert r["carry"] == pytest.approx(-2)
    assert r["new"] == pytest.approx(-2)
    assert r["outside"] == pytest.approx(-6)
    assert r["gross"] == pytest.approx(10)
    with pytest.raises(ValueError):
        attribute_leg(ideal, held, 100, {"a"}, {})
    with pytest.raises(ValueError):
        attribute_leg(ideal, held, 201, {"a"}, {})
    with pytest.raises(ValueError):
        attribute_leg(ideal, {"a": (50, 0.12), "b": (50, 0.3), "c": (100, 0.5)}, 100, set(), {})


def test_identical_positions_have_no_composition_loss_and_check_label():
    price = {"a": (BUDGET, 0.01)}
    r = attribute_leg(price, price, BUDGET / 2, set(), {})
    assert r["construction"] == 0
    assert attribute_leg(price, {}, 0, set(), {})["gross"] == 0
    legs = pd.DataFrame(
        [
            r | dict(leg=k, net=r["gross"] - 5, tax=-2, cost=-3, raw=2 * r["gross"] - 10)
            for _ in range(20)
            for k in ("day", "night")
        ]
    )
    result = bridge(dict(target=40 * r["fixed"], broad=40 * r["fixed"]), legs)
    assert result["initial"] == pytest.approx(-20 * r["fixed"])
    assert result["path"] == pytest.approx(0)
    legs.loc[1, "net"] += 1
    with pytest.raises(ValueError):
        bridge(dict(target=40 * r["fixed"], broad=40 * r["fixed"]), legs)


def test_one_large_loss_is_not_a_recurring_drag():
    f = pd.Series([-100] + [-1] * 5 + [2] * 5, index=[f"t{i}" for i in range(11)])
    assert not consistency(f, loss=True)["stable"]
    assert consistency(f - 3, loss=True)["stable"]
    assert consistency(-f + 3)["stable"]
    with pytest.raises(ValueError):
        consistency(f.iloc[1:])
