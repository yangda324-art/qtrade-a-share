"""Offline regression tests for the capital split and ex-ante selection."""

from decimal import Decimal as D

import numpy as np
import pandas as pd
import pytest

from scripts import prepare_g150_blend as source
from scripts import study_g150_blend as study
from scripts import verify_g150_blend as rights


def test_liquid_membership_and_split_aware_trailing_distribution():
    codes = np.array([str(i).zfill(3) for i in range(120)])
    bars = np.ones((120, 241, 7))
    bars[:, :, 5:7] = np.arange(1, 121)[:, None, None]
    cash = np.zeros((120, 240))
    mult = np.ones_like(cash)
    cash[98:118, 0] = 0.1
    cash[118, 0] = 0.15
    mult[118, -1] = 2
    baskets = source.select(codes, bars, cash, mult, ["119"], source.NAMES)
    assert baskets["dividend"] == codes[98:118].tolist()
    assert all(len(b) == 20 and min(b) >= "096" and "119" not in b for b in baskets.values())
    bars[117, -1, 3] = 100
    assert (
        source.select(codes, bars, cash, mult, [], ("momentum",))["momentum"]
        == codes[96:116].tolist()
    )


def test_no_automatic_rebalancing_or_borrowing():
    def path(x):
        return pd.DataFrame(dict(net_assets=x, market_value=[0, 40, 43]), index=list("abc"))

    pair = study.aggregate([path([50, 60, 66]), path([50, 50, 50])], 100)
    assert pair.net_return.tolist() == pytest.approx([0, 0.1, 6 / 110])
    assert pair.exposure.iloc[-1] == pytest.approx(86 / 116)
    assert study.aggregate([path([50, 60, 66])], 100, 50).wealth.iloc[-1] == pytest.approx(1.16)
    with pytest.raises(ValueError):
        study.aggregate([path([50, 60, 66]), path([50, 50, 50]).iloc[:-1]], 100)


def test_gates_and_frozen_choice():
    import json

    def gate(y, r):
        return study.gates(dict(cagr=0.1, net=0.4), dict(enumerate(y)), r)

    one = gate([0.4, 0.01, 0.01, -0.1], 0.05)
    good = gate([0.05, 0.05, 0.1, -0.02], 0.5)
    high = gate([0.15, 0.3, 0.1, -0.01], 0.51)
    assert not one["profitable"] and not high["eligible"] and good["eligible"]
    assert study.pick(dict(momentum=one, lowvol=high, dividend=good)) == "dividend"
    assert study.pick(dict(momentum=one, lowvol=high)) == "lowvol"
    json.dumps(gate(np.array([0.01, 0.02, 0.03, -0.01]), 0.4))
    assert not study.decision(
        high,
        dict(cagr=0.1, drawdown=0.2, sharpe=1),
        dict(cagr=0.12, drawdown=0.15, sharpe=1.1),
        dict(cagr=0.04),
    )["passed"]


def test_ledger_cash_is_not_the_reference_deduction():
    r = dict(
        kind="cash",
        notice="2022-03-31",
        record="2022-04-07",
        ex="2022-04-08",
        code="sz.000651",
        paid="2022-04-08",
        cash="1",
        deduction=".936124",
        bonus="0",
        capitalization="0",
        listing="",
    )
    entry = rights.entitlement(r, D("33.08"), D("32.14"), r["record"])
    assert entry["cash_per_share_before_tax"] == "1"
    with pytest.raises(ValueError):
        rights.entitlement(r, D("33.08"), D("32.08"), r["record"])
    assert rights.entitlement(dict(kind="rights"), D("5.93"), D("5.62"), "") is None
    with pytest.raises(ValueError):
        rights.entitlement(dict(kind="marker"), D(50), D(51), "")


def test_same_day_collision_is_not_two_separate_volume_budgets():
    def account(name):
        return dict(schedule={"d": [name]}, journal=[dict(kind="fill", date="d", code="previous")])

    with pytest.raises(ValueError, match="capacity"):
        study.conflicts(account("a"), account("b"))
