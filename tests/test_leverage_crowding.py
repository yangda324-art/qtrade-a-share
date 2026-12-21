"""Synthetic checks; no exchange requests or user data."""

import json

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.leverage_crowding import partial, period, summarize
from qtrade.data.research_leverage import endpoint, shenzhen_debt
from qtrade.data.research_margin_pilot import SZ_HEADER
from qtrade.strategies.research_leverage import CONTROLS, formation


def test_debt_is_not_purchase_or_short_position():
    cols = dict(
        jrrjyl="融券余量<br>(万股/万份)", jrrzmr="融资买入额<br>(亿元)", jrrzye="融资余额<br>(亿元)"
    )
    header = dict(
        recordcount=1,
        name="融资融券交易明细",
        catalogid="1837_xxpl",
        tabkey="tab2",
        pageno=1,
        pagesize=20,
        pagecount=1,
        cols=cols,
        subname="2021-01-04",
    )
    web = dict(zqdm="000001", jrrjyl="0.00", jrrzmr="0.20", jrrzye="3.01")
    rows = [SZ_HEADER, ["000001", "test", "20,005,001", "301,123,222", "0", "0", "0", "0"]]

    def read():
        return shenzhen_debt(
            header["subname"],
            rows,
            json.dumps([dict(metadata=header, error=None, data=[web])]).encode(),
        )

    assert read() == {"sz.000001": (301123222, 20005001)}
    web["jrrzye"] = "0.20"
    with pytest.raises(ValueError, match="does not match"):
        read()
    with pytest.raises(ValueError, match="Outside"):
        endpoint(lambda *_: pytest.fail("No out-of-period requests"), "2023-01-03")


def test_midrank_and_prior_alignment():
    p = pd.DataFrame(1.0, index=["a", "b", "c"], columns=[*CONTROLS, "buy0", "buy1", "sh"])
    p = p.rename(columns={"divergence": "score"})
    p["floating"] = [100, 200, 200]
    p["amount60"] = [10, 10, 80]
    old = dict.fromkeys(p.index, (5, 1))
    new = {"a": (10, 1), "b": (20, 1), "c": (40, 1)}
    x = formation(p, old, new)
    assert np.allclose(x.crowding, [3.5 / 6, 4.5 / 6, 4 / 6])
    assert np.allclose(x.days, [1, 2, 0.5])
    assert np.allclose(x.debt_change, [1, 3, 7])
    with pytest.raises(ValueError, match="Inconsistent"):
        formation(p, old, {**new, "a": (10, 2)})
    with pytest.raises(ValueError, match="Unmatched"):
        formation(p, old, {})


def _sample():
    rng = np.random.default_rng(81)
    x = pd.DataFrame(rng.normal(size=(80, len(CONTROLS))), columns=CONTROLS)
    x["debt"] = 100
    x["sh"] = x.index % 2
    x["crowding"] = x.index
    y = pd.Series(-x.crowding / 1000)
    return x, y


def test_forward_balance_cannot_change_price_sample_or_treat_missing_as_zero():
    x, y = _sample()
    balances = {i: (100 - i, 1) for i in range(79)}
    balances[78] = (0, 1)
    r = period(x, y, balances, set(range(40)))
    assert r["price"] == period(x, y, None, set(range(40)))["price"]
    assert r["price"]["n"] == 80 and r["price"]["partial"] == pytest.approx(1)
    assert r["contraction"]["n"] == 79 and 79 not in r["contraction"]["later"]
    assert r["contraction"]["later"][78] == 0
    assert r["price"]["loss"]["high"] == 1
    assert r["price"]["returns"]["gap"] < 0
    assert period(x, y, {}, set())["contraction"]["incomplete"]
    with pytest.raises(ValueError):
        partial(x, y.iloc[::-1])


def test_only_both_endpoints_and_both_years_pass():
    x, y = _sample()
    rows = {}
    for j in range(48):
        measures = ["returns", "loss", "frequency", "joint", "change"]
        values = {k: dict(high=0, pool=0, gap=-0.02 if k == "returns" else 0.02) for k in measures}
        item = dict(n=len(y), ic=0.15, partial=0.03, groups={}, **values)
        t = f"{2021 + j // 24}-01-{1 + j % 24:02d}"
        rows[t] = dict(exit=t, price=item, contraction=item.copy() if j < 47 else None)
    assert summarize(rows)["passed"]
    for t, r in rows.items():
        if t.startswith("2022"):
            r["price"]["partial"] = -0.001
    assert not summarize(rows)["checks"]["price_annual"]
    rows[min(rows)]["contraction"] = {"incomplete": True}
    assert not summarize(rows)["checks"]["balance_coverage"]
