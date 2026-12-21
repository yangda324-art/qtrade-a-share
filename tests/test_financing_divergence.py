import json

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.financing_divergence import (
    CONTROLS,
    contrasts,
    partial,
    sufficient,
    summarize,
    support,
)
from qtrade.data.research_financing import financing_buys, financing_roster, select
from qtrade.data.research_margin_pilot import SZ_HEADER
from qtrade.strategies.research_financing import formation


def test_purchase_uses_yuan_not_balance_or_rounded_web_column():
    cols = {"jrrjyl": "融券余量<br>(万股/万份)", "jrrzmr": "融资买入额<br>(亿元)"}
    m = dict(
        recordcount=1,
        name="融资融券交易明细",
        catalogid="1837_xxpl",
        tabkey="tab2",
        pageno=1,
        pagesize=20,
        pagecount=1,
        cols=cols,
        subname="2022-01-04",
    )
    web = dict(zqdm="000001", jrrjyl="0.00", jrrzmr="0.50")
    rows = [SZ_HEADER, ["000001", "a", "50,428,399", "999", "0", "0", "0", "0"]]

    def read():
        return financing_buys(
            m["subname"], rows, json.dumps([dict(error=None, metadata=m, data=[web])]).encode()
        )

    assert read() == {"sz.000001": 50428399}
    web["jrrzmr"] = "0.01"
    with pytest.raises(ValueError, match="units"):
        read()


def test_borrow_eligibility_does_not_control_purchase_eligibility():
    cols = dict(
        zqdm="证券代码", rjbz="融券标的", jrkrj="当日可融券", rzbz="融资标的", jrkrz="当日可融资"
    )
    m = dict(
        recordcount=2,
        name="融资融券标的证券信息",
        catalogid="1834_xxpl",
        tabkey="tab1",
        pageno=1,
        pagesize=20,
        pagecount=1,
        cols=cols,
        subname="2022-01-04",
    )
    rows = [list(cols.values()), ["000001", "N", "N", "Y", "Y"], ["000002", "Y", "Y", "Y", "N"]]
    web = [dict(zip(cols, r, strict=True)) for r in rows[1:]]
    meta = json.dumps([dict(metadata=m, error=None, data=web)]).encode()
    assert financing_roster(m["subname"], rows, meta) == {"sz.000001"}
    rows[1][-1] = "N"
    with pytest.raises(ValueError, match="Inconsistent"):
        financing_roster(m["subname"], rows, meta)


def test_interior_gap_missing_purchase_and_zero():
    codes = ["sz.000001", "sh.600001", "sz.000002", "sz.000003"]
    dates = [f"2022-01-0{n}" for n in range(1, 7)]
    tape = {
        d: {c: dict(session_date=d, vendor_code=c, adjustflag="3", amount=50) for c in codes}
        for d in dates
    }
    tables = {d: (set(codes), dict.fromkeys(codes, 0)) for d in dates}
    tables[dates[1]][0].remove(codes[1])
    del tables[dates[0]][1][codes[2]]
    prev = {"excluded": {codes[0]: ["sz_amount_check"], codes[3]: ["units_changed"]}}
    kept, reasons = select(dates, tables, dict.fromkeys(codes), prev, tape)
    assert kept == {codes[0]: [0, 0]}
    assert reasons == {
        codes[1]: ["eligibility"],
        codes[2]: ["missing_endpoint"],
        codes[3]: ["units_changed"],
    }


def test_endpoint_timing_and_denominator_shrinkage():
    days = pd.bdate_range("2020-01-02", periods=241).strftime("%Y-%m-%d").tolist()
    c = "sh.600000"
    tape = {
        d: {c: dict(close=10, preclose=10, amount=1000, volume=100, adjustflag="3")} for d in days
    }
    tape[days[-2]][c].update(close=9, amount=400)
    tape[days[-1]][c].update(close=11, preclose=9)
    market = {d: 1000 + i for i, d in enumerate(days)}

    def calc():
        return formation(days, tape, {}, market, {c: dict(total=2000, float=900)}, {c: [100, 80]})

    x = calc()
    assert x.loc[c, "score"] == pytest.approx(0.01)
    assert support(x)["event"] == 1 and support(x)["more"] == 0
    tape[days[-1]][c]["amount"] = 25
    assert calc().loc[c, "score"] == x.loc[c, "score"]
    tape[days[-2]][c]["amount"] = 900
    assert calc().loc[c, "score"] == 0


def test_compare_only_losers_and_recheck_absolute_buys():
    x = pd.DataFrame(
        dict(
            score=[0.1, 0.2, 0, 0],
            delta=[1, 2, -1, 1],
            ret5=[-1, -1, -1, 1],
            buy0=[1, 2, 3, 4],
            buy1=[2, 1, 1, 6],
        )
    )
    y = pd.Series([0.01, 0.03, 0.01, 0.5])
    c = contrasts(x, y)
    assert c["spread"] == pytest.approx(0.01)
    assert c["more_spread"] == pytest.approx(0)
    with pytest.raises(ValueError):
        contrasts(x, y[::-1])


def test_partial_matches_projected_ranks_including_main_effects():
    rng = np.random.default_rng(8)
    x = pd.DataFrame(rng.normal(size=(81, len(CONTROLS))), columns=CONTROLS)
    x["sh"] = rng.integers(2, size=len(x))
    x["score"] = rng.integers(5, size=len(x))
    y = pd.Series(rng.normal(size=len(x)))
    X = np.column_stack([np.ones(len(x)), x[CONTROLS].rank(), x.sh])
    z = np.column_stack([y.rank(), x.score.rank()])
    q, _ = np.linalg.qr(X)
    assert partial(x, y) == pytest.approx(np.corrcoef((z - q @ (q.T @ z)).T)[0, 1])
    with pytest.raises(ValueError):
        partial(x, y[::-1])


def test_coverage_and_gates_cannot_hide_one_bad_year():
    rows = {
        f"{year}-01-{n:02d}": dict(
            ok=True,
            thick=True,
            partial=0.03,
            ic=0.04,
            event_mean=0.02,
            other_mean=0,
            spread=0.02,
            more_spread=0.01,
            sub={},
            exit=f"{year}-02-15",
        )
        for year in [2021, 2022]
        for n in range(1, 25)
    }
    assert summarize(rows)["passed"]
    for t, r in rows.items():
        if t.startswith("2022"):
            r["spread"] = -0.001
    assert not summarize(rows)["passed"]
    for r in list(rows.values())[:9]:
        r["thick"] = False
    assert not sufficient(rows)
