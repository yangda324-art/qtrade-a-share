from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.elastic_attribution import (
    PARTS,
    contrast,
    decompose,
    ledger_rows,
    split,
    state,
    stress,
)
from qtrade.backtest.swing_study import START


def fixture():
    days = [f"2023-01-0{i}" for i in range(2, 7)]
    tape = {
        d: {"a": {"open": op, "close": cl}, "b": {"open": 5, "close": 6}}
        for d, (op, cl) in zip(days, [(10, 10), (10, 11), (6, 6), (7, 7), (8, 8)], strict=True)
    }

    def fill(i, c, side, q):
        return dict(
            date=days[i],
            kind="fill",
            side=side,
            code=c,
            quantity=q,
            notional=q * tape[days[i]][c]["open"],
            fee=1,
            costs={"fee": 1},
        )

    events = [
        fill(1, "a", "buy", 100),
        dict(
            date=days[2],
            kind="ex_entitlement",
            code="a",
            recorded_quantity=100,
            fractional_claim="0",
            whole_shares=100,
            cash_receivable=10,
            tax_reserve=2,
        ),
        fill(3, "a", "sell", 200),
        fill(3, "b", "buy", 100),
        dict(date=days[4], kind="dividend_paid", code="a", cash=10),
        fill(4, "b", "sell", 100),
    ]
    marks = [
        dict(date=d, net_assets=int(START) + net, market_value=mv, receivables=recv)
        for d, net, mv, recv in zip(
            days, [0, 99, 207, 505, 404], [0, 1100, 1200, 600, 0], [0, 0, 10, 10, 0], strict=True
        )
    ]
    return dict(marks=marks, journal=events), days, tape


def test_split_overnight_fees_and_ex_dividend_no_duplicate():
    ledger, days, tape = fixture()
    rows = ledger_rows(ledger, days, days[::2], tape)
    assert rows.net.sum() == 404
    assert rows.groupby("signal").net.sum().to_dict() == {days[0]: 406, days[2]: -2}
    assert rows.dividend.sum() == 10
    assert rows.tax.sum() == -2
    assert rows.cost.sum() == -4
    assert rows.loc[rows.date == days[3], "net"].tolist() == [199, 99]


def test_bad_nav_and_rights_fail():
    ledger, days, tape = fixture()
    broken = deepcopy(ledger)
    broken["marks"][1]["net_assets"] += 0.01
    with pytest.raises(ValueError, match="Ledger difference"):
        ledger_rows(broken, days, days[::2], tape)
    ledger["journal"][1]["whole_shares"] = 0
    with pytest.raises(ValueError):
        ledger_rows(ledger, days, days[::2], tape)


def test_overlapping_style_split_is_additive_and_symmetric():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(35, 4))
    x[:, 2] += x[:, 0] * 2
    y = x[:, [0, 1]] * 0.01 + 0.02
    z = split(x, y)
    assert np.allclose(z["market"] + z["size"] + z["reversal"] + z["residual"], y)
    assert np.allclose(z["residual"], 0)
    assert np.allclose(z["size"], split(x[:, [2, 3, 0, 1]], y)["reversal"])
    assert np.allclose(z["size_first"] + z["reversal_last"], z["size"] + z["reversal"])
    with pytest.raises(ValueError):
        split(np.ones_like(x), y)


def test_off_pool_holding_not_misclassified():
    ledger, days, tape = fixture()
    rows = ledger_rows(ledger, days, days[::2], tape)
    cols = ["total", "float", "Price_Chg20D", "Price_Chg120D"]
    x = pd.DataFrame(
        np.random.default_rng(5).normal(size=(6, 4)), columns=cols, index=list("acdefg")
    )
    for bars in tape.values():
        bars.update({c: dict(open=1, close=1) for c in "cdefg"})
    action = {("a", days[2]): dict(share_multiplier=2, cash_per_share_before_tax=0.1)}
    f, _ = decompose(rows, {d: x for d in days[::2]}, days, tape, action)
    assert np.allclose(f[PARTS].sum(axis=1), f.net)
    other = f[f.code == "b"]
    assert other.outside.abs().sum() == 200
    assert other.total.isna().all()


def test_known_market_labels_and_concentration():
    x = np.zeros((240, 3))
    x[:, 0] = np.arange(240) % 2 * 0.01
    x[-20:, 1:] = 0.001
    regime = state(x)
    assert regime["up"] and regime["broad"] and regime["breadth"] == 1
    rows = []
    for m, c, p in [("ols", "a", 20), ("elastic", "b", 40)]:
        rows.append(
            dict(
                model=m,
                code=c,
                net=p,
                price=p,
                dividend=0,
                market=p,
                size=0,
                reversal=0,
                residual=0,
                outside=0,
                tax=0,
                cost=0,
                size_first=0,
                size_last=0,
                reversal_first=0,
                reversal_last=0,
            )
        )
    gap = contrast(pd.DataFrame(rows), "code")
    assert stress(gap, ["b"])["remaining"] == -20
    with pytest.raises(ValueError):
        stress(gap, ["a", "a"])
