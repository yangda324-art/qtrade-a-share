import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.elastic_attribution import STYLES
from qtrade.backtest.elastic_selection import assess_year, match, targets, verdict


def panel() -> pd.DataFrame:
    rng = np.random.default_rng(8217)
    return pd.DataFrame(rng.normal(size=(30, 4)), columns=STYLES)


def test_shared_names_cancel_and_style_only_signal_has_no_residual():
    x = panel()
    y = x.total * 0.001 + x.Price_Chg20D * 0.01
    choice = {"ols": list(range(20)), "elastic": list(range(10, 30))}
    a, rows = targets(x, y, choice)
    assert a["overlap"] == 10
    assert a["spread"] == pytest.approx((y[20:].mean() - y[:10].mean()) / 2)
    assert a["residual"] == pytest.approx(0)
    assert (rows.loc[rows.ols & rows.elastic, "contribution"] == 0).all()
    choice["elastic"] = choice["ols"][::-1]
    b, _ = targets(x, y, choice)
    assert b["spread"] == 0 and b["elastic_only"] is None
    with pytest.raises(ValueError):
        targets(x, y.iloc[::-1], choice)
    with pytest.raises(ValueError):
        targets(x, y, choice | {"ols": [0] * 20})


def leg(m: str, base: float, gain: float, charge: float, *, when: str = "night") -> dict:
    return dict(
        signal="2024-01-02",
        date="2024-01-03",
        leg=when,
        model=m,
        code="A",
        basis=base,
        price=gain,
        dividend=0,
        tax=0,
        cost=-charge,
        net=gain - charge,
        market=0,
        size=0,
        reversal=0,
        residual=gain,
        outside=0,
    )


def test_different_funding_only_is_not_selection():
    book = pd.DataFrame([leg("ols", 100, 12, 1), leg("elastic", 500, 60, 5)])
    a, _ = match(book)
    assert a.common.item() == 100 and a.matched.item() == 0
    assert a.unmatched.item() == pytest.approx(44)
    assert a.full_charges.item() == pytest.approx(-4)


def test_leg_specific_bases_dividend_and_single_sided_capital():
    book = pd.DataFrame(
        [
            leg("ols", 200, 20, 2),
            leg("elastic", 100, 15, 2),
            leg("ols", 100, -5, 0, when="day"),
            leg("elastic", 300, -12, 3, when="day"),
        ]
    )
    book.loc[0, ["price", "dividend", "tax", "net"]] = [15, 5, -1, 17]
    a, b = match(book)
    assert a.matched.sum() == pytest.approx(4.5)
    assert a.unmatched.sum() == pytest.approx(-18.5)
    assert b.matched.item() == pytest.approx(4.5)
    single, _ = match(book.iloc[:3])
    assert single.loc[single.leg == "day", "matched"].item() == 0
    assert single.loc[single.leg == "day", "unmatched"].item() == 5
    with pytest.raises(ValueError):
        match(pd.concat([book, book]))
    book.loc[1, "signal"] = "2024-01-01"
    with pytest.raises(ValueError):
        match(book)


def test_gates_require_consistency_after_removing_the_best_period():
    def periods(year):
        return pd.DataFrame(
            dict(spread=0.02, matched=120.0, residual=0.001),
            index=[f"{year}-{j:02}-01" for j in range(1, 12)],
        )

    f = periods("2024")
    good = assess_year(f, "2024")
    assert good["passed"] and good["p"] == 1 / 64
    bad = assess_year(f.assign(residual=[0.5] + [0.001] * 5 + [-0.01] * 5), "2024")
    assert bad["tests"]["residual"]["wins"] == 6
    assert bad["gates"]["matched"] and not bad["passed"]
    assert verdict({"2023": good, "2024": bad}) == "insufficient"
    assert verdict({"2023": bad, "2024": good}) == "2024_only"
    assert verdict({"2023": good, "2024": good}) == "cross_year"
    with pytest.raises(ValueError):
        assess_year(f, "2023")
    with pytest.raises(ValueError):
        assess_year(f.iloc[:-1], "2024")
    with pytest.raises(ValueError):
        verdict({"2024": good})
