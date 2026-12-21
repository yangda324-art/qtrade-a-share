from dataclasses import replace
from datetime import date, datetime
from decimal import Decimal as D

import numpy as np
import pytest

from qtrade.backtest.etf_bos_participation import UnresolvedExit
from qtrade.backtest.etf_pool import capacity, replay, shared_budget
from qtrade.data.research_etf_flow import BAR_ENDS, SHANGHAI, FlowBar
from qtrade.strategies.etf_pool import GROUP, NAMES, THEMES, representatives, signals


def test_selection_uses_only_liquidity_of_eligible_members_and_ties_by_code() -> None:
    symbols = list(GROUP)
    assert len(symbols) == 35 and len(THEMES) == 12
    mask = np.ones((1, 2, 35), dtype=bool)
    q = np.ones_like(mask, dtype=float)
    top = symbols.index("513060.SH")
    q[:, :, top] = 5
    mask[:, 1, top] = False
    selected = representatives(mask, q, symbols)
    for row in selected[0]:
        assert row.sum() == 12
        assert {GROUP[symbols[k]] for k in np.flatnonzero(row)} == set(THEMES)
    assert selected[0, 0, top] and selected[0, 1, symbols.index("159316.SZ")]
    assert not representatives(~np.ones_like(mask), q, symbols).any()


def test_history_and_clocks() -> None:
    c = np.full((23, 2, 35, 6, 6), 10.0)
    c[..., 5] = 100
    c[21, :, :, -1, 3] = 11
    c[21, :, :, :, 5] *= 3
    h = np.zeros(c.shape[:3])
    h[20, 1] = 0.03
    late = np.zeros((23, 35))
    late[20] = -0.02
    trend = np.zeros_like(late)
    a, q = signals(c, h, late, trend, list(GROUP))
    assert tuple(a) == NAMES and len(a) == 10
    assert (q[0] == 600).all()
    assert a["attention"][0].all()
    assert not a["skew"].any()
    for key in ("late_rebound", "half_session"):
        assert a[key][0, 0].all() and not a[key][0, 1].any()
    c[21, 1] *= 2
    c[22] = 100
    h[21:] = 0.04
    late[21:] = -0.05
    trend[21:] = 0.10
    b, q2 = signals(c, h, late, trend, list(GROUP))
    assert b["half_session"][0, 1].all()
    for key in NAMES:
        np.testing.assert_array_equal(a[key][0, 0], b[key][0, 0])
    np.testing.assert_array_equal(q[0], q2[0])


def test_budget_caps_and_no_double_count() -> None:
    assert shared_budget(["gold"]) == [350000]
    all_themes = list(THEMES)
    budget = shared_budget(all_themes)
    assert sum(budget) <= 2800000
    assert sum(x for x, g in zip(budget, all_themes, strict=True) if g.startswith("hk_")) == 1050000
    with pytest.raises(ValueError):
        shared_budget(["gold", "gold"])


def bars() -> list[FlowBar]:
    return [
        FlowBar(
            datetime.combine(date(2026, 2, 3), t, SHANGHAI),
            D(10),
            D(10),
            D(10),
            D(10),
            5000000,
            D(50000000),
        )
        for t in BAR_ENDS
    ]


def simulate(day, *, cap=40000, fixed=False):
    records = []
    mask = np.zeros((1, 2, 35), dtype=bool)
    mask[:, :, 0] = True
    books = replay(
        mask,
        ["2026-02-03"],
        list(GROUP),
        [[tuple(day)]] * 35,
        [[(D(9), D(11))]] * 35,
        np.full(mask.shape, cap),
        records.append,
        fixed=fixed,
    )
    return books, records


def test_matched_entry_and_marks() -> None:
    books, records = simulate(bars())
    assert books[75]["buy"] == books[30]["buy"] == 698000
    assert books[75]["net"] == books[30]["net"] == -349
    assert books[75]["exposure"] == pytest.approx(2.5 * books[30]["exposure"])
    assert records[0]["signal"].strftime("%H:%M") == "10:00"
    assert records[0]["order_at"].strftime("%H:%M") == "10:05"
    assert records[0]["30"]["exit_end"].strftime("%H:%M") == "10:40"
    assert records[1]["75"]["exit_end"].strftime("%H:%M") == "14:55"
    fixed, _ = simulate(bars(), fixed=True)
    assert list(fixed) == [30] and fixed[30]["buy"] == 198000


def test_reserves_skips_partial_and_retries() -> None:
    prior = bars()
    prior[13] = replace(prior[13], volume=12000)
    prior[14] = replace(prior[14], volume=10000)
    assert capacity([tuple(prior)] * 20, 6) == 200
    skipped, _ = simulate(bars(), cap=0)
    assert skipped[75]["skips"] == {"exit_reserve": 2}
    day = bars()
    day[7] = replace(day[7], volume=100000, amount=D(1000000))
    day[22] = replace(day[22], volume=10000, amount=D(100000))
    books, log = simulate(day)
    assert books[75]["partial_buys"] == books[30]["partial_buys"] == 1
    assert books[75]["retried_exits"] == 1 and books[30]["retried_exits"] == 0
    assert log[0]["75"]["net"] == log[0]["30"]["net"] - 5
    for k in (46, 47):
        day[k] = replace(day[k], volume=0, amount=D(0))
    with pytest.raises(UnresolvedExit):
        simulate(day)
