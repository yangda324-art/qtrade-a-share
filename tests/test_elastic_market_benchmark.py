"""Synthetic checks only. Benchmark paths must not rely on closing exposure."""

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest import elastic_market_benchmark as bm


def test_intraday_rebalance_does_not_capture_opening_gap() -> None:
    r = bm.compound(
        np.array([0.1, 0.1, 0.1]),
        np.array([-0.2, -0.2, -0.2]),
        np.array([[0, 1], [1, 0], [0.5, 0.5]]),
    )
    np.testing.assert_allclose(r, [-0.2, 0.1, 1.05 * 0.9 - 1])
    with pytest.raises(ValueError):
        bm.compound(np.array([0.1]), np.array([0.2]), np.array([[0, 1.01]]))


def test_cash_split_and_reset_are_not_double_counted() -> None:
    cap, cash, resets = bm.relatives(
        np.array([21.0, 10.0, 10.0]),
        np.array([10.0, 9.0, 10.0]),
        np.array([10.0, 9.0, 10.0]),
        np.array([2.0, 1.0, 1.0]),
        np.array([1.0, 0.0, 0.0]),
    )
    np.testing.assert_allclose(cap + cash, np.ones(3))
    assert cash[0] == pytest.approx(1 / 21)
    assert resets.tolist() == [False, True, False]
    with pytest.raises(ValueError):
        bm.relatives(*[np.zeros(1) for _ in range(5)])


def test_groups_ignore_later_share_reports_and_separate_boards() -> None:
    codes = [f"sh.6000{i:02}" for i in range(5)] + ["sh.688001", "sz.300001"]
    book = {
        c: [
            dict(
                notice="2023-02-01",
                effective="2023-02-01",
                change="2023-02-01",
                shares=i + 10,
                listed=2,
            )
        ]
        for i, c in enumerate(codes)
    }
    book[codes[0]].append(
        dict(
            notice="2023-02-03", effective="2023-02-02", change="2023-02-02", shares=10000, listed=2
        )
    )
    ids = bm.groups(codes, "2023-02-03", book, np.full(7, 5.0))
    assert ids.tolist() == [0, 1, 2, 3, 4, 10, 5]


def test_attribution_uses_value_weights_handles_missing_peers_and_fees_once() -> None:
    f = pd.DataFrame(
        dict(
            code=["a", "b"],
            basis=[300.0, 100.0],
            price=[20.0, 10.0],
            dividend=[5.0, 0.0],
            net=[23.0, 9.0],
            cost=[-1.0, -1.0],
            tax=[-1.0, 0.0],
        )
    )
    market, style, out = bm.weighted(
        np.array([1.0, 3.0, 4.0]), np.array([0.1, 0.2, -0.05]), np.array([0, 0, 5]), f, {"a": 0}
    )
    assert market == pytest.approx(0.0625)
    assert style == pytest.approx(0.75 * 0.175 + 0.25 * 0.0625)
    assert out == 100.0
    assert bm.split_pnl(f, market, style) == pytest.approx(
        dict(market=25.0, style=33.75, within=-23.75, fees=-2.0, tax=-1.0)
    )
    with pytest.raises(ValueError, match="Segment"):
        bm.split_pnl(f.assign(net=0), market, style)


def test_drawdown_includes_opening_balance() -> None:
    metrics = bm.performance(np.array([-0.1, -0.1, 0.5]))
    assert metrics["drawdown"] == pytest.approx(0.19)
    assert metrics["total"] == pytest.approx(0.215)
