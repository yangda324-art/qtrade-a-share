from dataclasses import replace
from datetime import date, datetime
from decimal import Decimal as D

import numpy as np
import pytest

from qtrade.backtest.etf_bos_participation import UnresolvedExit
from qtrade.backtest.etf_ten import Book, prediction, screen
from qtrade.data.research_etf_flow import BAR_ENDS, SHANGHAI, FlowBar
from qtrade.strategies.etf_ten import DEFENSIVE, NAMES, SLOTS, signals


def test_signal_times_and_nonoverlapping_slices() -> None:
    assert [BAR_ENDS[k - 1].strftime("%H:%M") for k in SLOTS] == [
        "10:00",
        "10:45",
        "13:30",
        "14:10",
    ]
    for k in SLOTS:
        assert (k - 6) // 24 == (k + 8) // 24
        assert (
            BAR_ENDS[k + 1].hour * 60
            + BAR_ENDS[k + 1].minute
            - BAR_ENDS[k - 1].hour * 60
            - BAR_ENDS[k - 1].minute
        ) == 10


def test_no_future_candle_or_label_in_any_signal() -> None:
    rng = np.random.default_rng(49)
    symbols = sorted(DEFENSIVE) + ["X", "Y", "Z"]
    groups = ["b"] * 5 + ["cross_border_equity"] * 3
    c = rng.uniform(10, 11, (23, 4, len(symbols), 6, 6))
    c[..., 1] = 11
    c[..., 2] = 10
    c[..., 5] = c[..., 4] * c[..., 3]
    y = rng.normal(1, 2, c.shape[:3])
    a = signals(c, y, symbols, groups)
    c[20, 1:] *= 3
    c[21:] *= 2
    y[20:] = -1e6
    b = signals(c, y, symbols, groups)
    assert tuple(a) == NAMES and len(a) == 10
    for k in a:
        np.testing.assert_array_equal(a[k][0, 0], b[k][0, 0])
    assert not b["clock"][1].any()


def test_control_matches_instrument_and_slot_not_the_whole_market() -> None:
    y = np.tile([[[-1.0, 10.0], [8.0, 200.0]]], (40, 1, 1))
    mask = np.zeros_like(y, dtype=bool)
    mask[::2, 0, 1] = True
    assert prediction(mask, y)["lift_bp"]["value"] == 0
    y[::2, 0, 1] += 2
    result = prediction(mask, y)
    assert result["signals"] == 20
    assert result["matched_bp"] == 11 and result["lift_bp"]["value"] == 1
    assert prediction(~np.ones_like(mask), y) == {"signals": 0}


def bars() -> list[FlowBar]:
    return [
        FlowBar(
            datetime.combine(date(2026, 2, 3), t, SHANGHAI),
            D(10),
            D(10),
            D(10),
            D(10),
            100000,
            D(1000000),
        )
        for t in BAR_ENDS
    ]


def test_multi_entry_no_free_cash_and_partial_exit_retries() -> None:
    day = bars()
    day[13] = replace(day[13], volume=10000, amount=D(100000))
    book = Book(1)
    cash, trades = book.run_day(
        0, D(100000), tuple(day), (D(9), D(11)), [2000] * 4, np.ones(4, dtype=bool)
    )
    summary = book.report(1, 4)
    assert summary["retried_exits"] == 1 and summary["trades"] == 4
    assert [t["signal_end"] for t in trades] == [day[s - 1].end for s in SLOTS]
    assert summary["fees"] == 45 and summary["slippage"] == 12
    assert cash == D(99943)
    assert summary["net"] == -57
    assert summary["annual_vol"] is None and summary["sharpe"] is None
    assert all(t["entry_end"] > t["order_at"] > t["signal_end"] for t in trades)


def test_no_overlapping_buy_no_ignored_unfilled_exit() -> None:
    day = bars()
    for i in range(13, 17):
        day[i] = replace(day[i], volume=0, amount=D(0))
    book = Book(1)
    book.run_day(0, D(100000), tuple(day), (D(9), D(11)), [1000] * 4, np.ones(4, dtype=bool))
    assert book.report(1, 4)["skips"] == {"prior_exit": 1}
    for i in range(45, 48):
        day[i] = replace(day[i], volume=0, amount=D(0))
    with pytest.raises(UnresolvedExit):
        Book(1).run_day(0, D(100000), tuple(day), (D(9), D(11)), [1000] * 4, np.ones(4, dtype=bool))


def test_validation_does_not_rerank_and_review_needs_both_bounds() -> None:
    def record(sharpe):
        return {
            "prediction": {"mean_bp": 9, "lift_bp": {"value": 3, "ci95": [1, 6]}},
            "account": {
                "sharpe": sharpe,
                "return": 0.01,
                "trades": 40,
                "net": 3,
                "active_days": 30,
                "net_bp": 4,
                "drawdown": 0.07,
                "daily_net": {"ci95": [1, 2]},
            },
        }

    results = {
        "always": {"account": {"return": 0.001, "net_bp": 1}},
        "a": record(2),
        "b": record(4),
        "c": record(3),
    }
    assert screen("train", results, ["a", "b", "c"]) == ["b", "c"]
    results["c"]["account"]["sharpe"] = 5
    assert screen("validation", results, ["b", "c"]) == ["b"]
    assert screen("review", results, ["b"]) == ["b"]
    results["b"]["account"]["daily_net"]["ci95"] = [-0.01, 5]
    assert not screen("review", results, ["b"])
