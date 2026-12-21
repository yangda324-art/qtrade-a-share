from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime
from decimal import Decimal as D

import pytest

from qtrade.backtest.etf_reversal_gate import confirmed, observation, outcomes, study
from qtrade.data.research_etf_flow import FlowBar
from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI
from qtrade.strategies.etf_peer_momentum import PEERS


def bar(idx: int, op: D, close: D) -> FlowBar:
    at = datetime.combine(date(2026, 2, 2), BAR_ENDS[idx], SHANGHAI)
    return FlowBar(at, op, max(op, close), min(op, close), close, 1000, (op + close) * 500)


def test_primary_label_is_independent_of_sentinel_close() -> None:
    mark = bar(5, D("10"), D("10.5"))
    first = bar(6, D("10"), D("10.1"))
    second = bar(7, D("10.1"), D("10.2"))
    row = outcomes(mark, first, second)
    assert row["boundary"] + row["within"] == pytest.approx(row["shared"])
    assert row["shared"] < 0 and row["disjoint"] == 100
    assert row["within"] != row["disjoint"]
    changed = outcomes(bar(5, D(10), D("9.9")), first, second)
    for key in ("disjoint", "delayed", "vwap"):
        assert changed[key] == row[key]
    assert outcomes(mark, replace(first, amount=D(1)), second)["vwap"] is None
    with pytest.raises(ValueError):
        outcomes(mark, second, first)


def test_rankings_do_not_see_the_next_two_bars() -> None:
    theme = "tech"
    series = {
        s: tuple(bar(i, D(10), D(10) + (D(j) / 100 if i == 5 else 0)) for i in range(8))
        for j, s in enumerate(PEERS[theme])
    }
    old = observation(theme, "2026-02-02", series)
    symbol = PEERS[theme][0]
    series[symbol] = (*series[symbol][:6], bar(6, D(10), D(11)), bar(7, D(11), D(9)))
    new = observation(theme, "2026-02-02", series)
    assert old["labels"] != new["labels"]
    for key in ("leaders", "laggards", "moves", "relative"):
        assert new[key] == old[key]
    with pytest.raises(ValueError):
        observation(theme, "2026-02-03", series)


@pytest.mark.parametrize("real_reversal", [False, True])
def test_boundary_only_does_not_trigger_second_stage(real_reversal: bool) -> None:
    days = tuple(str(i) for i in range(20))
    rows = []
    for theme, symbols in PEERS.items():
        for day in days:
            series = {}
            for j, symbol in enumerate(symbols):
                shock = D(j) / 100
                start = D(10)
                # The closing distortion vanishes at the very next open.
                rebound = -shock if real_reversal else shock / 10
                series[symbol] = (
                    *(bar(i, start, start) for i in range(5)),
                    bar(5, start, start + shock),
                    bar(6, start, start + rebound),
                    bar(7, start, start - rebound),
                )
            item = observation(theme, "2026-02-02", series)
            item["day"] = day
            if theme == "tech" and day == "2":
                item["labels"][symbols[0]]["vwap"] = None
            if theme == "health" and day == "3":
                item["skip"] = "cutoff_tie"
            rows.append(item)
    report = study(rows, days)
    assert report["results"]["shared"]["paired"]["ic"]["value"] == pytest.approx(-1)
    assert report["results"]["disjoint"]["days"] == 19
    assert report["results"]["vwap"]["days"] == 18
    assert report["confirmed"] is real_reversal
    assert report["matched_etf_days"] == 19 * 16
    with pytest.raises(ValueError, match="Unpaired"):
        study(rows[:-1], days)


def test_uncertainty_and_weak_leg_both_matter() -> None:
    positive = {"value": 1}
    stats = {"weak_minus_mean": positive, "weak_minus_strong": positive}
    for interval in (None, [-0.3, 0], [-0.4, 0.2]):
        assert not confirmed({**stats, "ic": {"ci95": interval}})
    stats["ic"] = {"ci95": [-0.4, -0.1]}
    assert confirmed(stats)
    assert not confirmed({**stats, "weak_minus_mean": {"value": -1}})
