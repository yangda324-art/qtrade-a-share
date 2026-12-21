from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, timedelta
from decimal import Decimal as D

import numpy as np
import pytest

from qtrade.backtest.etf_momentum_stats import blocks
from qtrade.backtest.etf_residual_decay import (
    BUYS,
    KEYS,
    costs,
    exits,
    labels,
    matched_event,
    passes,
    picks,
    study,
)
from qtrade.data.research_etf_flow import FlowBar
from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI
from qtrade.strategies.etf_peer_momentum import PEERS

DAY = date(2026, 3, 10)


def session(day: date) -> tuple[FlowBar, ...]:
    return tuple(
        FlowBar(
            datetime.combine(day, t, SHANGHAI), D(10), D(10), D(10), D(10), 2000000, D(20000000)
        )
        for t in BAR_ENDS
    )


def history() -> list[tuple[FlowBar, ...]]:
    return [session(DAY - timedelta(days=i)) for i in range(20, 0, -1)]


def test_grid_and_next_open() -> None:
    assert [[BAR_ENDS[j].strftime("%H:%M") for j in exits(b)] for b in BUYS] == [
        ["10:30", "11:00", "11:30", "13:30", "14:55"],
        ["11:00", "11:30", "13:30", "14:00", "14:55"],
        ["11:30", "13:30", "14:00", "14:30", "14:55"],
    ]
    with pytest.raises(ValueError):
        exits(30)
    bars = list(session(DAY))
    bars[17] = replace(bars[17], close=D("9.8"))
    bars[23] = replace(bars[23], close=D("10.1"))
    assert labels(tuple(bars), 18) == [100, 0, 0, 0, 0]


def test_same_entry_reserve_and_retry() -> None:
    bars = list(session(DAY))
    bars[18] = replace(bars[18], volume=100000, amount=D(1000000))
    bars[23] = replace(bars[23], volume=8000, amount=D(80000))
    row = matched_event(history(), tuple(bars), 18)
    assert row["signal"] == bars[17].end and row["entry"]["quantity"] == 1000
    assert row["buy_status"] == "partial"
    first = row["outcomes"]["m30"]
    assert [r["end"] for r in first["sales"]] == [bars[23].end, bars[24].end]
    assert first["fees"] == 15 and first["net"] == -18
    assert row["outcomes"]["late"]["net"] == -13
    with pytest.raises(ValueError, match="strictly earlier"):
        matched_event(history()[1:] + [tuple(bars)], tuple(bars), 18)


def test_unresolved_invalidates_whole_horizon() -> None:
    bars = list(session(DAY))
    for i in (46, 47):
        bars[i] = replace(bars[i], volume=0, amount=D(0))
    row = matched_event(history(), tuple(bars), 12)
    good = matched_event(history(), session(DAY), 12)
    assert row["entry"] == good["entry"]
    report = costs([dict(e, day="a") for e in [row, good]], ["a"], blocks(1))
    assert report["windows"]["late"]["unresolved"] == 1
    assert "net_bp" not in report["windows"]["late"]
    assert report["windows"]["m30"]["net_bp"]["value"] == pytest.approx(-5)
    bars[11] = replace(bars[11], volume=0, amount=D(0))
    assert matched_event(history(), tuple(bars), 12)["skip"] == "no_buy_lot"


def test_matched_notional_and_stop() -> None:
    symbols = [s for group in PEERS.values() for s in group]
    scores = np.arange(48).reshape(1, 3, 16)
    chosen = picks(scores, symbols)
    assert np.flatnonzero(chosen[0, 0]).tolist() == [7, 8, 14, 15]
    events = []
    for i, j in zip(*np.nonzero(chosen[0]), strict=True):
        bars = list(session(DAY))
        if j in (7, 14):
            bars[BUYS[i]] = replace(bars[BUYS[i]], volume=100000, amount=D(1000000))
        e = matched_event(history(), tuple(bars), BUYS[i])
        events.append(dict(e, day="a", symbol=symbols[j], buy=BUYS[i]))
    targets = np.repeat(scores[..., None], len(KEYS), axis=-1)
    with pytest.raises(ValueError, match="Unpaired"):
        study(["a"], symbols, scores, targets, events[:-1])
    result = study(["a"], symbols, scores, targets, events)
    assert result["price"]["late"]["equal_theme"]["ic"]["value"] == pytest.approx(1)
    row = result["execution"]["windows"]["late"]
    assert row["net_bp"]["value"] == pytest.approx(-(13 + 49.5) * 10000 / 109000)
    assert row["net_minus_m30_bp"]["value"] == 0
    assert not passes(result, "late", final=False)
    row["net_bp"]["value"] = 1
    assert passes(result, "late", final=False) and not passes(result, "late", final=True)
    row["net_p01"] = 0.1
    assert passes(result, "late", final=True)
