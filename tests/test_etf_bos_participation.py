from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal as D

import pytest

from qtrade.backtest.etf_bos_participation import Basket, UnresolvedExit, replay_day
from qtrade.data.research_etf_flow import FlowBar
from qtrade.data.research_etf_minutes import SHANGHAI
from qtrade.execution.etf_participation import buy_intent, settle
from qtrade.strategies.research_etf_bos import BosSignal

CASH = D("100000")
BAND = (D("9"), D("11"))


def bar(clock: str, price="10", volume=2_000_000, *, high=None, low=None, close=None) -> FlowBar:
    end = datetime.fromisoformat("2026-02-02T" + clock).replace(tzinfo=SHANGHAI)
    return FlowBar(
        end,
        D(price),
        D(high or price),
        D(low or price),
        D(close or price),
        volume,
        D(price) * volume,
    )


def intent(b: FlowBar) -> BosSignal:
    return BosSignal(
        b.end,
        b.end - timedelta(minutes=10),
        b.end - timedelta(minutes=5),
        D("9.98"),
        b.close,
        (5_000_000, 3_000_000, b.volume),
    )


def test_order_cannot_grow_with_future_volume_or_favorable_price() -> None:
    signal = bar("10:00", volume=202_000)
    units = buy_intent(signal, CASH)
    assert units == 2_000
    for volume, expected in [(5_000_000, 2_000), (45_000, 400)]:
        fill, _ = settle(bar("10:05", "9.8", volume), "buy", units, BAND, budget=CASH)
        assert fill.quantity == expected and fill.fee == D(5)
        assert fill.slippage == fill.notional * D("0.00015")
    max_units = buy_intent(bar("10:00"), CASH)
    fill, status = settle(bar("10:05", "10.8"), "buy", max_units, BAND, budget=CASH)
    assert status == "partial" and fill.debit <= CASH and fill.quantity == 9200


def test_bar_vwap_not_open_and_partial_exit_reconciles() -> None:
    signal = bar("10:00")
    execution = FlowBar.from_audited_row(
        bar("10:05").end,
        [
            "2026-02-02",
            "20260202100500000",
            "sh.513130",
            "10.2",
            "10.3",
            "9.8",
            "10.00",
            "80500",
            "805000",
            "3",
        ],
    )
    bars = (signal, execution, bar("14:55", volume=6000), bar("15:00", "10.02"))
    ledger = replay_day(bars, (intent(signal),), BAND, CASH)
    (trade,) = ledger.trades
    assert trade["entry"]["price"] == D(10) and trade["entry"]["quantity"] == 800
    assert trade["requested"] == 9900 and trade["reason"] == "time"
    assert [s["fill"]["quantity"] for s in trade["sales"]] == [300, 500]
    assert trade["fees"] == D(15) and trade["gross"] == D(10)
    assert ledger.positions == [0, 8000, 5000, 0]
    basket = Basket(tuple(b.end for b in bars))
    basket.add("513130.SH", 0, bars, ledger)
    summary = basket.report(1)
    assert summary["metrics"]["n_fills"] == 3 and summary["metrics"]["n_trades"] == 1
    assert summary["net"] == ledger.cash - CASH == D("-7.40150")


def test_touch_only_triggers_and_unfilled_sell_is_retried() -> None:
    signal = bar("10:00")
    bars = (
        signal,
        bar("10:05"),
        bar("10:10", high="10.12", low="9.9"),
        bar("10:15", "9"),
        bar("10:20", "9.7"),
    )
    (t,) = replay_day(bars, (intent(signal),), BAND, CASH).trades
    assert t["ambiguous_stop_first"] and t["reason"] == "stop"
    assert t["trigger_known_at"] == bars[2].end
    assert t["sales"][0]["status"] == "band_queue"
    assert t["sales"][1]["fill"]["price"] == D("9.7") != t["stop"]
    with pytest.raises(UnresolvedExit) as err:
        replay_day(bars[:4], (intent(signal),), BAND, CASH)
    assert err.value.remaining == 9900


def test_entry_close_can_trigger_but_cannot_exit_at_same_bar() -> None:
    b = bar("10:00")
    bars = (b, bar("10:05", high="10.2", close="10.15"), bar("10:10", "9.98"))
    (t,) = replay_day(bars, (intent(b),), BAND, CASH).trades
    assert t["reason"] == "target" and t["exit_end"] == bars[2].end
    assert t["net"] < 0


def test_no_lunch_entry_late_entry_or_forced_fill() -> None:
    lunch, late = bar("11:30"), bar("14:45")
    bars = (lunch, bar("13:05"), late, bar("14:50"))
    day = replay_day(bars, (intent(lunch), intent(late)), BAND, CASH)
    assert day.skips == {"entry_cutoff": 1, "no_contiguous_bar": 1}
    assert day.cash == CASH
    assert settle(bar("14:55", volume=0), "sell", 100, BAND) == (None, "no_reliable_vwap")
    assert settle(bar("14:55", volume=800), "sell", 100, BAND) == (None, "below_one_lot")
    with pytest.raises(UnresolvedExit) as err:
        replay_day(
            (bar("14:40"), late, bar("14:55", volume=6000), bar("15:00", volume=0)),
            (intent(bar("14:40")),),
            BAND,
            CASH,
        )
    assert err.value.remaining == 9600
