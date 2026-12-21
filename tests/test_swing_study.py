from datetime import date, timedelta
from decimal import Decimal as D

import numpy as np
import pytest

from qtrade.backtest.monthly_selection import economic_label
from qtrade.backtest.swing_study import replay, select, verify
from qtrade.execution.historical_account import CorporateAction
from qtrade.execution.historical_swing import SwingAccount, costs
from qtrade.strategies.research_swing import scores

CODE = "sh.600020"
DATES = ["2021-01-04", "2021-01-05", "2021-01-06", "2021-01-07", "2021-01-08"]
EVENT = {
    "code": CODE,
    "event_id": "test",
    "announcement_date": DATES[0],
    "record_date": DATES[1],
    "ex_date": DATES[2],
    "cash_pay_date": DATES[3],
    "bonus_listing_date": DATES[4],
    "cash_per_share_before_tax": 0.1,
    "bonus_per_share": 0.2,
    "capitalization_per_share": 0,
    "share_multiplier": 1.2,
}


def bar(day, price):
    return {
        "vendor_code": CODE,
        "session_date": day,
        "adjustflag": "3",
        "vendor_is_st": "0",
        "vendor_trade_status": "1",
        "observed_activity_blocked": False,
        "amount": 100000000,
        "close": price,
        "open": price,
        "preclose": price,
        "volume": 10000000,
    }


def test_dates_and_gross_label_no_ex_day_windfall() -> None:
    assert verify([EVENT], DATES)
    with pytest.raises(ValueError):
        verify([dict(EVENT, announcement_date=DATES[2])], DATES)
    rows = {d: bar(d, 12.1 if i < 2 else 10) for i, d in enumerate(DATES)}
    held = economic_label(CODE, *DATES[:3], DATES, rows, [EVENT])
    assert held["return"] == 0 and D(held["cash_receivable"]) == D(".1")
    new = economic_label(CODE, *DATES[1:4], DATES, rows, [EVENT])
    assert new["return"] == 0 and not new["actions"]
    assert economic_label(CODE, *DATES[:3], DATES, rows, [EVENT], DATES[2])["return"] is None


def test_receivable_lock_and_t1() -> None:
    ledger = SwingAccount(D(10000), [CorporateAction.from_event(EVENT)])
    ledger.begin_day(DATES[1])
    ledger.trade(CODE, "buy", 100, D("12.1"))
    assert ledger.available(CODE) == 0
    ledger.close_day()
    before = ledger.cash
    ledger.begin_day(DATES[2])
    assert ledger.cash == before and ledger.receivables == 10
    assert ledger.available(CODE) == 100 and ledger.quantity(CODE) == 120
    ledger.close_day()
    ledger.begin_day(DATES[3])
    ledger.close_day()
    assert ledger.cash == before + 10 and ledger.receivables == 0
    ledger.begin_day(DATES[4])
    assert ledger.available(CODE) == 120 and ledger.tax_reserve == 6


def test_costs_and_retry() -> None:
    assert costs("2021-12-01", D(100000), "sell") == dict(
        commission=10, slippage=15, stamp=100, transfer=2
    )
    assert costs("2023-08-28", D(100000), "sell")["stamp"] == 50
    tape = {d: {CODE: bar(d, 10)} for d in DATES}
    tape[DATES[2]][CODE].update(open=9, close=9)
    plans = {DATES[0]: [CODE], DATES[1]: []}
    acc, log = replay(tape, [], {}, DATES, DATES[0], DATES[-1], plans)
    assert acc["cycles"] == 1 and acc["retry"] == 1
    assert log["attempts"][1]["reason"] == "opening_price_limit_queue_unknown"
    assert acc["net"] == pytest.approx(-sum(acc["costs"].values()))
    blocked, _ = replay(tape, [], {CODE: DATES[2]}, DATES, DATES[0], DATES[-1], plans)
    assert "invalid" in blocked


def test_ex_date_signal_and_no_future_terms() -> None:
    dates = [(date(2020, 1, 1) + timedelta(days=i)).isoformat() for i in range(241)]
    history = [{CODE: bar(d, 12.1 if d != dates[-1] else 10)} for d in dates]
    event = dict(EVENT, ex_date=dates[-1], announcement_date=dates[-2])
    index = np.arange(241) + 100
    past = {(CODE, dates[-1]): event}
    a = scores(history, [CODE], past, index, {})
    assert a.loc[CODE, "low_vol"] == pytest.approx(0, abs=1e-12)
    assert a.loc[CODE, "yield"] == pytest.approx(0.1 / 1.2 / 10)
    assert a.loc[CODE, "day_night"] == pytest.approx(0, abs=1e-12)
    future = past | {(CODE, "2024-01-01"): dict(event, cash_per_share_before_tax=100)}
    assert a.equals(scores(history, [CODE], future, index, {}))


def test_no_reranking_and_final_precision() -> None:
    def arm(sharpe):
        return {
            "account": {
                "net": 1,
                "return": 0.1,
                "net_bp": 30,
                "buy_days": 25,
                "cycles": 46,
                "drawdown": 0.05,
                "sharpe": sharpe,
                "daily_net": {"ci95": [1, 2]},
            },
            "prediction": {k: {"mean": 0.01, "ci95": [0.001, 0.02]} for k in ("ic", "top", "lift")},
        }

    arms = {"baseline": {"account": {"return": 0, "net_bp": -1}}, "a": arm(2), "b": arm(3)}
    assert select("train", arms, ["a", "b"]) == ["b", "a"]
    arms["a"]["account"]["sharpe"] = 5
    assert select("validation", arms, ["b", "a"]) == ["b"]
    arms["b"]["prediction"]["lift"]["ci95"][0] = -0.01
    assert not select("review", arms, ["b"])
