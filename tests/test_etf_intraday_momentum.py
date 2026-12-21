from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime
from decimal import Decimal as D
from math import log

import numpy as np
import pytest

from qtrade.backtest.etf_bos_participation import Basket, UnresolvedExit
from qtrade.backtest.etf_intraday_momentum import exit_reserve, replay_day
from qtrade.backtest.etf_momentum_stats import study
from qtrade.data.research_etf_flow import FlowBar
from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI
from qtrade.strategies.etf_intraday_momentum import Opening, observe
from scripts.run_etf_intraday_momentum import decision

CASH = D(100000)
BAND = (D("9"), D("11"))


def session() -> list[FlowBar]:
    return [
        FlowBar(
            datetime.combine(date(2026, 2, 2), t, SHANGHAI),
            D(10),
            D(10),
            D(10),
            D(10),
            2000000,
            D(20000000),
        )
        for t in BAR_ENDS
    ]


def test_morning_excludes_overnight_from_rv_and_future_from_all_features() -> None:
    bars = session()
    reference = Opening.measure(tuple(bars[:6]))
    assert reference.volatility == 0
    equal = observe(D("9.9"), reference, [reference] * 20)
    assert equal.momentum_bp == equal.overnight_bp > 0
    assert equal.decisions() == {
        "daily": True,
        "momentum": True,
        "volume": False,
        "volatility": False,
        "joint": False,
    }
    bars[5] = replace(bars[5], high=D("10.1"), close=D("10.1"), volume=3000000)
    now = Opening.measure(tuple(bars[:6]))
    signal = observe(D("10"), now, [reference] * 20)
    assert now.volatility == pytest.approx(log(1.01))
    assert now.volume == 13000000
    assert signal.opening_bp == signal.momentum_bp == 100
    assert all(signal.decisions().values())
    assert not observe(D("10.1"), now, [reference] * 20).decisions()["joint"]
    bars[6] = replace(bars[6], volume=1, close=D(99))
    assert Opening.measure(tuple(bars[:6])) == now
    with pytest.raises(ValueError):
        Opening.measure(tuple(bars[1:7]))
    with pytest.raises(ValueError):
        observe(D("10"), now, [reference] * 19)


def test_sizing_and_timed_exit() -> None:
    bars = session()
    cap = exit_reserve([2000000] * 19 + [99000])
    assert cap == 900
    bars[-6] = replace(bars[-6], volume=80500, amount=D("797755"), low=D("9.9"))
    bars[-2] = replace(bars[-2], volume=6000, amount=D("60000"))
    day = replay_day(tuple(bars), BAND, CASH, cap, active=True)
    (trade,) = day.trades
    assert trade["requested"] == 900
    assert trade["order_at"] == bars[-7].end and trade["entry_end"] == bars[-6].end
    assert trade["entry"]["quantity"] == 800 and trade["entry"]["price"] == D("9.91")
    assert [s["fill"]["quantity"] for s in trade["sales"]] == [300, 500]
    assert trade["gross"] == 72 and trade["fees"] == 15
    assert trade["slippage"] == D("0.00015") * (7928 + 8000)
    assert day.positions[-7:] == [0, 8000, 8000, 8000, 8000, 5000, 0]
    assert day.cash == CASH + trade["net"] == day.marks[-1]
    basket = Basket(tuple(b.end for b in bars))
    basket.add("ETF", 0, tuple(bars), day)
    assert basket.report(1)["net"] == trade["net"]


def test_non_trading_and_no_fictional_exit() -> None:
    bars = session()
    assert replay_day(tuple(bars), BAND, CASH, 500, active=False).marks == [CASH] * 48
    assert replay_day(tuple(bars), BAND, CASH, 0, active=True).skips == {"exit_reserve": 1}
    bars[-1] = replace(bars[-1], volume=100, amount=D(1000))
    bars[-2] = replace(bars[-2], volume=100, amount=D(1000))
    with pytest.raises(UnresolvedExit):
        replay_day(tuple(bars), BAND, CASH, 500, active=True)
    bars[-6] = replace(bars[-6], amount=D(1))
    assert replay_day(tuple(bars), BAND, CASH, 500, active=True).skips == {"no_reliable_vwap": 1}


def test_predictors_are_frozen_even_if_test_slope_reverses() -> None:
    rng = np.random.default_rng(110)
    days = tuple(str(i) for i in range(30))
    symbols = ["X", "Y"]
    rows = []
    for j, symbol in enumerate(symbols):
        for i, day in enumerate(days):
            m = rng.normal()
            overnight = rng.normal()
            rows.append(
                dict(
                    symbol=symbol,
                    name=symbol,
                    day=day,
                    group="fixed",
                    momentum_bp=m,
                    overnight_bp=overnight,
                    opening_bp=m - overnight,
                    high_volume=i % 2 == 0,
                    high_volatility=i % 3 == 0,
                    tail_bp=j + 2 * m,
                )
            )
    fit = study(rows, symbols, days, None)
    assert fit["slope"]["ci95"] == pytest.approx([2, 2])
    assert fit["r2"]["base"]["value"] == pytest.approx(1)
    for r in rows:
        r["tail_bp"] -= 4 * r["momentum_bp"]
    test = study(rows, symbols, days, fit["training"])
    assert test["slope"]["value"] == pytest.approx(-2)
    assert test["r2"]["base"]["value"] < 0
    assert "training" not in test
    with pytest.raises(ValueError, match="Incomplete"):
        study(rows[:-1], symbols, days, fit["training"])


def test_smaller_loss_is_not_a_pass() -> None:
    positive = {"ci95": [0.1, 1], "value": 0.3}
    row = {
        "stats": {"r2": {"extended": positive}, "relative_gain": positive},
        "accounts": {"momentum": {"net": -9}, "joint": {"net": 10, "daily_mean_net": positive}},
        "daily_joint_minus_momentum": positive,
    }
    assert all(decision(row, row).values())
    row["accounts"]["joint"]["net"] = -2
    assert not decision(row, row)["trading_improvement"]
    row["stats"]["relative_gain"] = {"ci95": [-0.1, 0.2], "value": 0.01}
    assert not decision(row, row)["predictive_improvement"]
