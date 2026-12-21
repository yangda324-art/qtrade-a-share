from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, time
from decimal import Decimal as D

import numpy as np
import pytest

from qtrade.backtest.etf_bos_participation import UnresolvedExit
from qtrade.backtest.etf_risk_budget import BUY, SELL, comparison, simulate
from qtrade.data.research_etf_flow import FlowBar
from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI

BAND = D(9), D(11)


def _session() -> list[FlowBar]:
    return [
        FlowBar(
            datetime.combine(date(2026, 7, 1), t, SHANGHAI),
            D(10),
            D(10),
            D(10),
            D(10),
            2000000,
            D(20000000),
        )
        for t in BAR_ENDS
    ]


def test_sizing_keeps_idle_cash_in_equity_and_correct_clock() -> None:
    bars = _session()
    ledger = simulate(tuple(bars), BAND, D(100000), 20000, 0.5)
    (t,) = ledger.trades
    assert t["entry"]["quantity"] == 4900
    assert t["fees"] == 10 and t["slippage"] == D("14.70")
    assert ledger.marks[0] == D(100000)
    assert ledger.cash == ledger.marks[-1] == D("99975.30")
    assert t["signal_end"].time() == time(10, 30)
    assert t["entry_end"].time() == time(10, 35)
    assert t["exit_end"].time() == time(11)
    assert t["sales"][0]["end"] == bars[SELL].end
    assert simulate(tuple(bars), BAND, D(30000), 20000, 0.5).trades[0]["budget"] == D(30000)


def test_size_retries_and_unresolved_exits() -> None:
    b = _session()
    b[BUY] = replace(b[BUY], volume=80000, amount=D(800000))
    b[SELL] = replace(b[SELL], volume=6000, amount=D(60000))
    ledger = simulate(tuple(b), BAND, D(100000), 1000, 0.7)
    (t,) = ledger.trades
    assert t["requested"] == 1000 and t["entry"]["quantity"] == 800
    assert [s["fill"]["quantity"] for s in t["sales"]] == [300, 500]
    assert t["fees"] == 15
    assert ledger.cash == D(100000) + t["net"]
    for i in range(SELL, len(b)):
        b[i] = replace(b[i], volume=100, amount=D(1000))
    with pytest.raises(UnresolvedExit):
        simulate(tuple(b), BAND, D(100000), 1000, 0.7)
    with pytest.raises(ValueError):
        simulate(tuple(b), BAND, D(100000), 1000, 1.1)
    assert simulate(tuple(b), BAND, D(100000), 0, 0.7).cash == 100000


def test_lower_volatility_alone_is_insufficient() -> None:
    static = {
        "total_return": -0.02,
        "max_drawdown": -0.04,
        "annual_volatility": 0.3,
        "sharpe": -0.5,
    }
    dynamic = {
        "total_return": -0.01,
        "max_drawdown": -0.02,
        "annual_volatility": np.float64(0.2),
        "sharpe": np.float64(-0.2),
    }
    result = comparison(
        {
            "static": {"metrics": static, "daily_risk_bp": 5},
            "dynamic": {"metrics": dynamic, "daily_risk_bp": 6},
        }
    )
    assert result["volatility"] and result["drawdown"] and not result["risk_per_buy"]
    assert all(isinstance(v, bool) for v in result.values())
