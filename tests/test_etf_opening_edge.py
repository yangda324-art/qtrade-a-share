from __future__ import annotations

import gzip
import json
from dataclasses import replace
from datetime import date, datetime, timedelta
from decimal import Decimal as D
from pathlib import Path

import numpy as np
import pytest

from qtrade.backtest.etf_bos_participation import UnresolvedExit
from qtrade.backtest.etf_opening_edge import (
    _ratios,
    decision,
    estimated_cost_bp,
    fit,
    predictive_scores,
    shadow_bp,
)
from qtrade.data.research_etf_flow import FlowBar
from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI
from qtrade.strategies.etf_opening_edge import Forecast, qualifies
from scripts import run_etf_opening_edge as runner


def session(day: date) -> list[FlowBar]:
    return [
        FlowBar(
            datetime.combine(day, t, SHANGHAI),
            D(10),
            D(10),
            D(10),
            D(10),
            2000000,
            D(20000000),
        )
        for t in BAR_ENDS
    ]


def test_cost_gate_uses_pretrade_notional_and_minimum_fee() -> None:
    bar = session(date(2026, 2, 2))[-7]
    assert estimated_cost_bp(bar, D(100000), 20000) == 5
    assert estimated_cost_bp(bar, D(100000), 1000) == 13
    assert estimated_cost_bp(bar, D(100), 1000) is None
    assert estimated_cost_bp(bar, D(100000), 0) is None
    assert not qualifies(50, 5, 5)
    assert not qualifies(0, 6, 5)
    assert not qualifies(50, 6, None)
    assert not qualifies(50, np.inf, 5)
    assert qualifies(50, 6, 5)


def test_shadow_is_gross_including_retry_and_never_invents_an_exit() -> None:
    bars = session(date(2026, 2, 2))
    band = (D(9), D(11))
    bars[-6] = replace(bars[-6], volume=80000, amount=D(800000))
    bars[-2] = replace(bars[-2], volume=8000, amount=D(80000))
    bars[-1] = replace(bars[-1], high=D("10.2"), amount=D(20400000))
    assert shadow_bp(tuple(bars), band, 1000) == 100
    bars[-1] = replace(bars[-1], amount=D(1))
    with pytest.raises(UnresolvedExit):
        shadow_bp(tuple(bars), band, 1000)
    bars[-6] = replace(bars[-6], amount=D(1))
    assert shadow_bp(tuple(bars), band, 1000) is None


def test_frozen_forecast_reversal_and_missing_labels() -> None:
    days = tuple(map(str, range(20)))
    rows = [dict(day=d, opening=i, momentum=i % 2, gross_bp=3 * i + 1) for i, d in enumerate(days)]
    rows[-1]["gross_bp"] = None
    trained = fit(rows)
    assert trained["n"] == 19
    assert trained["opening"] == {"intercept": 1, "slope": 3}
    for r in rows:
        for key in ("momentum", "opening"):
            r[key + "_forecast"] = Forecast(**trained[key]).predict(r[key])
    scores = predictive_scores(rows, days, trained)
    assert scores["missing"] == 1
    assert scores["r2"]["opening"]["value"] == 1
    for r in rows:
        r["gross_bp"] = 55 - r["opening"] * 3
    assert predictive_scores(rows, days, trained)["r2"]["opening"]["value"] < 0
    with pytest.raises(ValueError, match="training design"):
        fit(rows[:1])


def test_ratio_uses_summed_amounts_and_no_trades_are_missing() -> None:
    values = _ratios(
        np.array([1, -2, 0]),
        np.array([10, 90, 0]),
        np.array([[0, 0, 1], [2, 2, 2]]),
    )
    assert values[0] == -0.01 and values[1] == 0 and np.isnan(values[2])


def test_window_cannot_use_future_volume_to_select_an_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = date(2026, 2, 2)
    dates = [first + timedelta(days=i) for i in range(21)]
    days = tuple(d.isoformat() for d in dates)
    window = runner.Window("synthetic", days[-1], days[-1], 1)
    sessions = [session(d) for d in dates]
    today = sessions[-1]
    # The overnight gap cancels the opening rally; only the opening arms buy.
    today[0] = replace(today[0], open=D("9.9"), low=D("9.9"))
    monkeypatch.setattr(runner, "_sessions", lambda *_: [tuple(b) for b in sessions])
    monkeypatch.setitem(runner.REFERENCE, "synthetic", (0, "0", "0"))
    model = {"intercept": 0, "slope": 0.06}
    training = {"mean": 0, "momentum": model, "opening": model}
    entries = [{"symbol": "X", "name": "ETF"}]
    with pytest.raises(ValueError, match="Fit only"):
        runner.evaluate(tmp_path, window, entries, days, None)
    for volume in (2000000, 10000):
        dest = tmp_path / str(volume)
        dest.mkdir()
        today[-6] = replace(today[-6], volume=volume, amount=D(10 * volume))
        scores = runner.evaluate(dest, window, entries, days, training)
        assert scores["accounts"]["momentum"]["signals"] == 0
        arm = scores["accounts"]["opening_cost"]
        assert arm["signals"] == 1 and arm["estimated_cost_bp"] == 5
        assert arm["partial_buys"] == int(volume == 10000)
        (trade,) = json.loads(gzip.decompress((dest / arm["tape"]["file"]).read_bytes()))
        assert trade["requested"] == 9900
        assert trade["signal_end"] == today[-7].end.isoformat()


def test_fewer_unprofitable_trades_do_not_pass() -> None:
    good = {"value": 1, "ci95": [0.1, 2]}
    row = {
        "accounts": {"opening_cost": {"net": 20, "net_bp": good}, "momentum": {"net": -50}},
        "net_bp_gain": good,
        "prediction": {"r2": {"opening": good}, "opening_gain_vs_momentum": good},
    }
    assert all(decision(row, row).values())
    assert not decision(row, {**row, "net_bp_gain": {"value": 1, "ci95": None}})["trading"]
    row["accounts"]["opening_cost"]["net"] = -10
    assert decision(row, row) == {"trading": False, "prediction": True}
