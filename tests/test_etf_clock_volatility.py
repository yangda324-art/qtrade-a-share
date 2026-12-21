from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, timedelta
from decimal import Decimal as D
from math import log, log1p, sqrt
from pathlib import Path

import numpy as np
import pytest

from qtrade.backtest.etf_clock_volatility import (
    INITIAL,
    fit,
    observations,
    predict,
    realized_bp,
    scores,
    walk_forward,
)
from qtrade.data.research_etf_flow import FlowBar
from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI
from scripts import run_etf_clock_volatility as runner


def _bars(day: date) -> tuple[FlowBar, ...]:
    def bar(i: int) -> FlowBar:
        p = D(10 if i < 12 else 20)
        volume = 200 if i < 6 else 100
        return FlowBar(datetime.combine(day, BAR_ENDS[i], SHANGHAI), p, p, p, p, volume, p * volume)

    return tuple(bar(i) for i in range(48))


def test_no_boundary_jump_target_and_history_lag() -> None:
    dates = tuple(date(2026, 1, 5) + timedelta(days=i) for i in range(22))
    days = tuple(d.isoformat() for d in dates)
    sessions = [_bars(d) for d in dates]
    before = observations(sessions, days)
    assert before[0] == pytest.approx([0, 0, 0, 0, log(0.5), 0])
    changed = list(sessions[20])
    # Same end price after an up/down path. Only tomorrow can see today's full volume.
    changed[12] = replace(changed[12], high=D(22), close=D(22), volume=10000, amount=D(210000))
    changed[13] = replace(changed[13], open=D(22), high=D(22))
    sessions[20] = tuple(changed)
    first, second = observations(sessions, days)
    assert first[:-1] == pytest.approx(before[0][:-1])
    assert first[-1] == pytest.approx(log1p(10000 * sqrt(2) * log(1.1)))
    assert second[0] == pytest.approx(first[-1] / 20)
    with pytest.raises(ValueError):
        realized_bp(sessions[20][12:17])
    with pytest.raises(ValueError):
        observations(sessions, days[::-1])


def test_each_day_uses_prior_clock_shares_only() -> None:
    days = tuple((date(2026, 1, 5) + timedelta(days=i)).isoformat() for i in range(21))
    sessions = [_bars(date.fromisoformat(d)) for d in days]
    sessions[-1] = tuple(
        replace(b, volume=160, amount=160 * b.open) if 6 <= j < 12 else b
        for j, b in enumerate(sessions[-1])
    )
    assert observations(sessions, days)[0][3:5] == pytest.approx((log(1.6), log(0.8)))


def test_signal_recovered_and_expanding_fit_is_strictly_lagged() -> None:
    x = np.random.default_rng(9).uniform(0, 1, size=(INITIAL + 15, 5, 5))
    y = 1 + np.arange(5) / 10 + x @ np.array([0.1, 0.2, 0.3, 0.4, 0])
    data = np.concatenate((x, y[:, :, None]), axis=2)
    model = fit(data)
    assert model["adjusted"]["slopes"] == pytest.approx([0.1, 0.2, 0.3, 0.4])
    preds = walk_forward(data)
    assert preds[:, :, 2] == pytest.approx(y[INITIAL:])
    days = tuple(str(i) for i in range(10, 25))
    assert scores(y[INITIAL:], preds, days, stage="train")["passed"]
    data[INITIAL + 1 :, :, -1] += 1
    updated = walk_forward(data)
    assert updated[:2] == pytest.approx(preds[:2])
    assert not np.allclose(updated[2], preds[2])
    with pytest.raises(ValueError):
        predict(model, data[0])
    with pytest.raises(ValueError):
        fit(data * 0)


def test_only_validation_can_use_the_point_estimate() -> None:
    y = np.zeros((48, 3))
    days = tuple(str(i) for i in range(10, 58))
    preds = np.ones((48, 3, 4))
    preds[:, :, 0] = 3
    preds[:, :, 1] = 2
    preds[:24, :, 2] = 2.5
    assert scores(y, preds, days, stage="validation")["passed"]
    for name in ("train", "review"):
        s = scores(y, preds, days, stage=name)
        assert s["gain"]["value"] > 0 and s["gain"]["ci95"][0] < 0
        assert not s["passed"]
    preds[:, :, 0] = 0.5
    assert not scores(y, preds, days, stage="validation")["passed"]


@pytest.mark.parametrize("stop", ["train", "validation", "review"])
def test_holdout_stops_and_frozen_fit_is_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str
) -> None:
    called = []

    def fake(out, entries, calendar, window, frozen):
        called.append(window.name)
        assert frozen == (None if window.name == "train" else {"id": 1})
        return {"passed": window.name != stop}, {"id": 1} if frozen is None else None

    monkeypatch.setattr(runner, "evaluate", fake)
    runner.run_stages(tmp_path, [], ())
    expected = ["train", "validation", "review"]
    assert called == expected[: expected.index(stop) + 1]
