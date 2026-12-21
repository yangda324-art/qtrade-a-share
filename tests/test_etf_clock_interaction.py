from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, timedelta
from decimal import Decimal as D
from math import log

import numpy as np
import pytest

from qtrade.backtest.etf_clock_interaction import INITIAL, fit, predict, scores, walk_forward
from qtrade.data.research_etf_flow import FlowBar
from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI
from qtrade.strategies.etf_clock_interaction import observe
from scripts import run_etf_clock_interaction as runner


def _bars(day: date) -> tuple[FlowBar, ...]:
    def bar(i: int) -> FlowBar:
        # Overnight, 10:00 and 10:30 price gaps are not part of R or Y.
        op = D(8 if i < 6 else 10 if i < 12 else 12)
        close = op * D("1.01") if i == 11 else op * D("0.98") if i == 17 else op
        vol = 100 if i < 6 else 80
        return FlowBar(
            datetime.combine(day, BAR_ENDS[i], SHANGHAI),
            op,
            max(op, close),
            min(op, close),
            close,
            vol,
            op * vol,
        )

    return tuple(bar(i) for i in range(48))


def test_relative_volume_uses_ratio_of_average_shares() -> None:
    today = date(2026, 2, 2)
    prior = [(today - timedelta(days=20 - i), 0.1 if i % 2 else 0.3, 0.1) for i in range(20)]
    bars = _bars(today)
    assert observe(bars[:12], prior) == pytest.approx((100, log(1.6)))
    with pytest.raises(ValueError):
        observe(bars[:13], prior)
    with pytest.raises(ValueError):
        observe(bars[:12], prior[:-1] + [(today, 0.2, 0.1)])
    with pytest.raises(ValueError):
        observe(bars[:12], prior[1:])


def test_target_and_today_total_do_not_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    start = date(2026, 1, 5)
    days = tuple((start + timedelta(days=i)).isoformat() for i in range(21))
    sessions = [_bars(date.fromisoformat(day)) for day in days]
    monkeypatch.setattr(runner, "_sessions", lambda *_: sessions)
    assert runner.observations({}, days)[0] == pytest.approx((100, 0, -200))
    last = list(sessions[-1])
    last[17] = replace(last[17], close=D(12), volume=50000, amount=D(600000))
    sessions[-1] = tuple(last)
    assert runner.observations({}, days)[0] == pytest.approx((100, 0, 0))


def _panel() -> np.ndarray:
    rng = np.random.default_rng(11)
    r, a = rng.normal(size=(2, INITIAL + 15, 6))
    y = np.arange(6) + 2 * r - 3 * a + 4 * r * a
    return np.stack((r, a, y), axis=-1)


def test_known_product_and_intercepts_pass_gate() -> None:
    panel = _panel()
    model = fit(panel)
    assert model["interaction"]["intercepts"] == pytest.approx(np.arange(6))
    assert model["interaction"]["slopes"] == pytest.approx([2, -3, 4])
    preds = walk_forward(panel)
    assert preds[:, :, 2] == pytest.approx(panel[INITIAL:, :, 2])
    days = tuple(str(i) for i in range(10, 25))
    assert scores(panel[INITIAL:, :, 2], preds, days)["passed"]
    with pytest.raises(ValueError):
        predict(model, panel[-1])
    with pytest.raises(ValueError):
        fit(np.ones_like(panel))


def test_expanding_forecast_never_sees_today_or_later_targets() -> None:
    panel = _panel()
    before = walk_forward(panel)
    panel[INITIAL + 3 :, :, 2] += 800
    panel[INITIAL + 4 :, :, :2] *= 2
    after = walk_forward(panel)
    assert before[:4] == pytest.approx(after[:4])
    assert not np.allclose(before[4], after[4])


def test_improvement_requires_uncertainty_and_mean_comparison() -> None:
    y = np.zeros((48, 4))
    preds = np.ones((48, 4, 3))
    days = tuple(str(i) for i in range(10, 58))
    preds[:, :, 1] = 2
    # Beats the base but only ties the ETF mean.
    assert not scores(y, preds, days)["passed"]
    preds[:, :, 0] = 4
    preds[:24, :, 2] = 2.5
    result = scores(y, preds, days)
    assert result["gain"]["value"] > 0 and result["gain"]["ci95"][0] < 0
    assert not result["passed"]
    assert result["better_days"] == 24
    with pytest.raises(ValueError):
        scores(y, preds, days[::-1])
