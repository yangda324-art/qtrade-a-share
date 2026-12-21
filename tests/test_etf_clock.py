from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal as D

import numpy as np
import pytest

from qtrade.backtest.etf_clock import _tail, correlations, half_hours, profile_errors, study
from qtrade.data.research_etf_flow import FlowBar
from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI


def test_no_overnight_lunch_or_other_boundary_jump() -> None:
    day = date(2026, 2, 2)
    bars = []
    for i, clock in enumerate(BAR_ENDS):
        price = D(10 + i // 6)
        bars.append(
            FlowBar(
                datetime.combine(day, clock, SHANGHAI),
                price,
                price,
                price,
                price,
                i + 1,
                price * (i + 1),
            )
        )
    changes, volumes = half_hours(tuple(bars), day.isoformat())
    assert changes == [0] * 8
    assert volumes[4] == sum(range(25, 31))
    with pytest.raises(ValueError):
        half_hours(tuple(bars[1:]), day.isoformat())
    with pytest.raises(ValueError):
        half_hours(tuple(bars), "2026-02-03")


def test_tied_tail_is_invariant_to_order() -> None:
    x = np.array([[[1, 2, 3, 4, 5, 6, 7, 7, 7, 9, 10, 11, 12, 13, 14]]])
    w = _tail(x)
    assert w.sum() == pytest.approx(1)
    assert w[0, 0, 6:9] == pytest.approx([1 / 21] * 3)
    assert w == pytest.approx(_tail(x[:, :, ::-1])[:, :, ::-1])


def _screen(moves: np.ndarray) -> dict:
    symbols = [str(i) for i in range(35)]
    return study(
        moves,
        np.ones_like(moves),
        symbols,
        ["cross_border_equity"] * 28 + ["other"] * 7,
        set(symbols[:16]),
    )[0]


def test_daily_strength_is_not_clock_specific() -> None:
    result = _screen(np.broadcast_to(np.arange(35), (30, 8, 35)))
    assert result["price"]["same"]["value"] == pytest.approx(1)
    assert result["price"]["advantage"]["value"] == pytest.approx(0)
    assert not result["keep_price"]
    assert not result["keep_profile"]


def test_previous_session_not_today_or_tomorrow() -> None:
    template = np.stack([np.roll(np.arange(35), 4 * i) for i in range(8)])
    moves = np.tile(template, (30, 1, 1))
    assert _screen(moves)["keep_price"]
    moves[20] *= -1
    assert correlations(moves)[:, 0, 0] == pytest.approx([-1, -1] + [1] * 8)
    moves[21, 0] = 0
    with pytest.raises(ValueError):
        correlations(moves)


def test_only_prior_profiles_used_and_calendar_is_rolling() -> None:
    v = np.ones((22, 8, 2))
    v[20:, 0, 0] = 9
    v[:, :, 1] *= 300
    errors = profile_errors(v, ["a", "a"])
    # Day 21 shifts the first slot from 1/8 to 9/16. Day 22 has 1/20 of that in history.
    assert errors["own"][:, 0] == pytest.approx([43.75, 43.75 * 19 / 20])
    assert errors["own"][:, 1] == pytest.approx([0, 0])
    assert errors["category"][1, 1] == pytest.approx(43.75 / 40)
    assert errors["universe"] == pytest.approx(errors["category"])


def test_personal_activity_does_not_prove_price_direction() -> None:
    base = np.broadcast_to(np.arange(35), (30, 8, 35))
    volume = np.ones_like(base)
    for j in range(35):
        volume[:, j % 8, j] += 5
    result, _ = study(
        base, volume, [str(i) for i in range(35)], ["cross_border_equity"] * 35, set()
    )
    assert result["keep_profile"] and not result["keep_price"]
    assert result["improved"] == 35
    with pytest.raises(ValueError):
        study(base, volume[:-1], [str(i) for i in range(35)], ["cross_border_equity"] * 35, set())
