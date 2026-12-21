from dataclasses import replace
from datetime import date, datetime, timedelta
from decimal import Decimal as D

import pytest

from qtrade.backtest.etf_shock import evaluate, labels, observations
from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI, EtfBar
from qtrade.strategies.etf_shock import SLOTS, move, threshold
from scripts import run_etf_shock as runner


def bars(day: str) -> tuple[EtfBar, ...]:
    return tuple(
        EtfBar(
            datetime.combine(date.fromisoformat(day), t, SHANGHAI), D(10), D(12), D(8), D(10), 5000
        )
        for t in BAR_ENDS
    )


def test_rms_and_floor() -> None:
    assert threshold([0] * 20) == 10
    assert threshold([-10, 10] * 10) == 20
    assert threshold([30, 40] * 10) == pytest.approx(2 * (1250**0.5))
    with pytest.raises(ValueError):
        threshold([0] * 19)


def test_stop_on_first_crossing_keep_earlier_controls_and_later_history() -> None:
    days = tuple((date(2026, 1, 5) + timedelta(days=i)).isoformat() for i in range(22))
    sessions = [list(bars(day)) for day in days]
    a, b, c, *_ = SLOTS
    day = sessions[20]
    day[a] = replace(day[a], close=D("9.999"))
    day[b] = replace(day[b], close=D("9.990"))
    day[c] = replace(day[c], close=D("9.900"))
    sessions[21][c] = replace(sessions[21][c], close=D("9.98"))
    results = observations("A", days, [tuple(d) for d in sessions])
    assert [(r["slot"], r["shock"]) for r in results] == [(a, False), (b, True), (c, False)]
    assert results[1]["cutoff_bp"] == 10
    assert results[1]["m30"] == pytest.approx(-100)
    assert results[2]["cutoff_bp"] == pytest.approx(200 / 20**0.5)


def test_no_lunch_or_signal_price_in_labels() -> None:
    day = bars("2026-01-05")
    assert SLOTS == (5, 11, 17, 29, 35)
    for i in SLOTS:
        assert move(day[i - 2 : i + 1]) == 0
        assert labels(day[i + 1 : i + 7])["m30"] == 0
    edited = list(day[6:12])
    edited[0] = replace(edited[0], open=D(11))
    edited[3] = replace(edited[3], open=D("9.5"))
    result = labels(tuple(edited))
    assert result["m30"] == pytest.approx(-10000 / 11)
    assert result["late"] == pytest.approx(10000 / 19)
    with pytest.raises(ValueError, match="Discontinuous"):
        labels(day[21:27])


def row(d, bp, shock=True, symbol="A", slot=5):
    return {
        "day": d,
        "m30": bp,
        "m15": bp,
        "m5": bp,
        "late": bp,
        "symbol": symbol,
        "shock": shock,
        "slot": slot,
    }


def test_matching_preserves_unmatched_and_flat_events() -> None:
    days = ("a", "b", "c", "d")
    rows = [
        row("a", 0),
        row("b", 2),
        row("c", -3, symbol="B"),
        row("d", -1, False),
        row("d", 100, False, slot=11),
    ]
    result = evaluate(rows, days, "train")
    assert result["direction"]["value"] == 0.5
    assert result["matched"]["n"] == 2
    assert result["matched"]["ordinary"]["mean_bp"] == -1
    assert result["matched"]["lift"]["direction"] == 0.75
    assert not result["passed"]
    assert not evaluate([], days, "validation")["passed"]
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate(rows + [row("a", 10, slot=11)], days, "train")


def test_training_threshold_and_blocked_scores() -> None:
    days = tuple(str(i).zfill(2) for i in range(60))
    rows = [row(d, 2 if i < 28 else -1) for i, d in enumerate(days[:50])]
    rows += [row(d, -1, False) for d in days[50:]]
    result = evaluate(rows, days, "train")
    assert result == evaluate(rows, days, "train")
    assert not result["passed"] and not result["gates"]["direction"]
    assert evaluate(rows, days, "validation")["passed"]
    assert not evaluate(rows, days, "review")["passed"]
    assert evaluate([row(d, 1) for d in days[:-1]] + [row(days[-1], -1, False)], days, "train")[
        "passed"
    ]


@pytest.mark.parametrize("stop", ["train", "validation", "review"])
def test_stop_on_failed_screen(monkeypatch, tmp_path, stop: str) -> None:
    seen = []

    def stub(out, entries, calendar, window):
        seen.append(window.name)
        return {"passed": window.name != stop}

    monkeypatch.setattr(runner, "run_stage", stub)
    runner.sequential(tmp_path, [], ())
    assert seen[-1] == stop
