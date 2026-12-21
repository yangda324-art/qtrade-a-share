"""Synthetic calendar and history audit boundaries; no market archive reads."""

from datetime import date, timedelta

import pytest

from scripts.audit_baseline_history import check_path, signal_indices
from scripts.study_broker_factors import grid


def _sessions(year: int, count: int) -> list[str]:
    start = date(year, 1, 1)
    return [(start + timedelta(days=i)).isoformat() for i in range(count)]


def test_history_preserves_reference_cadence_and_first_snapshot() -> None:
    days = _sessions(2021, 243) + _sessions(2022, 242) + ["2022-12-30"]
    caps = dict.fromkeys(days[247::10])
    ticks = signal_indices(days, caps, "2022")
    assert [days[i] for i in ticks] == grid(days, caps, "2022")[:-1:2]
    assert len(ticks) == 11 and ticks[0] == 247 and ticks[-1] == 447
    # An intermediate non-ranking snapshot still belongs to the frozen calendar.
    del caps[days[257]]
    with pytest.raises(ValueError, match="snapshot"):
        signal_indices(days, caps, "2022")


def test_history_requires_both_boundaries_and_fixed_years() -> None:
    past = _sessions(2023, 240)
    year = _sessions(2024, 227)
    caps = dict.fromkeys(year[::10])
    assert len(signal_indices(past + year, caps, "2024")) == 11
    for short in (past[1:] + year, past + year[:-1]):
        with pytest.raises(ValueError, match="warmup or runoff"):
            signal_indices(short, caps, "2024")
    with pytest.raises(ValueError, match="calendar"):
        signal_indices(past + year + ["2025-01-02"], caps, "2024")


def test_future_halt_is_flagged_not_filtered_and_gaps_stop_audit() -> None:
    days = _sessions(2024, 22)
    tape = {
        d: {
            "x": dict(
                close=10,
                open=10,
                preclose=10,
                adjustflag="3",
                vendor_trade_status="1",
                observed_activity_blocked=False,
            )
        }
        for d in days
    }
    assert not check_path(days, "x", tape, {}, {})
    tape[days[2]]["x"]["vendor_trade_status"] = "0"
    assert check_path(days, "x", tape, {}, {})
    with pytest.raises(ValueError, match="Delisting"):
        check_path(days, "x", tape, {}, {"x": days[-1]})
    tape[days[-1]]["x"]["preclose"] = 9
    with pytest.raises(ValueError, match="reference"):
        check_path(days, "x", tape, {}, {})
    with pytest.raises(ValueError, match="window"):
        check_path(days[:-1], "x", tape, {}, {})
