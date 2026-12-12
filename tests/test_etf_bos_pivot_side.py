from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
from decimal import Decimal as D

import pytest

from qtrade.data.research_etf_minutes import SHANGHAI, EtfBar
from qtrade.strategies.research_etf_bos import scan_upward_bos


def _short_swings() -> tuple[EtfBar, ...]:
    start = datetime(2026, 1, 5, 9, 35, tzinfo=SHANGHAI)
    prices = (
        ("10.10", "9.95", "10.00"),
        ("10.40", "10.03", "10.20"),
        ("10.15", "9.85", "10.00"),
        ("10.50", "10.00", "10.30"),
        ("10.25", "9.95", "10.10"),
        ("10.40", "10.03", "10.30"),
        ("10.55", "10.15", "10.53"),
    )
    return tuple(
        EtfBar(start + timedelta(minutes=i * 5), D(close), D(high), D(low), D(close), 1_000 + i)
        for i, (high, low, close) in enumerate(prices)
    )


def test_one_bar_pivots_find_a_short_structure_without_changing_the_default() -> None:
    bars = _short_swings()
    assert scan_upward_bos(bars) == scan_upward_bos(bars, pivot_side=2) == ()
    assert scan_upward_bos(bars[:-1], pivot_side=1) == ()
    (signal,) = scan_upward_bos(bars, pivot_side=1)
    assert signal.prior_high_at == bars[3].end
    assert signal.prior_high_confirmed_at == bars[4].end
    assert signal.confirmed_at == bars[6].end
    assert signal.volumes == tuple(bar.volume for bar in bars[-3:]) and signal.increasing


def test_breakout_cannot_use_a_swing_on_the_bar_that_confirms_it() -> None:
    bars = _short_swings()
    early_break = replace(bars[5], high=D("10.55"), close=D("10.52"))
    assert scan_upward_bos((*bars[:5], early_break, bars[6]), pivot_side=1) == ()


@pytest.mark.parametrize("bad_side", [0, 3, True])
def test_pivot_variant_is_bounded(bad_side: int) -> None:
    with pytest.raises(ValueError, match="one or two bars"):
        scan_upward_bos((), pivot_side=bad_side)
