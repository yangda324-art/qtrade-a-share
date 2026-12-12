from __future__ import annotations

from collections import Counter
from dataclasses import replace
from datetime import date, datetime, timedelta
from decimal import Decimal as D

import pytest

from qtrade.backtest.etf_bos_events import EventStudy, summarize
from qtrade.data.research_etf_flow import FlowBar
from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI
from qtrade.strategies.etf_bos_features import Features, Observation
from tests.test_etf_bos_participation import BAND, intent
from tests.test_etf_bos_pivot_side import _short_swings


def session(index: int) -> tuple[FlowBar, ...]:
    day = date(2026, 1, 5) + timedelta(days=index)
    return tuple(
        FlowBar(
            datetime.combine(day, clock, SHANGHAI),
            D(10),
            D("10.1"),
            D("9.9"),
            D(10),
            1_000_000,
            D(10_000_000),
        )
        for clock in BAR_ENDS
    )


def test_features_use_only_known_prices_and_prior_same_slot_volume() -> None:
    def evaluate(future: str) -> Observation:
        features = Features()
        for i in range(20):
            rows = list(session(i))
            rows[6] = replace(rows[6], volume=100_000 * (i + 1))
            assert features.observe(tuple(rows))[6].rvol is None
        bars = list(session(20))
        for j, b in enumerate(_short_swings()):
            bars[j] = replace(
                bars[j], open=b.open, high=b.high, low=b.low, close=b.close, volume=2_100_000
            )
        bars[7] = replace(bars[7], high=D(future), volume=99)
        obs = features.observe(tuple(bars))[6]
        assert obs.signal and obs.signal.prior_high == D("10.5")
        assert obs.rvol == 2 and obs.close_location == D("0.95")
        ranges = [
            max(b.high, bars[i - 1].close if i else b.open)
            - min(b.low, bars[i - 1].close if i else b.open)
            for i, b in enumerate(bars[:6])
        ]
        assert obs.breakout_atr == D("0.03") * 14 / (D("0.2") * 8 + sum(ranges))
        return obs

    assert evaluate("11") == evaluate("20")


def test_event_control_matches_past_instrument_slot_not_future_or_other_bos() -> None:
    study = EventStudy()
    skipped = Counter()
    normal = Observation(None, D(1), None, None)
    for i in range(20):
        bars = list(session(i))
        obs = [normal] * 48
        if i == 0:
            obs[6] = replace(normal, signal=intent(bars[6]))
        if i == 1:
            obs[6] = replace(normal, rvol=D("1.1"))
            bars[13] = replace(bars[13], amount=D("10050000"))
        assert not study.session("a", tuple(bars), tuple(obs), BAND, skipped)
    bars = list(session(20))
    obs = [normal] * 48
    for i in (6, 23, 40, 45):
        obs[i] = replace(normal, signal=intent(bars[i]), rvol=D("1.01"))
    bars[13] = replace(bars[13], amount=D("10100000"))
    (event,) = study.session("a", tuple(bars), tuple(obs), BAND, skipped)
    assert event["controls"] == 19 and event["volume_controls"] == 1
    assert event["gross_bp"] == 100 and event["volume_excess_bp"] == 50
    assert event["excess_bp"] == pytest.approx(100 - 50 / 19)
    assert event["net_bp"] < event["gross_bp"]
    assert event["exit_end"] == bars[13].end
    assert skipped == {
        "warmup_or_missing_rvol": 1,
        "no_contiguous_entry": 1,
        "horizon_after_time_exit": 1,
        "cutoff": 1,
    }
    with pytest.raises(ValueError, match="precede"):
        study.session("a", tuple(bars), tuple(obs), BAND, skipped)


def test_no_full_exit_preserves_raw_event_not_fictitious_net() -> None:
    study = EventStudy()
    obs = [Observation(None, D(1), None, None)] * 48
    for i in range(20):
        study.session("a", session(i), tuple(obs), BAND, Counter())
    bars = list(session(20))
    obs[6] = replace(obs[6], signal=intent(bars[6]))
    bars[13] = replace(bars[13], volume=10_000, amount=D(100_000))
    (event,) = study.session("a", tuple(bars), tuple(obs), BAND, Counter())
    assert event["execution"] == "sell_partial"
    assert event["net_bp"] is None and event["gross_bp"] == 0


def test_daily_block_inference_keeps_duplicates_together_and_does_not_impute() -> None:
    days = tuple(str(i) for i in range(20))
    rows = [
        {
            "symbol": "a",
            "day": d,
            "rvol": v,
            "breakout_atr": None,
            "close_location": 0.9,
            "net_bp": None,
            "execution": "sell_partial",
            "gross_bp": 10 * v,
            "excess_bp": 2 * v,
            "volume_excess_bp": 5 * v,
        }
        for v in (1, 2)
        for d in days
    ]
    result = summarize(rows, days)
    assert result == summarize(rows, days)
    assert result["bos"]["net_n"] == 0 and result["bos"]["net_bp"] is None
    factor = result["factors"]["rvol"]
    assert factor["volume_matched_interaction"]["ci95"] == [5, 5]
    assert factor["high_minus_low"]["bp"] == 10
    assert factor["matched_high_minus_low"]["bp"] == 2
    assert result["factors"]["breakout_atr"]["pooled_spearman"] is None
