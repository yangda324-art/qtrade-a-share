"""Point-in-time, per-instrument features for an intraday BOS event study."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from decimal import Decimal
from statistics import median

from qtrade.data.research_etf_flow import FlowBar
from qtrade.data.research_etf_minutes import BAR_ENDS
from qtrade.strategies.research_etf_bos import BosSignal, scan_upward_bos

LOOKBACK = 20
ATR_BARS = 14


@dataclass(frozen=True)
class Observation:
    signal: BosSignal | None
    rvol: Decimal | None
    breakout_atr: Decimal | None
    close_location: Decimal | None


class Features:
    """Update one complete session at a time. Never use today's volume as its own baseline."""

    def __init__(self) -> None:
        self.volumes: deque[tuple[int, ...]] = deque(maxlen=LOOKBACK)
        self.ranges: deque[Decimal] = deque(maxlen=ATR_BARS)
        self.last_day = None

    def observe(self, bars: tuple[FlowBar, ...]) -> tuple[Observation, ...]:
        if (
            tuple(b.end.time() for b in bars) != BAR_ENDS
            or len({b.end.date() for b in bars}) != 1
            or (self.last_day and self.last_day >= bars[0].end.date())
        ):
            raise ValueError("Expected complete, consecutive-order ETF sessions")
        self.last_day = bars[0].end.date()
        signals = {s.confirmed_at: s for s in scan_upward_bos(bars, pivot_side=1)}
        observations = []
        for i, bar in enumerate(bars):
            signal = signals.get(bar.end)
            rvol = distance = location = None
            if len(self.volumes) == LOOKBACK:
                typical = Decimal(median([v[i] for v in self.volumes]))
                if typical > 0:
                    rvol = Decimal(bar.volume) / typical
            if signal:
                if signal.prior_high_confirmed_at >= bar.end:
                    raise ValueError("Unconfirmed pivot")
                if len(self.ranges) == ATR_BARS and sum(self.ranges) > 0:
                    distance = (bar.close - signal.prior_high) * ATR_BARS / sum(self.ranges)
                if bar.high > bar.low:
                    location = (bar.close - bar.low) / (bar.high - bar.low)
            observations.append(Observation(signal, rvol, distance, location))
            # Exclude the breakout itself from its volatility denominator. At the
            # first bar use high-low, not an overnight gap in unadjusted NAV.
            prior = bars[i - 1].close if i else bar.open
            self.ranges.append(max(bar.high, prior) - min(bar.low, prior))
        self.volumes.append(tuple(b.volume for b in bars))
        return tuple(observations)
