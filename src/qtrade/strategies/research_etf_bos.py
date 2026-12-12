"""Causal five-minute BOS intents, with volume kept as a separate attribute."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from itertools import groupby

from qtrade.data.research_etf_minutes import FIVE_MINUTES, EtfBar

PIVOT_SIDE = 2


@dataclass(frozen=True)
class BosSignal:
    confirmed_at: datetime
    prior_high_at: datetime
    prior_high_confirmed_at: datetime
    prior_high: Decimal
    close: Decimal
    volumes: tuple[int, int, int]

    @property
    def increasing(self) -> bool:
        first, second, latest = self.volumes
        return first < second < latest


def scan_upward_bos(
    bars: tuple[EtfBar, ...],
    *,
    pivot_side: int = PIVOT_SIDE,
) -> tuple[BosSignal, ...]:
    """Use confirmed rising swing highs/lows; never use a pivot on its confirmation bar."""
    if type(pivot_side) is not int or pivot_side not in (1, PIVOT_SIDE):
        raise ValueError("Expected one or two bars on each side of the pivot")
    span = 2 * pivot_side
    result = []
    for _, rows in groupby(bars, key=lambda b: b.end.date()):
        highs: deque[tuple[int, Decimal, datetime]] = deque(maxlen=2)
        lows: deque[Decimal] = deque(maxlen=2)
        consumed: int | None = None
        day = tuple(rows)
        for i, bar in enumerate(day):
            if i and highs:
                pivot_index, level, confirmed = highs[-1]
                if consumed != pivot_index and day[i - 1].close <= level < bar.close:
                    consumed = pivot_index
                    if (
                        len(highs) == len(lows) == 2
                        and highs[0][1] < level
                        and lows[0] < lows[1]
                        and i >= 2
                        and bar.end - day[i - 2].end == 2 * FIVE_MINUTES
                    ):
                        result.append(
                            BosSignal(
                                bar.end,
                                day[pivot_index].end,
                                confirmed,
                                level,
                                bar.close,
                                (day[i - 2].volume, day[i - 1].volume, bar.volume),
                            )
                        )

            # A confirmed swing can only affect decisions on later bars.
            if i < span:
                continue
            window = day[i - span : i + 1]
            if window[-1].end - window[0].end != span * FIVE_MINUTES:
                continue
            middle = window[pivot_side]
            peers = (*window[:pivot_side], *window[pivot_side + 1 :])
            if middle.high > max(peer.high for peer in peers):
                highs.append((i - pivot_side, middle.high, bar.end))
            if middle.low < min(peer.low for peer in peers):
                lows.append(middle.low)
    return tuple(result)
