"""Historical intraday momentum. No observations after 10:00 enter the signal."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from math import log, sqrt
from statistics import median

from qtrade.data.research_etf_flow import FlowBar
from qtrade.data.research_etf_minutes import BAR_ENDS

LOOKBACK = 20
ARMS = ("daily", "momentum", "volume", "volatility", "joint")


def change_bp(start: Decimal, end: Decimal) -> float:
    return float(10000 * (end - start) / start)


@dataclass(frozen=True)
class Opening:
    opened: Decimal
    close: Decimal
    volume: int
    volatility: float

    @classmethod
    def measure(cls, first_six: tuple[FlowBar, ...]) -> Opening:
        if (
            tuple(b.end.time() for b in first_six) != BAR_ENDS[:6]
            or len({b.end.date() for b in first_six}) != 1
        ):
            raise ValueError("Need the six consecutive 09:35 to 10:00 bars")
        prices = [first_six[0].open, *(b.close for b in first_six)]
        rv = sqrt(sum(log(float(b / a)) ** 2 for a, b in zip(prices[:-1], prices[1:], strict=True)))
        return cls(prices[0], prices[-1], sum(b.volume for b in first_six), rv)


@dataclass(frozen=True)
class Signal:
    momentum_bp: float
    overnight_bp: float
    opening_bp: float
    high_volume: bool
    high_volatility: bool

    def decisions(self) -> dict[str, bool]:
        up = self.momentum_bp > 0
        return {
            "daily": True,
            "momentum": up,
            "volume": up and self.high_volume,
            "volatility": up and self.high_volatility,
            "joint": up and self.high_volume and self.high_volatility,
        }


def observe(previous_close: Decimal, current: Opening, history: list[Opening]) -> Signal:
    if len(history) != LOOKBACK:
        raise ValueError("Need 20 prior openings from the same ETF")
    return Signal(
        change_bp(previous_close, current.close),
        change_bp(previous_close, current.opened),
        change_bp(current.opened, current.close),
        current.volume > median(row.volume for row in history),
        current.volatility > median(row.volatility for row in history),
    )
