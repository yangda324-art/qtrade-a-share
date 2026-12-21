"""Fixed historical contrasts, not live order instructions."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

ARMS = ("momentum", "opening", "momentum_cost", "opening_cost")


@dataclass(frozen=True)
class Forecast:
    intercept: float
    slope: float

    def predict(self, move_bp: float) -> float:
        result = self.intercept + self.slope * move_bp
        if not isfinite(result):
            raise ValueError("Invalid historical prediction")
        return result


def qualifies(move_bp: float, prediction_bp: float, cost_bp: float | None) -> bool:
    """The additional gate is strict. None means there is no feasible buy lot."""
    return (
        cost_bp is not None
        and all(isfinite(v) for v in (move_bp, prediction_bp, cost_bp))
        and move_bp > 0
        and prediction_bp > cost_bp >= 0
    )
