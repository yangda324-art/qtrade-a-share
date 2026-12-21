"""W036 A: lagged volume versus intraday response, using only a formation window."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from qtrade.strategies.research_signal_alpha import historical_arrays


@dataclass(frozen=True)
class Responses:
    relative: np.ndarray
    intraday: np.ndarray
    scores: pd.DataFrame


def _contributions(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    dx = x - x.mean(axis=0)
    dy = y - y.mean(axis=0)
    den = np.sqrt((dx * dx).sum(axis=0) * (dy * dy).sum(axis=0))
    if (np.ptp(x, axis=0) == 0).any() or (np.ptp(y, axis=0) == 0).any() or (den <= 0).any():
        raise ValueError("Undefined 15-day correlation")
    return -(dx * dy) / den


def responses(o: np.ndarray, c: np.ndarray, v: np.ndarray, index: pd.Index) -> Responses:
    """36 consecutive sessions including the signal close. Today's volume is unused."""
    if any(
        z.shape != (36, len(index)) or not np.isfinite(z).all() or (z <= 0).any() for z in (o, c, v)
    ):
        raise ValueError("Expected positive, aligned 36-day bars")
    # For the first response (row 21) compare row 20 with rows 0 through 19.
    lag = v[20:-1]
    prior = np.lib.stride_tricks.sliding_window_view(v[:-2], 20, axis=0).mean(axis=-1)
    relative = lag / prior
    body = c[-15:] - o[-15:]
    ret = c[-15:] / o[-15:] - 1
    high = (relative > 1).astype(float) + 0.5 * (relative == 1)
    scores = {}
    for name, x, y in (
        ("A00", lag, body),
        ("A10", relative, body),
        ("A01", lag, ret),
        ("A11", relative, ret),
    ):
        terms = _contributions(x, y)
        scores[name] = terms.sum(axis=0)
        if name in ("A00", "A11"):
            scores[name + "_high"] = (terms * high).sum(axis=0)
            scores[name + "_low"] = (terms * (1 - high)).sum(axis=0)
    return Responses(relative, ret, pd.DataFrame(scores, index=index))


def historical_responses(days: list[str], index: pd.Index, tape: dict, actions: dict) -> Responses:
    """Match the 240-session price anchor and corporate actions of the existing atlas."""
    returns, _ = historical_arrays(days, list(index), tape, actions)
    raw = np.empty((36, len(index), 3))
    mult = np.ones(raw.shape[:2])
    for i, d in enumerate(days[-36:]):
        for j, code in enumerate(index):
            bar = tape[d][code]
            if bar["vendor_trade_status"] != "1" or bar["observed_activity_blocked"]:
                raise ValueError("Inactive exposure history")
            raw[i, j] = bar["open"], bar["close"], bar["volume"]
            if (code, d) in actions:
                mult[i, j] = float(actions[code, d]["share_multiplier"])
    o, c, v = raw.transpose(2, 0, 1)
    linked = (1 + returns).cumprod(axis=0)[-36:]
    scale = linked / linked[-1] * c[-1] / c
    volume = v * mult[::-1].cumprod(axis=0)[::-1] / mult
    return responses((o * scale).round(10), (c * scale).round(10), volume.round(10), index)
