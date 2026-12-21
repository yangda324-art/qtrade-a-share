"""Fixed decomposition of the existing WorldQuant #36 exposure, not trading signals."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.strategies.research_public_alphas import _corr, _ma, _rank, _rolling, _tsrank
from qtrade.strategies.research_signal_alpha import historical_arrays

WEIGHTS = {"A": 2.21, "B": 0.7, "C": 0.73, "D": 1.0, "E": 0.6}


def components(
    o: np.ndarray, c: np.ndarray, v: np.ndarray, p: np.ndarray, r: np.ndarray, a: np.ndarray
) -> pd.DataFrame:
    """Positive-weight terms in published orientation. Inputs end at the signal close."""
    if (
        o.ndim != 2
        or len(o) < 200
        or any(t.shape != o.shape or not np.isfinite(t).all() for t in (o, c, v, p, r, a))
    ):
        raise ValueError("Expected aligned historical fields")
    body = c - o
    ranks = pd.DataFrame(
        {
            "A": _rank(_corr(body, v[:-1], 15)[-1]),
            "B": _rank(-body[-1]),
            "C": _rank(_tsrank(-r[:-6], 5)[-1]),
            "D": _rank(abs(_corr(p, _rolling(a, 20), 6)[-1])),
            "E": _rank((_ma(c, 200) - o[-1]) * body[-1]),
        }
    )
    return ranks.mul(pd.Series(WEIGHTS), axis="columns")


def reconstruct(days: list[str], archived: pd.Series, tape: dict, actions: dict) -> pd.DataFrame:
    """Rebase using only distributions known at this close, then audit against the atlas."""
    codes = list(archived.index)
    r, _ = historical_arrays(days, codes, tape, actions)
    raw = np.empty((*r.shape, 4))
    mult = np.ones_like(r)
    for i, d in enumerate(days[1:]):
        for j, code in enumerate(codes):
            row = tape[d][code]
            if row["vendor_trade_status"] != "1" or row["observed_activity_blocked"]:
                raise ValueError("Inactive historical bar")
            raw[i, j] = row["open"], row["close"], row["volume"], row["amount"]
            if (code, d) in actions:
                mult[i, j] = float(actions[code, d]["share_multiplier"])
    if not np.isfinite(raw).all() or (raw <= 0).any():
        raise ValueError("Invalid history")
    o, c, v, a = raw.transpose(2, 0, 1)
    linked = (1 + r).cumprod(axis=0)
    scale = linked / linked[-1] * c[-1] / c
    o, c, p = ((z * scale).round(10) for z in (o, c, a / v))
    v = (v * mult[::-1].cumprod(axis=0)[::-1] / mult).round(10)
    parts = components(o, c, v, p, r, a)
    parts.index = archived.index
    if not np.allclose(
        parts.sum(axis=1, skipna=False), archived, atol=1e-10, rtol=0, equal_nan=True
    ):
        raise ValueError("Component reconstruction disagrees with W036")
    return parts
