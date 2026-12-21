"""Signal-date share volume stability. No outcome or full-market breadth inputs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.strategies.research_signal_alpha import features, historical_arrays
from qtrade.strategies.research_volatility import remove_controls

CONTROLS = (
    "total",
    "float",
    "ret",
    "turnover",
    "vol",
    "down_freq",
    "proximity",
    "beta",
    "downside",
    "down_volume",
    "maximum",
    "amount",
    "ret5",
    "surge",
    "amihud",
)


def stability(volume: np.ndarray) -> np.ndarray:
    """Higher is more stable. Columns are individual stocks, in comparable share units."""
    if (
        volume.ndim != 2
        or volume.shape[0] != 20
        or not volume.shape[1]
        or not np.isfinite(volume).all()
        or (volume <= 0).any()
    ):
        raise ValueError("Expected 20 sessions of positive share volumes")
    return -volume.std(axis=0, ddof=1) / volume.mean(axis=0)


def residual_score(x: pd.DataFrame) -> pd.Series:
    return remove_controls(x["stability"].rank(), x[list(CONTROLS)].rank())


def formation(days: list[str], tape: dict, actions: dict, market: dict, caps: dict) -> pd.DataFrame:
    codes = sorted(caps)
    if (
        len(days) != 241
        or len(codes) < 30
        or any(
            a["status"] != "ok"
            or a["notice"] >= days[-1]
            or a["effective"] > days[-1]
            or not 0 < a["listed"] <= a["shares"]
            for a in caps.values()
        )
    ):
        raise ValueError("Unavailable historical cohort or capital")
    if any(
        row["vendor_trade_status"] != "1"
        or row["observed_activity_blocked"]
        or row["session_date"] != d
        or row["vendor_code"] != c
        for d in days[-20:]
        for c in codes
        for row in (tape[d][c],)
    ) or any(tape[days[-1]][c]["vendor_is_st"] != "0" for c in codes):
        raise ValueError("Inactive or unaligned signal inputs")
    r, volume = historical_arrays(days, codes, tape, actions)
    index = np.asarray([market[d] for d in days[-121:]], dtype=float)
    amounts = np.asarray([[tape[d][c]["amount"] for c in codes] for d in days[-60:]], dtype=float)
    if any(not np.isfinite(a).all() or (a <= 0).any() for a in (index, amounts)):
        raise ValueError("Invalid benchmark or traded amounts")

    x = pd.DataFrame(features(r, index[1:] / index[:-1] - 1, volume), index=codes)
    for field in ("total", "float"):
        x[field] = [float(caps[c][field]) for c in codes]
    x["turnover"] = volume.mean(axis=0) / np.array([caps[c]["listed"] for c in codes])
    x["maximum"] = r[-20:].max(axis=0)
    x["amount"] = amounts[-20:].mean(axis=0)
    x["ret5"] = np.prod(1 + r[-5:], axis=0) - 1
    x["surge"] = volume[-5:].mean(axis=0) / volume[:-5].mean(axis=0)
    x["amihud"] = (np.abs(r[-60:]) / amounts).mean(axis=0)
    x = x[list(CONTROLS)].copy()
    x["stability"] = stability(volume)
    if not np.isfinite(x.values).all() or (x[["total", "float"]] <= 0).any().any():
        raise ValueError("Invalid formation data")
    x["score"] = residual_score(x)
    return x
