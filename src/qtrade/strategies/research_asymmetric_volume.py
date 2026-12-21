"""Firm-specific volume surprises estimated strictly before the observation week."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.strategies.research_signal_alpha import historical_arrays
from qtrade.strategies.research_volatility import remove_controls
from qtrade.strategies.research_volume_stability import CONTROLS

BASE = (*CONTROLS, "stability")
FULL = (*BASE, "volume", "symmetric")
MODELS = ("volume", "symmetric", "asymmetric")


def surprises(returns: np.ndarray, shares: np.ndarray) -> dict:
    """Compare nested log-volume models on the same five held-back observations."""
    if (
        any(a.shape != (65,) or not np.isfinite(a).all() for a in (returns, shares))
        or (returns <= -1).any()
        or (shares <= 0).any()
    ):
        raise ValueError("Expected 65 complete return and volume observations")
    v = np.log(shares)
    size = np.abs(returns)
    result = dict(
        high_volume=bool(v[60:].mean() > v[:60].mean()),
        strong_move=bool(size[60:].mean() > size[:60].mean()),
    )
    intercept = np.ones((65, 1))
    designs = (
        intercept,
        np.column_stack((intercept, size)),
        np.column_stack((intercept, returns.clip(min=0), (-returns).clip(min=0))),
    )
    for name, design in zip(MODELS, designs, strict=True):
        beta, _, rank, _ = np.linalg.lstsq(design[:60], v[:60], rcond=None)
        error = v - design @ beta
        scale = error[:60].std(ddof=1)
        if rank != len(beta) or not np.isfinite(scale) or scale < 1e-10:
            raise ValueError("Degenerate volume fit")
        result[name] = float(-error[60:].mean() / scale)
        result[name + "_mse"] = float(np.mean(error[60:] ** 2))
    return result


def histories(
    days: list[str], codes: list[str], tape: dict, actions: dict
) -> tuple[np.ndarray, np.ndarray]:
    """Extend the prior twenty-day volume window, checking shared units on overlap."""
    returns, previous = historical_arrays(days, codes, tape, actions)
    volumes = np.empty((65, len(codes)))
    scale = np.ones(len(codes))
    for i, d in reversed(list(enumerate(days[-65:]))):
        for j, c in enumerate(codes):
            row = tape[d][c]
            if (
                row["vendor_trade_status"] != "1"
                or row["observed_activity_blocked"]
                or row["session_date"] != d
                or row["vendor_code"] != c
            ):
                raise ValueError("Inactive or unaligned observation")
            volumes[i, j] = row["volume"] * scale[j]
            event = actions.get((c, d))
            if event:
                scale[j] *= float(event["share_multiplier"])
    if not np.array_equal(volumes[-20:], previous):
        raise ValueError("Share units changed")
    return returns[-65:], volumes


def formation(days: list[str], tape: dict, actions: dict, prior: pd.DataFrame) -> pd.DataFrame:
    if not prior.index.is_unique or not prior.index.is_monotonic_increasing:
        raise ValueError("Unaligned control panel")
    r, v = histories(days, prior.index.tolist(), tape, actions)
    x = pd.DataFrame([surprises(a, b) for a, b in zip(r.T, v.T, strict=True)], index=prior.index)
    x = prior[list(BASE)].join(x)
    if not np.isfinite(x.to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite features")
    x["score"] = remove_controls(x.asymmetric.rank(), x[list(FULL)].rank())
    return x
