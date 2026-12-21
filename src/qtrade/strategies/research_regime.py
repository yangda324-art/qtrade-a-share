"""One historical conditioning rule for the frozen turnover study's base scores."""

from __future__ import annotations

import numpy as np
import pandas as pd

FACTORS = ["R", "T", "V"]
STATES = ["G", "S", "H"]


def market_state(closes: list[float], turnover: pd.Series) -> dict[str, float]:
    """21 index closes ending at the signal, and that day's eligible 20-day turnovers."""
    p = np.asarray(closes, dtype=float)
    if p.shape != (21,) or not np.isfinite(p).all() or np.any(p <= 0):
        raise ValueError("Incomplete index window")
    if turnover.empty or not np.isfinite(turnover).all() or (turnover <= 0).any():
        raise ValueError("Missing turnover")
    return dict(
        G=float(p[-1] / p[0] - 1),
        S=float(np.std(p[1:] / p[:-1] - 1, ddof=1)),
        H=float(turnover.median()),
    )


def fit(training: dict) -> dict:
    """Condition date-by-date factor coefficients. Each date has one vote."""
    if len(training) != 48 or any(
        not "2021-01-04" <= day < row["exit"] <= "2022-12-30" for day, row in training.items()
    ):
        raise ValueError("Require 48 matured training periods")
    rows = [training[d] for d in sorted(training)]
    state = pd.DataFrame([r["state"] for r in rows], columns=STATES)
    beta = pd.DataFrame([r["beta"] for r in rows], columns=FACTORS)
    sd = state.std(ddof=0)
    if not np.isfinite([state.values, beta.values]).all() or (sd < 1e-10).any():
        raise ValueError("Missing or constant training data")
    z = (state - state.mean()) / sd
    base = beta.mean()
    loadings = {}
    for name, cols in (("R", ["G", "S"]), ("T", ["H"])):
        b, _, rank, _ = np.linalg.lstsq(z[cols], beta[name] - base[name], rcond=None)
        if rank != len(cols):
            raise ValueError("Collinear market states")
        loadings[name] = dict(zip(cols, b.tolist(), strict=True))
    return dict(
        base=base.to_dict(),
        loadings=loadings,
        mean=state.mean().to_dict(),
        sd=sd.to_dict(),
        low=state.min().to_dict(),
        high=state.max().to_dict(),
    )


def weights(model: dict, state: dict) -> tuple[dict, list[str]]:
    """No extrapolation beyond training support; leave V and the baseline unchanged."""
    if set(state) != set(STATES) or not np.isfinite(list(state.values())).all():
        raise ValueError("Invalid evaluation state")
    z, clipped = {}, []
    for k in STATES:
        value = min(model["high"][k], max(model["low"][k], state[k]))
        if value != state[k]:
            clipped.append(k)
        z[k] = (value - model["mean"][k]) / model["sd"][k]
    result = model["base"].copy()
    for name, exposures in model["loadings"].items():
        result[name] += sum(b * z[k] for k, b in exposures.items())
    return result, clipped
