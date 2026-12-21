"""First high-volume crossing and uninterrupted duration, observable at signal close."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.strategies.research_asymmetric_volume import BASE, histories
from qtrade.strategies.research_volatility import remove_controls

LEVEL = (*BASE, "age", "jump", "initial_return", "follow_volume", "follow_return")
FULL = (*LEVEL, "high_days")


def events(returns: np.ndarray, volumes: np.ndarray, codes: list[str]) -> pd.DataFrame:
    """Rows end at t. Each candidate uses a fixed pre-event threshold for all five days."""
    if (
        len(set(codes)) != len(codes)
        or any(a.shape != (65, len(codes)) or not np.isfinite(a).all() for a in (returns, volumes))
        or (volumes <= 0).any()
        or (returns <= -1).any()
    ):
        raise ValueError("Expected aligned historical observations")
    found = np.zeros(len(codes), dtype=bool)
    result = []
    for i in range(len(volumes) - 14, len(volumes) - 4):
        threshold = np.quantile(volumes[i - 20 : i], 0.90, axis=0, method="linear")
        selected = (~found) & (volumes[i - 1] < threshold) & (volumes[i] >= threshold)
        if not selected.any():
            continue
        found |= selected
        follow = volumes[i + 1 : i + 5, selected]
        high = follow >= threshold[selected]
        # A second burst after an interruption counts for activity, not duration.
        duration = 1 + np.cumprod(high, axis=0).sum(axis=0)
        result.append(
            pd.DataFrame(
                dict(
                    age=len(volumes) - 1 - i,
                    jump=volumes[i, selected] / threshold[selected],
                    initial_return=returns[i, selected],
                    follow_volume=follow.mean(axis=0) / threshold[selected],
                    follow_return=np.prod(1 + returns[i + 1 : i + 5, selected], axis=0) - 1,
                    high_days=high.sum(axis=0),
                    duration=duration,
                ),
                index=np.asarray(codes)[selected],
            )
        )
    if not result:
        return pd.DataFrame()
    return pd.concat(result).sort_index()


def formation(days: list[str], tape: dict, actions: dict, prior: pd.DataFrame) -> dict:
    codes = prior.index.tolist()
    r, v = histories(days, codes, tape, actions)
    event = events(r, v, codes)
    if len(event) < 60:
        raise ValueError("Unexpectedly sparse event panel")
    x = prior.loc[event.index, list(BASE)].join(event)
    if not np.isfinite(x.values).all():
        raise ValueError("Invalid historical features")
    x["score"] = remove_controls((-x.duration).rank(), x[list(FULL)].rank())
    return dict(
        universe=codes,
        panel=x.to_dict(orient="split"),
        target=x.score.nlargest(20, keep="first").index.tolist(),
    )
