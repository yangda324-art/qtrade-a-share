"""Fixed Phase 23 constraints on G150 target slots; no exposure or order timing changes."""

from __future__ import annotations

import numpy as np
import pandas as pd

ARMS = ("equal", "size", "dual")
SLOTS = 20
LIMIT = 5


def ranked(
    codes: np.ndarray, scores: np.ndarray, caps: np.ndarray, amounts: np.ndarray
) -> pd.DataFrame:
    frame = pd.DataFrame(dict(score=scores, cap=caps, amount=amounts), index=codes)
    if (
        not frame.index.is_unique
        or frame.index.hasnans
        or len(frame) < SLOTS
        or not np.isfinite(frame.to_numpy()).all()
        or frame.score.nunique() < 2
        or (frame[["cap", "amount"]] <= 0).any().any()
    ):
        raise ValueError("Incomplete or ambiguous G150 cross-section")
    for col in ("cap", "amount"):
        frame[col + "_pct"] = (frame[col].rank(method="average") - 0.5) / len(frame)
    frame["tiny"] = frame.cap_pct < 0.10
    frame["thin"] = frame.amount_pct < 0.10
    frame = frame.iloc[np.lexsort((codes, -scores))].copy()
    frame["priority"] = np.arange(1, len(frame) + 1)
    return frame


def select(frame: pd.DataFrame, arm: str) -> list[str]:
    if arm not in ARMS:
        raise ValueError(arm)
    names = []
    small = thin = 0
    for row in frame.itertuples():
        if arm != "equal" and row.tiny and small >= LIMIT:
            continue
        if arm == "dual" and row.thin and thin >= LIMIT:
            continue
        names.append(str(row.Index))
        small += int(row.tiny)
        thin += int(row.thin)
        if len(names) == SLOTS:
            return names
    raise ValueError("Not enough eligible stocks; no relaxation permitted")
