"""Five-session change in borrowed-share balances, scaled by prior ordinary turnover."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.strategies.research_signal_alpha import historical_arrays


def denominator(sessions: list[str], code: str, tape: dict, actions: dict) -> float:
    """Prior 60 traded volumes in share units at the OLD margin endpoint."""
    if len(sessions) != 60 or sessions != sorted(set(sessions)):
        raise ValueError("Expected exactly 60 sessions")
    scale = 1.0
    total = 0.0
    for day in reversed(sessions):
        value = tape[day][code]["volume"]
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Missing volume")
        total += value * scale
        event = actions.get((code, day))
        if event:
            if event["announcement_date"] > day:
                raise ValueError("Unknown distribution")
            scale *= float(event["share_multiplier"])
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Invalid reference volume")
    return total / 12


def formation(
    days: list[str], tape: dict, actions: dict, market: dict, section: dict, balances: dict
) -> pd.DataFrame:
    """No label/forward bar participates in construction or cross-sectional controls."""
    codes = sorted(balances)
    if len(days) != 241 or days[-1] >= "2023" or not codes:
        raise ValueError("Invalid signal history")
    volumes = np.array([denominator(days[-66:-6], c, tape, actions) for c in codes])
    old, new = np.array([balances[c] for c in codes], dtype=float).T
    if not np.isfinite([old, new]).all() or min(old.min(), new.min()) < 0:
        raise ValueError("Bad short balance")
    returns, _ = historical_arrays(days, codes, tape, actions)
    index = np.array([market[d] for d in days[-121:]])
    m = index[1:] / index[:-1] - 1
    m -= m.mean()
    if m @ m < 1e-16:
        raise ValueError("No market variation")
    amount = np.array([[tape[d][c]["amount"] for c in codes] for d in days[-60:]])
    frame = pd.DataFrame(
        dict(
            score=(old - new) / volumes,
            initial=old / volumes,
            total=[section[c]["total"] for c in codes],
            floating=[section[c]["float"] for c in codes],
            ret20=np.prod(1 + returns[-20:], axis=0) - 1,
            vol20=returns[-20:].std(axis=0, ddof=1),
            beta120=(m @ returns[-120:]) / (m @ m),
            amount60=amount.mean(axis=0),
            ret5=np.prod(1 + returns[-6:-1], axis=0) - 1,
            sh=[int(c.startswith("sh.")) for c in codes],
            both_zero=(old == 0) & (new == 0),
            normal_volume=volumes,
        ),
        index=codes,
    )
    if not np.isfinite(frame.to_numpy(dtype=float)).all() or (amount <= 0).any():
        raise ValueError("Incomplete controls")
    return frame
