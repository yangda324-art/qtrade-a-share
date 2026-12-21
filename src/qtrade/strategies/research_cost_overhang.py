"""Finite-window reference cost on circulating shares, not an investor ledger."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.strategies.research_signal_alpha import historical_arrays
from qtrade.strategies.research_volatility import remove_controls


def costs(
    close: np.ndarray,
    vwap: np.ndarray,
    turn: np.ndarray,
    listed: np.ndarray,
    multiplier: np.ndarray,
    cash: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Time by name. Only the anchor diagnostic assigns prices to unknown inventory."""
    if (
        turn.ndim != 2
        or not len(turn)
        or close.shape != (len(turn) + 1, turn.shape[1])
        or any(v.shape != turn.shape for v in (vwap, listed, multiplier, cash))
        or any(
            not np.isfinite(v).all() or (v <= 0).any()
            for v in (turn, listed, close, vwap, multiplier)
        )
        or (turn > 1).any()
        or not np.isfinite(cash).all()
        or (cash < 0).any()
    ):
        raise ValueError("Invalid cost window")
    w = np.zeros(turn.shape[1])
    amount = np.zeros_like(w)
    by_close = np.zeros_like(w)
    anchored = close[0].copy()
    for i, h in enumerate(turn):
        m, div = multiplier[i], cash[i]
        # Unknown newly circulating shares dilute surviving identifiable lots.
        carry = 1 - h
        if i:
            carry = carry * np.minimum(1, listed[i - 1] * m / listed[i])
        amount = carry * (amount - w * div) / m + h * vwap[i]
        by_close = carry * (by_close - w * div) / m + h * close[i + 1]
        anchored = carry * (anchored - div) / m + (1 - carry) * vwap[i]
        w = carry * w + h
    if (w <= 0).any() or (w > 1 + 1e-12).any() or (amount <= 0).any():
        raise ValueError("Invalid surviving mass or cost")
    return w, amount / w, by_close / w, anchored


def estimate(
    days: list[str], history: dict, actions: dict, codes: list[str], panel: dict, stop: int
) -> pd.DataFrame:
    """Stop is the exclusive as-of row in the historical daily arrays."""
    returns, _ = historical_arrays(days, codes, history, actions)
    listed, h, price = (
        np.column_stack([panel[c][k][stop - 240 : stop] for c in codes]) for k in range(3)
    )
    close = np.array([[history[d][c]["close"] for c in codes] for d in days], dtype=float)
    m = np.ones_like(h)
    cash = np.zeros_like(h)
    for i, d in enumerate(days[1:]):
        for j, c in enumerate(codes):
            event = actions.get((c, d))
            if event:
                m[i, j] = float(event["share_multiplier"])
                cash[i, j] = float(event["cash_per_share_before_tax"])
    if not np.isfinite(h).all():
        i, j = np.argwhere(~np.isfinite(h))[0]
        raise ValueError(f"Unavailable turnover: {codes[j]} {days[i + 1]}")
    w, cost, alternative, anchored = costs(close, price, h, listed, m, cash)
    frame = pd.DataFrame(
        dict(
            mass=w,
            cost=cost,
            close=close[-1],
            cgo=1 - cost / close[-1],
            close_cgo=1 - alternative / close[-1],
            anchor_cgo=1 - anchored / close[-1],
            turn240=h.mean(axis=0),
        ),
        index=codes,
    )
    for n in (60, 120, 240):
        frame[f"r{n}"] = np.prod(1 + returns[-n:], axis=0) - 1
    if not np.isfinite(frame.values).all():
        raise ValueError("Undefined estimate")
    return frame


def independent(frame: pd.DataFrame, prior: dict) -> tuple[pd.Series, pd.DataFrame, pd.Series]:
    if prior["codes"] != frame.index.tolist() or not frame.index.is_unique:
        raise ValueError("Changed source universe")
    x = pd.DataFrame(prior["controls"], index=frame.index)
    x["delay"] = prior["d1"]
    for k in ("r60", "r120", "r240", "turn240"):
        x[k] = frame[k]
    raw = frame.loc[frame["mass"] >= 0.8, "cgo"]
    controls = x.loc[raw.index].rank()
    if controls.shape[1] != 26 or len(raw) < 100:
        raise ValueError("Incomplete cost controls or pool")
    return raw, controls, remove_controls(raw.rank(), controls)
