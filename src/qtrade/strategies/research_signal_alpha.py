"""Three daily historical candidates, each isolated from the same old characteristics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.strategies.research_volatility import remove_controls

FACTORS = ("recency", "down_volume", "down_beta")


def _beta(r: np.ndarray, m: np.ndarray) -> np.ndarray:
    if len(m) < 20:
        raise ValueError("Insufficient market variation: too few sessions")
    centered = m - m.mean()
    variance = centered @ centered
    if variance < 1e-16:
        raise ValueError("Insufficient market variation")
    return centered @ (r - r.mean(axis=0)) / variance


def features(r: np.ndarray, market: np.ndarray, volumes: np.ndarray) -> dict[str, np.ndarray]:
    """Rows are sessions. Volumes already refer to signal-date share units."""
    if (
        r.ndim != 2
        or r.shape[0] != 240
        or volumes.shape != (20, r.shape[1])
        or market.shape != (120,)
        or any(not np.isfinite(arr).all() for arr in (r, market, volumes))
        or (r <= -1).any()
        or (market <= -1).any()
        or (volumes <= 0).any()
    ):
        raise ValueError("Invalid historical factor windows")
    wealth = np.cumprod(1 + r, axis=0)
    peak = wealth.max(axis=0)
    # Search backwards so repeated (numerically equal) highs use the latest date.
    recent = -np.isclose(wealth[::-1], peak, rtol=1e-12, atol=0).argmax(axis=0)
    short = r[-20:]
    down = short < 0
    freq = down.mean(axis=0)
    excess = (volumes * down).sum(axis=0) / volumes.sum(axis=0) - freq
    beta = _beta(r[-120:], market)
    neg = market < 0
    asymmetric = _beta(r[-120:][neg], market[neg]) - beta
    return dict(
        recency=recent,
        down_volume=excess,
        down_beta=asymmetric,
        proximity=wealth[-1] / peak,
        down_freq=freq,
        beta=beta,
        ret=np.prod(1 + short, axis=0) - 1,
        vol=short.std(axis=0, ddof=1),
        downside=np.sqrt(np.mean(np.minimum(0, r[-60:]) ** 2, axis=0)),
    )


def historical_arrays(
    days: list[str],
    codes: list[str],
    history: dict,
    actions: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Link each distribution only on its ex-date; scale only earlier shares."""
    if len(days) != 241 or days != sorted(set(days)):
        raise ValueError("Need 241 ordered closes")
    closes = np.array([[history[d][c]["close"] for c in codes] for d in days], dtype=float)
    if not np.isfinite(closes).all() or (closes <= 0).any():
        raise ValueError("Invalid closes")
    proceeds = closes[1:].copy()
    volume = np.empty((20, len(codes)))
    scale = np.ones(len(codes))
    for i in reversed(range(240)):
        d = days[i + 1]
        for j, c in enumerate(codes):
            row = history[d][c]
            if row["adjustflag"] != "3":
                raise ValueError("Require unadjusted bars")
            if i >= 220:
                volume[i - 220, j] = row["volume"] * scale[j]
            event = actions.get((c, d))
            if event:
                mult = float(event["share_multiplier"])
                if event["announcement_date"] > d or not np.isfinite(mult) or mult <= 0:
                    raise ValueError("Invalid or unavailable distribution")
                proceeds[i, j] = closes[i + 1, j] * mult + float(event["cash_per_share_before_tax"])
                if i >= 220:
                    scale[j] *= mult
            elif not abs(row["preclose"] - closes[i, j]) <= 0.011:
                raise ValueError(f"Unresolved ex-date {d} {c}")
    return proceeds / closes[:-1] - 1, volume


def cross_section(
    days: list[str], history: dict, market: dict, actions: dict, caps: dict
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    codes = sorted(caps)
    returns, volume = historical_arrays(days, codes, history, actions)
    idx = np.array([market[d] for d in days[-121:]], dtype=float)
    if (idx <= 0).any() or not np.isfinite(idx).all() or len(codes) < 30:
        raise ValueError("Invalid market index or pool")
    raw = pd.DataFrame(features(returns, idx[1:] / idx[:-1] - 1, volume), index=codes)
    for c in codes:
        a = caps[c]
        if (
            a["status"] != "ok"
            or a["notice"] >= days[-1]
            or a["effective"] > days[-1]
            or not 0 < a["listed"] <= a["shares"]
        ):
            raise ValueError("Unavailable historical shares")
    raw["turnover"] = volume.mean(axis=0) / np.array([caps[c]["listed"] for c in codes])
    for field in ("total", "float"):
        raw[field] = [float(caps[c][field]) for c in codes]
    if not np.isfinite(raw.values).all() or (raw[["total", "float"]] <= 0).any().any():
        raise ValueError("Invalid cross section")
    controls = raw.drop(columns=list(FACTORS)).rank()
    scores = pd.DataFrame({k: remove_controls(raw[k].rank(), controls) for k in FACTORS})
    return raw, controls, scores
