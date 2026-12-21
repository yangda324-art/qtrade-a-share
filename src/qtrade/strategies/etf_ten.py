"""Fixed, long-only research hypotheses. No execution or fitted parameters."""

from __future__ import annotations

import numpy as np

HISTORY = 20
# Number of completed 5-minute bars at signal time (Shanghai).
SLOTS = (6, 15, 30, 38)
NAMES = (
    "quiet_break",
    "smooth_trend",
    "vwap_discount",
    "selling_climax",
    "peer_discount",
    "leader",
    "absorption",
    "impact",
    "defensive",
    "clock",
)
DEFENSIVE = {"159934.SZ", "518600.SH", "511090.SH", "511130.SH", "511520.SH"}


def summarize(candles: np.ndarray) -> dict[str, np.ndarray]:
    """Day x clock x instrument x six completed bars x OHLC, volume, amount."""
    if (
        candles.ndim != 5
        or candles.shape[-2:] != (6, 6)
        or not np.isfinite(candles).all()
        or (candles[..., :4] <= 0).any()
        or (candles[..., 4:] < 0).any()
    ):
        raise ValueError("Invalid signal panel")
    o, h, low, c, vol, amount = np.moveaxis(candles, -1, 0)
    v = amount.sum(axis=-1)
    if (v <= 0).any() or (vol.sum(axis=-1) <= 0).any():
        raise ValueError("Missing six-bar liquidity")
    width = h - low
    clv = np.divide(2 * c - h - low, width, out=np.zeros_like(width), where=width > 0)
    high = h[..., :-1].max(axis=-1)
    return {
        "r": c[..., -1] / o[..., 0] - 1,
        "v": v,
        "range": (high - low[..., :-1].min(axis=-1)) / o[..., 0],
        "break": c[..., -1] > high,
        "green": (c > o).sum(axis=-1),
        "last": c[..., -1] > o[..., -1],
        "discount": 1 - c[..., -1] * vol.sum(axis=-1) / v,
        "clv": (amount * clv).sum(axis=-1) / v,
    }


def _peers(
    past: np.ndarray, r: np.ndarray, scale: np.ndarray, q: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    discount = np.zeros_like(r, dtype=bool)
    leader = np.zeros_like(discount)
    for group in sorted(set(labels)):
        cols = np.flatnonzero(labels == group)
        if len(cols) < 2:
            continue
        history = past[:, :, cols].reshape(-1, len(cols))
        centered = history - history.mean(axis=0)
        norms = np.linalg.norm(centered, axis=0)
        unit = centered / np.where(norms > 0, norms, 1)
        corr = unit.T @ unit
        np.fill_diagonal(corr, -np.inf)
        other = cols[corr.argmax(axis=1)]
        spread = past[:, :, cols] - past[:, :, other]
        floor = spread.mean(axis=0) - 2 * spread.std(axis=0, ddof=1)
        discount[:, cols] = (
            (corr.max(axis=1) >= 0.8) & (r[:, cols] < 0) & (r[:, cols] - r[:, other] < floor)
        )
        for j in range(len(r)):
            order = cols[np.argsort(-q[j, cols], kind="stable")]
            n = (len(cols) + 3) // 4
            top, rest = order[:n], order[n:]
            if r[j, top].mean() > scale[j, top].mean():
                leader[j, rest] = r[j, rest] <= 0
    return discount, leader


def signals(
    candles: np.ndarray, returns: np.ndarray, symbols: list[str], groups: list[str]
) -> dict[str, np.ndarray]:
    """Use prior labels only for the clock effect; never touch the current day's label."""
    f = summarize(candles)
    if (
        f["r"].shape != returns.shape
        or returns.shape[1:] != (len(SLOTS), len(symbols))
        or len(returns) <= HISTORY
        or len(groups) != len(symbols)
        or len(set(symbols)) != len(symbols)
        or not DEFENSIVE.issubset(symbols)
        or "cross_border_equity" not in groups
    ):
        raise ValueError("Incompatible training history or ETF set")
    labels = np.asarray(groups)
    equities = labels == "cross_border_equity"
    defensive = np.array([s in DEFENSIVE for s in symbols])
    result = {name: np.zeros_like(returns[HISTORY:], dtype=bool) for name in NAMES}
    for i in range(HISTORY, len(returns)):
        past = slice(i - HISTORY, i)
        r, v = f["r"][i], f["v"][i]
        trailing = f["r"][past]
        a = np.abs(trailing).mean(axis=0)
        q = np.median(f["v"][past], axis=0)
        discount, leader = _peers(trailing, r, a, q, labels)
        pressure = np.abs(trailing) / f["v"][past]
        off = ((r[:, equities] < 0).mean(axis=1) >= 0.75) & (
            r[:, equities].mean(axis=1) < -a[:, equities].mean(axis=1)
        )
        y = returns[past]
        sd = y.std(axis=0, ddof=1)
        flags = {
            "quiet_break": f["break"][i] & (f["range"][i] < np.median(f["range"][past], axis=0)),
            "smooth_trend": (r > a) & (f["green"][i] >= 5),
            "vwap_discount": f["discount"][i] > 2 * np.abs(f["discount"][past]).mean(axis=0),
            "selling_climax": (r < -a) & (v > 2 * q) & f["last"][i],
            "peer_discount": discount,
            "leader": leader,
            "absorption": (r < 0) & (f["clv"][i] > 0.5),
            "impact": (r < -a) & (abs(r) / v > 2 * np.median(pressure, axis=0)),
            "defensive": off[:, None] & defensive,
            "clock": (sd > 0) & (y.mean(axis=0) > sd / np.sqrt(HISTORY)),
        }
        for name in NAMES:
            result[name][i - HISTORY] = flags[name]
    return result
