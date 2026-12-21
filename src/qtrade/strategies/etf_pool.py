"""Frozen intraday hypotheses using completed ETF bars only."""

from __future__ import annotations

import numpy as np

from qtrade.strategies.etf_ten import summarize

HISTORY = 21
SLOTS = (6, 30)
NAMES = (
    "selling_climax",
    "attention",
    "half_session",
    "risk_on",
    "breadth",
    "demand",
    "skew",
    "reclaim",
    "late_rebound",
    "pullback",
)
# These are risk buckets, not a claim of index equivalence or independence.
THEMES = {
    "hk_med": "513060 159570 513120 520880 520500 159892 520700 159506 159316",
    "hk_net": "513130 159262 513040 513330 159131 513980 520980 513050 159605",
    "hk_fin": "513090 513750",
    "hk_div": "513530 513630",
    "hk_index": "159920",
    "us": "513400 513650 159502",
    "de": "513030",
    "jp": "159866",
    "rates": "511090 511130 511520",
    "convertible": "511380",
    "gold": "159934 518600",
    "soy": "159985",
}
GROUP = {
    code + (".SZ" if code.startswith("1") else ".SH"): theme
    for theme, codes in THEMES.items()
    for code in codes.split()
}


def representatives(mask: np.ndarray, liquidity: np.ndarray, symbols: list[str]) -> np.ndarray:
    """Choose the most liquid eligible member ex ante; ties by ascending code."""
    if mask.shape != liquidity.shape or mask.shape[-1] != len(symbols):
        raise ValueError("Unaligned selection")
    selected = np.zeros_like(mask, dtype=bool)
    for theme in THEMES:
        best = np.full(mask.shape[:-1], -1.0)
        winner = np.full(mask.shape[:-1], -1)
        for k in sorted(range(len(symbols)), key=symbols.__getitem__):
            if GROUP[symbols[k]] != theme:
                continue
            take = mask[..., k] & (liquidity[..., k] > best)
            best[take] = liquidity[..., k][take]
            winner[take] = k
        idx = np.nonzero(winner >= 0)
        selected[(*idx, winner[idx])] = True
    return selected


def signals(
    candles: np.ndarray,
    halves: np.ndarray,
    late: np.ndarray,
    intraday: np.ndarray,
    symbols: list[str],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Return pre-selection masks and trailing liquidity. No forward labels."""
    f = summarize(candles)
    n = len(candles)
    if (
        set(symbols) != GROUP.keys()
        or len(symbols) != len(GROUP)
        or n <= HISTORY
        or f["r"].shape != (n, 2, len(symbols))
        or halves.shape != f["r"].shape
        or late.shape != (n, len(symbols))
        or intraday.shape != late.shape
        or any(not np.isfinite(x).all() for x in (halves, late, intraday))
    ):
        raise ValueError("Incomplete panel or universe")
    themes = np.asarray([GROUP[s] for s in symbols])
    equity = np.isin(themes, ["us", "de", "jp"]) | np.char.startswith(themes, "hk_")
    # At the AM signal only yesterday's PM is known. At PM use today's AM.
    previous = np.stack((halves[:-1, 1], halves[1:, 0]), axis=1)
    q = np.empty_like(f["r"][HISTORY:])
    masks = {key: np.zeros_like(q, dtype=bool) for key in NAMES}
    for d in range(HISTORY, n):
        prior = slice(d - 20, d)
        i = d - HISTORY
        r, v = f["r"][d], f["v"][d]
        a = np.abs(f["r"][prior]).mean(axis=0)
        q[i] = np.median(f["v"][prior], axis=0)
        prev_scale = np.abs(previous[d - 21 : d - 1]).mean(axis=0)
        risk_on = (r[:, themes == "gold"].mean(axis=1) < 0) & (
            r[:, themes == "rates"].mean(axis=1) < 0
        )
        breadth = np.zeros_like(r, dtype=bool)
        for theme in THEMES:
            cols = themes == theme
            if cols.sum() > 1:
                up = r[:, cols] > 0
                strong = (up.mean(axis=1) >= 0.75) & (
                    r[:, cols].mean(axis=1) > a[:, cols].mean(axis=1)
                )
                breadth[:, cols] = up & strong[:, None]

        o, _, low, c, _, amt = np.moveaxis(candles[d], -1, 0)
        changes = c / np.concatenate((o[..., :1], c[..., :-1]), axis=-1) - 1
        norm = np.sum(changes**2, axis=-1) ** 1.5
        skew = np.divide(
            np.sqrt(6) * np.sum(changes**3, axis=-1),
            norm,
            out=np.zeros_like(norm),
            where=norm > 0,
        )
        floor = low[..., :3].min(axis=-1)
        rebound = np.zeros_like(r, dtype=bool)
        rebound[0] = (late[d - 1] < -np.abs(late[d - 21 : d - 1]).mean(axis=0)) & (r[0] > 0)
        trend = intraday[d - 5 : d]
        masks["selling_climax"][i] = (r < -a) & (v > 2 * q[i]) & f["last"][d]
        masks["attention"][i] = v > np.quantile(f["v"][prior], 0.9, axis=0)
        masks["half_session"][i] = (previous[d - 1] > prev_scale) & (r > 0)
        masks["risk_on"][i] = risk_on[:, None] & equity & (r > 0)
        masks["breadth"][i] = breadth
        masks["demand"][i] = (
            (c[..., 2] < o[..., 0])
            & (c[..., 5] > o[..., 3])
            & (v > q[i])
            & (amt[..., 3:].sum(axis=-1) > amt[..., :3].sum(axis=-1))
        )
        masks["skew"][i] = skew < -1
        masks["reclaim"][i] = (
            (low[..., 3:].min(axis=-1) < floor) & (c[..., -1] > floor) & (f["discount"][d] < 0)
        )
        masks["late_rebound"][i] = rebound
        masks["pullback"][i] = (
            ((trend > 0).sum(axis=0) >= 4) & (trend.sum(axis=0) > 0) & (-a < r) & (r < 0)
        )
    return masks, q
