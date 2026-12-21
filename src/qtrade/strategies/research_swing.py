"""Ex-date-only total returns and ten fixed cross-sectional scores."""

from __future__ import annotations

import numpy as np
import pandas as pd

NAMES = (
    "low_vol",
    "low_residual",
    "low_max",
    "near_high",
    "illiquidity",
    "day_night",
    "persistence",
    "volume_reversal",
    "yield",
    "defensive",
)
HISTORY = 240


def scores(
    history: list[dict[str, dict]],
    symbols: list[str],
    actions: dict[tuple[str, str], dict],
    index_closes: np.ndarray,
    endings: dict[str, str],
) -> pd.DataFrame:
    """One prior close plus 240 sessions, ending exactly at the signal close."""
    if len(history) != HISTORY + 1 or index_closes.shape != (HISTORY + 1,):
        raise ValueError("Wrong history length")
    market = index_closes[1:] / index_closes[:-1] - 1
    m = market[-60:] - market[-60:].mean()
    if not np.isfinite(m).all() or m @ m <= 0:
        raise ValueError("Invalid market history")
    features = {}
    for code in symbols:
        rows = [row.get(code) for row in history]
        if not all(rows) or rows[-1]["vendor_is_st"] != "0":
            continue
        if code in endings and rows[-1]["session_date"] >= endings[code]:
            continue
        if any(r["observed_activity_blocked"] or r["vendor_trade_status"] != "1" for r in rows[1:]):
            continue
        closes = np.array([r["close"] for r in rows], dtype=float)
        prices = np.array([(r["open"], r["amount"]) for r in rows[1:]], dtype=float)
        if (
            not np.isfinite(prices).all()
            or not np.isfinite(closes).all()
            or (prices <= 0).any()
            or (closes <= 0).any()
        ):
            continue
        opened, amount = prices.T
        cash, shares = np.zeros(HISTORY), np.ones(HISTORY)
        dividends = 0.0
        for i, row in enumerate(rows[1:]):
            e = actions.get((code, row["session_date"]))
            if e:
                if e["announcement_date"] > row["session_date"]:
                    raise ValueError("Unknown ex-date terms")
                cash[i], shares[i] = e["cash_per_share_before_tax"], e["share_multiplier"]
                dividends = (dividends + cash[i]) / shares[i]
        r = (closes[1:] * shares + cash) / closes[:-1] - 1
        overnight = (opened * shares + cash) / closes[:-1]
        intraday = closes[1:] / opened
        total = np.cumprod(1 + r)
        residual = r[-60:] - (r[-60:] @ m) / (m @ m) * m
        features[code] = (
            -r[-60:].std(ddof=1),
            -residual.std(ddof=1),
            -r[-20:].max(),
            total[-1] / total.max(),
            (np.abs(r[-60:]) / amount[-60:]).mean(),
            np.log(intraday[-60:]).sum() - np.log(overnight[-60:]).sum(),
            np.sign(r[-120:]).mean(),
            -(np.prod(1 + r[-5:]) - 1) * amount[-5:].mean() / amount[-25:-5].mean(),
            dividends / closes[-1],
        )
    data = pd.DataFrame.from_dict(features, orient="index", columns=NAMES[:-1]).sort_index()
    data["defensive"] = data[["low_vol", "yield"]].rank().mean(axis=1)
    if not np.isfinite(data.to_numpy()).all():
        raise ValueError("Nonfinite cross section")
    return data
