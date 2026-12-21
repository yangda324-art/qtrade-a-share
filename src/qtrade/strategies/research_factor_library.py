"""Local daily-bar implementation of Qlib Alpha158 and disclosed GJQuant examples."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.strategies.research_broker_factors import cross_section
from qtrade.strategies.research_signal_alpha import historical_arrays

WINDOWS = (5, 10, 20, 30, 60)
GUOJIN = ("Amount_Mean_20D", "ILLIQ_20D", "Volatility_60D", "Price_Chg20D", "Price_Chg120D")
EPS = 1e-12


def _corr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    a, b = x - x.mean(axis=0), y - y.mean(axis=0)
    denom = np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0))
    valid = (x.std(axis=0, ddof=1) > 2e-5) & (y.std(axis=0, ddof=1) > 2e-5)
    return np.divide((a * b).sum(axis=0), denom, out=np.full_like(denom, np.nan), where=valid)


def _shares(change: np.ndarray, prefix: str) -> dict:
    pos = np.maximum(change, 0).sum(axis=0)
    neg = np.maximum(-change, 0).sum(axis=0)
    total = pos + neg + EPS
    return {prefix + "P": pos / total, prefix + "N": neg / total, prefix + "D": (pos - neg) / total}


def _rolling(
    close: np.ndarray, high: np.ndarray, low: np.ndarray, volume: np.ndarray, n: int
) -> dict:
    c, h, lo, v = (x[-n:] for x in (close, high, low, volume))
    last = c[-1]
    prev = close[-n - 1 : -1]
    dc = c - prev
    dv = np.diff(volume[-n - 1 :], axis=0)
    gross = c / prev
    t = np.arange(n) - (n - 1) / 2
    centered = c - c.mean(axis=0)
    slope = (t @ centered) / (t @ t)
    explained = slope**2 * (t @ t)
    rsq = np.divide(
        explained,
        (centered**2).sum(axis=0),
        out=np.full_like(last, np.nan, dtype=float),
        where=c.std(axis=0, ddof=1) > 2e-5,
    )
    maxpos, minpos = h.argmax(axis=0) + 1, lo.argmin(axis=0) + 1
    top, bottom = h.max(axis=0), lo.min(axis=0)
    weight = np.abs(gross - 1) * v
    pos, neg = (dc > 0).mean(axis=0), (dc < 0).mean(axis=0)
    fields = dict(
        ROC=close[-n - 1] / last,
        MA=c.mean(axis=0) / last,
        STD=c.std(axis=0, ddof=1) / last,
        BETA=slope / last,
        RSQR=rsq,
        RESI=(centered[-1] - slope * t[-1]) / last,
        MAX=top / last,
        MIN=bottom / last,
        QTLU=np.quantile(c, 0.8, axis=0) / last,
        QTLD=np.quantile(c, 0.2, axis=0) / last,
        RANK=((c < last).sum(axis=0) + ((c == last).sum(axis=0) + 1) / 2) / n,
        RSV=(last - bottom) / (top - bottom + EPS),
        IMAX=maxpos / n,
        IMIN=minpos / n,
        IMXD=(maxpos - minpos) / n,
        CORR=_corr(c, np.log1p(v)),
        CORD=_corr(gross, np.log1p(v / volume[-n - 1 : -1])),
        CNTP=pos,
        CNTN=neg,
        CNTD=pos - neg,
        **_shares(dc, "SUM"),
        VMA=v.mean(axis=0) / (v[-1] + EPS),
        VSTD=v.std(axis=0, ddof=1) / (v[-1] + EPS),
        WVMA=weight.std(axis=0, ddof=1) / (weight.mean(axis=0) + EPS),
        **_shares(dv, "VSUM"),
    )
    return {f"{k}{n}": a for k, a in fields.items()}


def alpha158(bars: np.ndarray, volume: np.ndarray, vwap: np.ndarray) -> dict[str, np.ndarray]:
    """Inputs: 61 linked OHLC bars and volumes by name; only today's VWAP is needed."""
    if (
        volume.ndim != 2
        or volume.shape[0] != 61
        or bars.shape != (*volume.shape, 4)
        or vwap.shape != (volume.shape[1],)
        or any(not np.isfinite(x).all() or (x <= 0).any() for x in (bars, volume, vwap))
    ):
        raise ValueError("Require complete, positive 61-session fields")
    opened, high, low, close = bars.transpose(2, 0, 1)
    if (
        (low > np.minimum(opened, close)).any()
        or (high < np.maximum(opened, close)).any()
        or (vwap < low[-1] - 0.011).any()
        or (vwap > high[-1] + 0.011).any()
    ):
        raise ValueError("Bad OHLC or inconsistent value/volume units")
    o, h, lo, c = bars[-1].T
    upper, lower = h - np.maximum(o, c), np.minimum(o, c) - lo
    width = h - lo + EPS
    fields = dict(
        KMID=(c - o) / o,
        KLEN=(h - lo) / o,
        KMID2=(c - o) / width,
        KUP=upper / o,
        KUP2=upper / width,
        KLOW=lower / o,
        KLOW2=lower / width,
        KSFT=(2 * c - h - lo) / o,
        KSFT2=(2 * c - h - lo) / width,
        OPEN0=o / c,
        HIGH0=h / c,
        LOW0=lo / c,
        VWAP0=vwap / c,
    )
    for n in WINDOWS:
        fields.update(_rolling(close, high, low, volume, n))
    if len(fields) != 158:
        raise ValueError("Changed Alpha158 layout")
    return fields


def features(window: list[str], caps: dict, tape: dict, actions: dict) -> pd.DataFrame:
    """Keep the earlier reference universe; never use a future ex-date adjustment."""
    reference, _ = cross_section(window, caps, tape, actions)
    codes = list(reference.index)
    ret, _ = historical_arrays(window, codes, tape, actions)
    dates = window[-61:]
    rows = [[tape[d][c] for c in codes] for d in dates]
    if any(
        r["vendor_trade_status"] != "1" or r["observed_activity_blocked"]
        for day in rows
        for r in day
    ):
        raise ValueError("Inactive rolling bar")
    bars = np.array(
        [[[r[k] for k in ("open", "high", "low", "close")] for r in day] for day in rows],
        dtype=float,
    )
    volume = np.array([[r["volume"] for r in day] for day in rows], dtype=float)
    amount = np.array([[r["amount"] for r in day] for day in rows[-20:]], dtype=float)
    if not np.isfinite(amount).all() or (amount <= 0).any() or (volume <= 0).any():
        raise ValueError("Unavailable turnover")
    # Rebase prices to today's close, and volumes to today's share count, not cash returns.
    linked = np.cumprod(1 + ret[-61:], axis=0)
    price = linked / linked[-1] * bars[-1, :, 3]
    bars = (bars * (price / bars[:, :, 3])[:, :, None]).round(10)
    for j, d in enumerate(dates[1:], 1):
        for i, c in enumerate(codes):
            event = actions.get((c, d))
            if event:
                volume[:j, i] *= float(event["share_multiplier"])
    fields = alpha158(bars, volume.round(10), amount[-1] / volume[-1])
    fields.update(
        Amount_Mean_20D=amount.mean(axis=0),
        ILLIQ_20D=(np.abs(ret[-20:]) / amount).mean(axis=0) * 1e8,
        Volatility_60D=ret[-60:].std(axis=0, ddof=1),
        Price_Chg20D=np.prod(1 + ret[-20:], axis=0) - 1,
        Price_Chg120D=np.prod(1 + ret[-120:], axis=0) - 1,
    )
    return pd.DataFrame(fields, index=codes).join(reference)
