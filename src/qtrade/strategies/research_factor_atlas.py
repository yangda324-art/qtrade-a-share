"""Additional published historical features for the A-share catalog. No labels."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.strategies.research_signal_alpha import historical_arrays

SERIES = ("CLOSE", "OPEN", "HIGH", "LOW", "VWAP", "VOLUME")
ALIASES = {
    **{f"{s}0": f"{s}0" for s in SERIES[1:5]},
    **{f"CLOSE{lag}": f"ROC{lag}" for lag in (5, 10, 20, 30)},
}
CONSTANTS = ("CLOSE0", "VOLUME0")

VOLATILITY = {
    "PK20": "Parkinson: sqrt(mean(log(H/L)^2)/(4*log(2)))",
    "GK20": "Garman-Klass: sqrt(mean(0.5*log(H/L)^2-(2*log(2)-1)*log(C/O)^2))",
    "RS20": "Rogers-Satchell: sqrt(mean(log(H/C)*log(H/O)+log(L/C)*log(L/O)))",
    "GKYZ20": "sqrt(GK20^2 + mean(log(O/Cprev)^2))",
    "YZ20": "sqrt(var(log(O/Cprev))+k*var(log(C/O))+(1-k)*RS20^2), k=0.34/(1.34+21/19)",
}
FLOW = {
    "CMF20": "sum(V*(2*C-H-L)/(H-L))/sum(V); flat bar flow=0",
    "FI13": "EMA13(diff(C)*V), adjust=False, 60 bars",
    "EMV14": "mean14(1e8*diff((H+L)/2)*(H-L)/V)",
    "OBV60": "sum(if C<Cprev then -V else V); first bar +V",
    "VPT60": "sum((C/Cprev-1)*V) over 59 changes within 60 bars",
    "NVI60": "1000*product(C/Cprev if V<Vprev else 1) over 59 changes",
}


def indicators(bars: np.ndarray) -> dict[str, np.ndarray]:
    """60 x symbols x [open, high, low, close, volume, VWAP], already linked."""
    if (
        bars.ndim != 3
        or bars.shape[::2] != (60, 6)
        or not np.isfinite(bars).all()
        or (bars <= 0).any()
    ):
        raise ValueError("Need complete positive 60-session history")
    o, h, lo, c, v, p = bars.transpose(2, 0, 1)
    if (lo > np.minimum(o, c)).any() or (h < np.maximum(o, c)).any():
        raise ValueError("Invalid daily range")
    lagged = {}
    for name, x in zip(SERIES, (c, o, h, lo, p, v), strict=True):
        ratio = x / (v[-1] + 1e-12 if name == "VOLUME" else c[-1])
        for lag in range(60):
            lagged[f"{name}{lag}"] = ratio[-lag - 1]

    overnight = np.log(o[-20:] / c[-21:-1])
    intraday = np.log(c[-20:] / o[-20:])
    span2 = np.log(h[-20:] / lo[-20:]) ** 2
    gk = 0.5 * span2 - (2 * np.log(2) - 1) * intraday**2
    rs = (np.log(h / c) * np.log(h / o) + np.log(lo / c) * np.log(lo / o))[-20:].mean(axis=0)
    k = 0.34 / (1.34 + 21 / 19)
    flow = np.divide(2 * c - h - lo, h - lo, out=np.zeros_like(c, dtype=float), where=h > lo)
    force = pd.DataFrame(np.diff(c, axis=0) * v[1:]).ewm(span=13, adjust=False).mean()
    emv = np.diff((h + lo) / 2, axis=0) * (h - lo)[1:] / v[1:]
    gross = c[1:] / c[:-1]
    return dict(
        lagged,
        PK20=np.sqrt(span2.mean(axis=0) / (4 * np.log(2))),
        GK20=np.sqrt(gk.mean(axis=0)),
        RS20=np.sqrt(rs),
        GKYZ20=np.sqrt((gk + overnight**2).mean(axis=0)),
        YZ20=np.sqrt(
            overnight.var(axis=0, ddof=1) + k * intraday.var(axis=0, ddof=1) + (1 - k) * rs
        ),
        CMF20=(flow[-20:] * v[-20:]).sum(axis=0) / v[-20:].sum(axis=0),
        FI13=force.iloc[-1].to_numpy(),
        EMV14=1e8 * emv[-14:].mean(axis=0),
        OBV60=v[0] + np.where(gross < 1, -v[1:], v[1:]).sum(axis=0),
        VPT60=((gross - 1) * v[1:]).sum(axis=0),
        NVI60=1000 * np.where(v[1:] < v[:-1], gross, 1).prod(axis=0),
    )


def additions(window: list[str], base: pd.DataFrame, tape: dict, actions: dict) -> pd.DataFrame:
    """Reuse the original universe and cross-check exact aliases before dropping them."""
    codes = list(base.index)
    returns, _ = historical_arrays(window, codes, tape, actions)
    dates = window[-60:]
    bars = np.empty((60, len(codes), 6))
    mult = np.ones(bars.shape[:2])
    for i, d in enumerate(dates):
        for j, code in enumerate(codes):
            r = tape[d][code]
            if r["vendor_trade_status"] != "1" or r["observed_activity_blocked"]:
                raise ValueError("Inactive bar")
            bars[i, j] = r["open"], r["high"], r["low"], r["close"], r["volume"], r["amount"]
            if (code, d) in actions:
                mult[i, j] = float(actions[code, d]["share_multiplier"])
    _, h, lo, c, v, p = bars.transpose(2, 0, 1)
    if (v <= 0).any():
        raise ValueError("Missing volume")
    p /= v
    if (p < lo - 0.011).any() or (p > h + 0.011).any():
        raise ValueError("VWAP outside daily range")
    linked = np.cumprod(1 + returns[-60:], axis=0)
    scale = linked / linked[-1] * c[-1] / c
    bars[:, :, :4] *= scale[:, :, None]
    p *= scale
    v *= mult[::-1].cumprod(axis=0)[::-1] / mult
    values = indicators(bars.round(10))
    for alias, key in ALIASES.items():
        if not np.allclose(values.pop(alias), base[key], rtol=1e-8, atol=1e-10):
            raise ValueError(f"Unverified alias {alias}")
    for name in CONSTANTS:
        if not np.allclose(values.pop(name), 1, rtol=0, atol=1e-10):
            raise ValueError(f"Nonconstant {name}")
    return pd.DataFrame(values, index=base.index)
