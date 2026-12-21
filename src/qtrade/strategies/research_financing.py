"""One-sided, two-endpoint divergence of margin buying share and five-day returns."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.strategies.research_signal_alpha import historical_arrays


def formation(
    days: list[str], tape: dict, actions: dict, market: dict, section: dict, buys: dict
) -> pd.DataFrame:
    codes = sorted(buys)
    if not codes or len(days) != 241 or days[-1] >= "2023":
        raise ValueError("Wrong development history")
    returns, _ = historical_arrays(days, codes, tape, actions)
    amount = np.array([[tape[d][c]["amount"] for c in codes] for d in days[-60:]], dtype=float)
    initial, final = amount[-7], amount[-2]
    buy0, buy1 = np.array([buys[c] for c in codes], dtype=float).T
    if (
        (amount <= 0).any()
        or (buy0 < 0).any()
        or (buy1 < 0).any()
        or (buy0 > initial).any()
        or (buy1 > final).any()
    ):
        raise ValueError("Invalid turnover or financing amount")
    b0, b1 = buy0 / initial, buy1 / final
    delta = b1 - b0
    ret5 = np.prod(1 + returns[-6:-1], axis=0) - 1
    for v in (delta, ret5):
        v[np.abs(v) < 1e-12] = 0
    rise = np.maximum(delta, 0)
    dip = np.maximum(-ret5, 0)
    index = np.array([market[d] for d in days[-121:]])
    m = index[1:] / index[:-1] - 1
    m -= m.mean()
    if m @ m < 1e-16:
        raise ValueError("Degenerate market returns")
    x = pd.DataFrame(
        dict(
            buy0=buy0,
            buy1=buy1,
            b0=b0,
            b1=b1,
            delta=delta,
            ret5=ret5,
            rise=rise,
            dip=dip,
            score=rise * dip,
            amount_change=final / initial - 1,
            sh=[int(c.startswith("sh.")) for c in codes],
            total=[float(section[c]["total"]) for c in codes],
            floating=[float(section[c]["float"]) for c in codes],
            ret20=np.prod(1 + returns[-20:], axis=0) - 1,
            vol20=returns[-20:].std(axis=0, ddof=1),
            beta120=(m @ returns[-120:]) / (m @ m),
            amount60=amount.mean(axis=0),
            signal_return=returns[-1],
        ),
        index=codes,
    )
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Missing input")
    return x
