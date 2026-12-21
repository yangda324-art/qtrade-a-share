"""Cross-sectional peak-day activity and its incremental interaction with recency."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.strategies.research_volatility import remove_controls

ARMS = ("base", "add", "interaction")
COLS = ["P", "V", "X"]


def relative_volume(code: str, peak_window: list[str], tape: dict, actions: dict) -> float | None:
    """Last date is the peak; compare only with preceding days in peak-date units."""
    if len(peak_window) != 21 or peak_window != sorted(set(peak_window)):
        raise ValueError("Expected the peak and 20 preceding sessions")
    volumes = []
    scale = 1.0
    for day in reversed(peak_window):
        row = tape[day].get(code)
        if not row or row["vendor_trade_status"] != "1" or row["observed_activity_blocked"]:
            return None
        if row["adjustflag"] != "3":
            raise ValueError("Expected unadjusted volume")
        v = row["volume"]
        if v is None or not np.isfinite(v) or v <= 0:
            return None
        volumes.append(v * scale)
        event = actions.get((code, day))
        if event:
            multiplier = float(event["share_multiplier"])
            if event["announcement_date"] > day or not np.isfinite(multiplier) or multiplier <= 0:
                raise ValueError("Invalid distribution terms")
            # The ex-date bar is already in new units; only older bars need conversion.
            scale *= multiplier
    return volumes[0] / float(np.median(volumes[1:]))


def peak_ratios(days: list[str], age: pd.Series, tape: dict, actions: dict) -> pd.Series:
    """Use a longer prefix than the high search, never an incomplete reference median."""
    if not 241 <= len(days) <= 260 or days != sorted(set(days)):
        raise ValueError("Invalid signal history")
    ratios = {}
    for c, n in age.items():
        if not 0 <= n < 240 or int(n) != n:
            raise ValueError("Invalid high age")
        stop = len(days) - int(n)
        ratios[c] = None if stop < 21 else relative_volume(c, days[stop - 21 : stop], tape, actions)
    return pd.Series(ratios, dtype=float)


def _scale(values: pd.Series) -> pd.Series:
    sd = values.std(ddof=0)
    if not np.isfinite(sd) or sd < 1e-10:
        raise ValueError("Degenerate feature")
    return values / sd


def design(recency: pd.Series, controls: pd.DataFrame, ratios: pd.Series) -> pd.DataFrame:
    """Successive projections preserve the original recency sort in every nested fit."""
    if not recency.index.equals(controls.index) or not recency.index.equals(ratios.index):
        raise ValueError("Unaligned cross section")
    valid = ratios.notna()
    if valid.mean() < 0.70 or not np.isfinite(ratios[valid]).all() or (ratios[valid] <= 0).any():
        raise ValueError("Insufficient or invalid peak volumes")
    p = _scale(recency - recency.mean())
    ranks = ratios[valid].rank()
    z = _scale(ranks - ranks.mean())
    fixed = controls.loc[valid].assign(P=p[valid])
    v = remove_controls(z, fixed)
    x = remove_controls(p[valid] * z, fixed.assign(V=v))
    return pd.DataFrame(
        dict(
            P=p,
            V=_scale(v.reindex(p.index, fill_value=0.0)),
            X=_scale(x.reindex(p.index, fill_value=0.0)),
        )
    )


def slopes(frame: pd.DataFrame, future: pd.Series) -> dict:
    if not frame.index.equals(future.index) or not np.isfinite(future).all():
        raise ValueError("Missing or unaligned training label")
    x = frame[COLS].to_numpy()
    if not np.allclose(x.T @ x / len(x), np.eye(3), rtol=0, atol=1e-8):
        raise ValueError("Overlapping predictors")
    y = future.rank()
    b = np.linalg.lstsq(x, _scale(y - y.mean()).to_numpy(), rcond=None)[0]
    return dict(zip(COLS, b.tolist(), strict=True))


def fit(train: dict) -> dict:
    if len(train) != 48 or any(
        not "2021-01-04" <= d < r["exit"] <= "2022-12-30" for d, r in train.items()
    ):
        raise ValueError("Require 48 matured training dates")
    beta = pd.DataFrame([r["beta"] for r in train.values()], columns=COLS)
    if not np.isfinite(beta.values).all() or beta.P.mean() <= 0:
        raise ValueError("Invalid fit or reversed original recency direction")
    return beta.mean().to_dict()


def forecasts(frame: pd.DataFrame, beta: dict) -> pd.DataFrame:
    contributions = frame[COLS].mul(pd.Series(beta), axis="columns").cumsum(axis=1)
    contributions.columns = ARMS
    return contributions
