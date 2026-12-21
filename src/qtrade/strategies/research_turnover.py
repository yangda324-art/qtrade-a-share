"""Historical, one-month formation signals. No prices after the signal close."""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import pandas as pd

MODELS = {"base": ["R", "T", "V"], "interaction": ["R", "T", "V", "X"]}


def characteristics(code: str, days: list[str], history: dict, actions: dict, cap: dict) -> dict:
    """Express older volumes in end-of-window units, not dividend-adjusted units."""
    d = days[-1]
    if (
        len(days) != 21
        or sorted(set(days)) != days
        or cap["status"] != "ok"
        or cap["notice"] >= d
        or cap["effective"] > d
        or not 0 < cap["listed"] <= cap["shares"]
    ):
        raise ValueError(f"Invalid formation window or shares: {code} {d}")
    rows = [history[day][code] for day in days]
    close = Decimal(str(rows[-1]["close"]))
    if close * cap["shares"] != Decimal(cap["total"]) or close * cap["listed"] != Decimal(
        cap["float"]
    ):
        raise ValueError("Unaligned closing price and capital")
    returns = []
    volume = 0.0
    for prev, day, row in zip(rows[:-1], days[1:], rows[1:], strict=True):
        event = actions.get((code, day))
        multiplier, cash = 1.0, 0.0
        if event:
            if event["announcement_date"] > day:
                raise ValueError("Unpublished distribution")
            multiplier = float(event["share_multiplier"])
            cash = float(event["cash_per_share_before_tax"])
        elif abs(row["preclose"] - prev["close"]) > 0.011:
            raise ValueError(f"Unresolved ex-date: {code} {day}")
        if row["volume"] <= 0 or row["adjustflag"] != "3":
            raise ValueError("Invalid formation data")
        returns.append((row["close"] * multiplier + cash) / prev["close"] - 1)
        volume = volume * multiplier + row["volume"]
    return dict(
        R=float(np.prod(1 + np.asarray(returns)) - 1),
        T=volume / 20 / cap["listed"],
        V=float(np.std(returns, ddof=1)),
        total=float(cap["total"]),
        listed=float(cap["float"]),
        recent_change=cap["effective"] > days[0],
    )


def _standardize(frame: pd.DataFrame) -> pd.DataFrame:
    sd = frame.std(ddof=0)
    if not np.isfinite(frame.to_numpy()).all() or (sd < 1e-10).any():
        raise ValueError("Missing or constant cross-sectional feature")
    return (frame - frame.mean()) / sd


def design(raw: pd.DataFrame) -> pd.DataFrame:
    """Remove the two same-date size ranks separately from every score column."""
    cols = ["R", "T", "V", "total", "listed"]
    if not raw.index.is_unique or not np.isfinite(raw[cols].to_numpy()).all():
        raise ValueError("Invalid security cross section")
    ranks = _standardize(raw[cols].rank())
    x = ranks[["R", "T", "V"]].copy()
    x["X"] = x["R"] * x["T"]
    controls = np.column_stack([np.ones(len(x)), ranks[["total", "listed"]]])
    exposure = np.linalg.lstsq(controls, x.to_numpy(), rcond=None)[0]
    return _standardize(x - controls @ exposure)


def slopes(x: pd.DataFrame, future: pd.Series) -> dict[str, dict]:
    """One cross section, equal importance per date when averaged outside."""
    if not future.index.equals(x.index) or not np.isfinite(future).all():
        raise ValueError("Unaligned or missing label")
    y = _standardize(future.rank().to_frame()).to_numpy().ravel()
    result = {}
    for model, cols in MODELS.items():
        beta, _, rank, _ = np.linalg.lstsq(x[cols].to_numpy(), y, rcond=None)
        if rank != len(cols):
            raise ValueError("Collinear factors")
        result[model] = dict(zip(cols, beta.tolist(), strict=True))
    return result


def training_weights(observations: dict) -> dict:
    if not observations or any(
        not "2021-01-04" <= day < obs["exit"] <= "2022-12-30" for day, obs in observations.items()
    ):
        raise ValueError("Training labels must mature by 2022")
    return {
        model: pd.DataFrame([obs["beta"][model] for obs in observations.values()]).mean().to_dict()
        for model in MODELS
    }


def forecast(x: pd.DataFrame, weights: dict) -> dict[str, pd.Series]:
    return {k: x[cols].dot(pd.Series(weights[k])) for k, cols in MODELS.items()}
