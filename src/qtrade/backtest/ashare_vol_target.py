"""Phase 7: compare a single historical risk forecast with a fixed reference."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.backtest.ashare_timing import blocks

MODELS = ("ols", "ridge", "elastic")
SCALE = np.sqrt(252.0)


def forecasts(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    if train.empty or test.empty or train.exit.max() >= test.signal.min():
        raise ValueError("Overlapping development and evaluation")
    for frame in (train, test):
        if (
            not frame.signal.is_monotonic_increasing
            or not frame.signal.is_unique
            or not (np.isfinite(frame.volatility) & (frame.volatility >= 0)).all()
        ):
            raise ValueError("Invalid historical risk signals")
    out = test[["signal", "entry", "exit", "cohort", "scheduled"]].copy()
    out["forecast"] = test.volatility * SCALE
    out["reference"] = float(train.volatility.median() * SCALE)
    out["cap"] = 0.12 / np.maximum(out.forecast, 0.15)
    out["cap"] = out.cap.clip(upper=0.8)
    return out


def open_paths(
    bars: np.ndarray, cash: np.ndarray, mult: np.ndarray, gross: np.ndarray
) -> np.ndarray:
    """Evaluate t+1 to t+21. An entry on an ex-date does not earn the payment."""
    n = len(gross)
    if bars.shape[:2] != (n, 21) or cash.shape != (n, 21) or mult.shape != (n, 21):
        raise ValueError("Incomplete forward path")
    ok = np.isfinite(gross)
    if not n or ok.mean() < 0.98:
        raise ValueError("Insufficient label coverage")
    prices = bars[ok, :, 0].copy()
    status = bars[ok, :, 7]
    halted = (status == 0) & (~np.isfinite(prices) | (prices <= 0))
    prices[halted] = bars[ok, :, 4][halted]
    if (
        not np.isin(status, [0, 1]).all()
        or not np.isfinite(prices).all()
        or (prices <= 0).any()
        or (mult[ok, 1:] < 1).any()
        or (cash[ok, 1:] < 0).any()
    ):
        raise ValueError("Unknown forward price or distribution")
    qty = np.column_stack((np.ones(ok.sum()), mult[ok, 1:].cumprod(axis=1)))
    paid = np.column_stack((np.zeros(ok.sum()), (qty[:, :-1] * cash[ok, 1:]).cumsum(axis=1)))
    values = (prices * qty + paid) / prices[:, 0, None]
    if not np.allclose(values[:, -1] - 1, gross[ok], rtol=0, atol=1e-11):
        raise ValueError("Terminal value differs from archived label")
    out = np.full((n, 21), np.nan)
    out[ok] = values
    return out


def realized(paths: np.ndarray, minimum: int) -> tuple[float, int]:
    valid = np.isfinite(paths).all(axis=1)
    if valid.sum() < minimum:
        raise ValueError("Insufficient basket coverage")
    nav = paths[valid].mean(axis=0)
    return float(np.std(np.diff(nav) / nav[:-1], ddof=1) * SCALE), int(valid.sum())


def rank_corr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Paired row-wise Spearman correlations, including ties in resampled blocks."""
    a, b = (pd.DataFrame(np.atleast_2d(v)).rank(axis=1).to_numpy() for v in (x, y))
    if a.shape != b.shape or not np.isfinite(a + b).all():
        raise ValueError("Incomplete correlation sample")
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    return np.divide((a * b).sum(axis=1), den, out=np.full(len(a), np.nan), where=den > 0)


def summarize(frame: pd.DataFrame) -> dict:
    return dict(
        n=len(frame),
        rho=float(rank_corr(frame.forecast, frame.actual)[0]),
        mae=float((frame.forecast - frame.actual).abs().mean()),
        reference_mae=float((frame.reference - frame.actual).abs().mean()),
        forecast_mean=float(frame.forecast.mean()),
        actual_mean=float(frame.actual.mean()),
    )


def evaluate(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    year = frame.signal.str[:4].to_numpy()
    years = ["2024", "2025", "2026"]
    if (
        not frame.signal.is_monotonic_increasing
        or not frame.signal.is_unique
        or not np.array_equal(year, np.repeat(years, [44, 44, 32]))
    ):
        raise ValueError("Changed evaluation calendar")
    rows = {"all": summarize(frame)}
    for y in years:
        rows[y] = summarize(frame[year == y])
    trade = frame[frame.scheduled]
    for key, sub in [("scheduled", trade)] + [
        (f"grid{k}", frame[frame.cohort == k]) for k in range(4)
    ]:
        if len(sub) != 30 or (sub.entry.to_numpy()[1:] < sub.exit.to_numpy()[:-1]).any():
            raise ValueError("Invalid nonoverlapping checks")
        rows[key] = summarize(sub)
    baskets = {m: float(rank_corr(trade.forecast, trade[m])[0]) for m in MODELS}
    ci = {}
    for length in (4, 8):
        idx = blocks(year, length)
        sample = rank_corr(frame.forecast.to_numpy()[idx], frame.actual.to_numpy()[idx])
        if not np.isfinite(sample).all():
            raise ValueError("Constant bootstrap sample")
        ci[str(length)] = np.quantile(sample, [0.025, 0.975]).tolist()
    pooled = rows["all"]
    checks = dict(
        rho=pooled["rho"] >= 0.20,
        lower=ci["4"][0] > 0,
        years=sum(rows[y]["rho"] > 0 for y in years) >= 2,
        scheduled=rows["scheduled"]["rho"] > 0,
        mae=pooled["mae"] < pooled["reference_mae"],
        baskets=sum(v > 0 for v in baskets.values()) >= 2,
    )
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("period"), dict(
        passed=all(checks.values()), checks=checks, intervals=ci, models=baskets
    )
