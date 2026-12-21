"""Frozen no-volume risk forecasts; H and B are on the log1p(bp) scale."""

from __future__ import annotations

import numpy as np

from qtrade.backtest.etf_momentum_stats import blocks
from qtrade.backtest.etf_opening_edge import _ratios, _summary


def forecast(base: dict, features: np.ndarray) -> np.ndarray:
    """Only H, morning z1 and z2; ETF order must match the serialized intercepts."""
    intercepts, slopes = np.asarray(base["intercepts"]), np.asarray(base["slopes"])
    if (
        features.ndim != 3
        or features.shape[1:] != (len(intercepts), 3)
        or slopes.shape != (3,)
        or not np.isfinite(features).all()
        or (features < 0).any()
    ):
        raise ValueError("Expected ordered H, z1 and z2 for each ETF")
    result = intercepts + features @ slopes
    if not np.isfinite(result).all():
        raise ValueError("Invalid frozen coefficients")
    return np.maximum(0, result)


def fraction(history: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Scale down only when predicted risk exceeds the usual risk for that ETF."""
    if (
        history.shape != predicted.shape
        or not np.isfinite(history).all()
        or not np.isfinite(predicted).all()
        or (history < 0).any()
        or (predicted < 0).any()
    ):
        raise ValueError("Invalid log volatility pair")
    return np.exp(np.minimum(0, history - predicted))


def score(y: np.ndarray, h: np.ndarray, b: np.ndarray, days: tuple[str, ...], stage: str) -> dict:
    if (
        stage not in ("validation", "review")
        or tuple(sorted(set(days))) != days
        or len(days) < 2
        or y.ndim != 2
        or len(y) != len(days)
        or y.shape != h.shape
        or h.shape != b.shape
        or any(not np.isfinite(a).all() or (a < 0).any() for a in (y, h, b))
    ):
        raise ValueError("Bad time window or unpaired risk series")
    errors = {}
    for name, prediction in (("history", h), ("base", b)):
        diff = np.expm1(prediction) - np.expm1(y)
        errors[name] = {
            "mse_log": float(((prediction - y) ** 2).mean()),
            "mae_bp": float(np.abs(diff).mean()),
            "rmse_bp": float(np.sqrt((diff**2).mean())),
        }
    baseline, model = (h - y) ** 2, (b - y) ** 2
    gains = _summary(1 - _ratios(model.mean(axis=1), baseline.mean(axis=1), blocks(len(days))))
    diff = baseline - model
    peak = int(np.argmax(np.abs(diff.mean(axis=1))))
    keep = np.arange(len(days)) != peak
    denom = baseline[keep].sum()
    value = (
        gains["value"]
        if stage == "validation"
        else (gains["ci95"][0] if gains["ci95"] is not None else None)
    )
    return {
        "start": days[0],
        "end": days[-1],
        "days": len(days),
        "n": y.size,
        "errors": errors,
        "gain": gains,
        "better_days": int((diff.mean(axis=1) > 0).sum()),
        "better_etfs": int((diff.mean(axis=0) > 0).sum()),
        "largest_effect_day": days[peak],
        "gain_excluding_largest": float(1 - model[keep].sum() / denom) if denom > 0 else None,
        "passed": bool(value is not None and value > 0),
    }
