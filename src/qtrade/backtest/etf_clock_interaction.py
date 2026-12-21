"""Paired incremental prediction test for the 10:30 ETF clock interaction."""

from __future__ import annotations

import numpy as np

from qtrade.backtest.etf_momentum_stats import blocks
from qtrade.backtest.etf_opening_edge import _ratios, _summary

INITIAL = 48
MODELS = ("mean", "base", "interaction")


def fit(panel: np.ndarray) -> dict:
    """Input axes: training date, ETF, then (return bp, log volume surprise, target bp)."""
    if panel.ndim != 3 or panel.shape[-1] != 3 or not np.isfinite(panel).all():
        raise ValueError("Incomplete training panel")
    r, a, y = np.moveaxis(panel, -1, 0)
    x = np.stack((r, a, r * a), axis=-1)
    # Remove one intercept per ETF *after* building the raw product.
    xm, ym = x.mean(axis=0), y.mean(axis=0)
    dx, dy = (x - xm).reshape(-1, 3), (y - ym).ravel()
    model = {"mean": ym.tolist()}
    for arm, n in (("base", 2), ("interaction", 3)):
        slopes, _, rank, _ = np.linalg.lstsq(dx[:, :n], dy, rcond=None)
        if rank != n:
            raise ValueError("Rank-deficient training design")
        model[arm] = {
            "intercepts": (ym - xm[:, :n] @ slopes).tolist(),
            "slopes": slopes.tolist(),
        }
    return model


def predict(model: dict, features: np.ndarray) -> np.ndarray:
    """Predict one date, preserving the fitted ETF order. No target input."""
    if features.shape != (len(model["mean"]), 2) or not np.isfinite(features).all():
        raise ValueError("Incomplete prediction features")
    r, a = features.T
    x = np.column_stack((r, a, r * a))
    preds = [np.asarray(model["mean"])]
    for arm in MODELS[1:]:
        slopes = model[arm]["slopes"]
        preds.append(np.asarray(model[arm]["intercepts"]) + x[:, : len(slopes)] @ slopes)
    return np.column_stack(preds)


def walk_forward(panel: np.ndarray) -> np.ndarray:
    if len(panel) <= INITIAL:
        raise ValueError("Need evaluation days after initial training")
    return np.stack([predict(fit(panel[:t]), panel[t, :, :2]) for t in range(INITIAL, len(panel))])


def scores(y: np.ndarray, predictions: np.ndarray, days: tuple[str, ...]) -> dict:
    if (
        y.ndim != 2
        or predictions.shape != (*y.shape, len(MODELS))
        or not len(days)
        or len(days) != len(y)
        or list(days) != sorted(set(days))
        or not np.isfinite(predictions).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Need aligned forecasts and outcomes")
    err = predictions - y[:, :, None]
    loss = (err**2).mean(axis=1)
    mae = np.abs(err).mean(axis=(0, 1))
    draws = blocks(len(days))

    def gain(candidate: int, reference: int) -> dict:
        return _summary(1 - _ratios(loss[:, candidate], loss[:, reference], draws))

    relative = gain(2, 1)
    r2 = gain(2, 0)
    delta = loss[:, 1] - loss[:, 2]
    peak = int(np.argmax(np.abs(delta)))
    others = loss.sum(axis=0) - loss[peak]
    return {
        "start": days[0],
        "end": days[-1],
        "days": len(days),
        "n": y.size,
        "metrics": {
            arm: {"rmse_bp": float(np.sqrt(loss[:, j].mean())), "mae_bp": float(mae[j])}
            for j, arm in enumerate(MODELS)
        },
        "base_r2": gain(1, 0),
        "interaction_r2": r2,
        "gain": relative,
        "better_days": int((delta > 0).sum()),
        "largest_effect_day": days[peak],
        "gain_excluding_largest": float(1 - others[2] / others[1]) if others[1] > 0 else None,
        "passed": bool(
            relative["ci95"] is not None
            and relative["ci95"][0] > 0
            and r2["value"] is not None
            and r2["value"] > 0
        ),
    }
