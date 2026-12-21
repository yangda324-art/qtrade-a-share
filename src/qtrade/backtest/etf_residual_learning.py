"""Training-period-only evaluation of half-hour residual interactions."""

from __future__ import annotations

import numpy as np

from qtrade.backtest.etf_clock import SLOTS, _rank
from qtrade.backtest.etf_clock_interaction import INITIAL
from qtrade.backtest.etf_momentum_stats import blocks, daily_mean
from qtrade.backtest.etf_opening_edge import _ratios, _summary
from qtrade.backtest.etf_residual import project
from qtrade.strategies.etf_intraday_momentum import LOOKBACK
from qtrade.strategies.etf_residual import SIGNALS
from qtrade.strategies.etf_residual_learning import MAIN, forecast


def dataset(moves: np.ndarray, volumes: np.ndarray, realized: np.ndarray) -> dict:
    """Build a date x clock x ETF panel. Only Y points past the signal bar."""
    if (
        moves.ndim != 3
        or moves.shape[1] != SLOTS
        or moves.shape != volumes.shape
        or moves.shape != realized.shape
        or not np.isfinite(volumes).all()
        or not np.isfinite(realized).all()
        or (volumes <= 0).any()
        or (realized < 0).any()
    ):
        raise ValueError("Invalid half-hour data")
    p = project(moves)
    history = np.lib.stride_tricks.sliding_window_view(volumes[:-1], LOOKBACK, axis=0)
    median = np.median(history[:, SIGNALS, :], axis=-1)
    volume = volumes[LOOKBACK:, SIGNALS, :]
    rv = realized[LOOKBACK:, SIGNALS, :]
    residual = p.raw - p.mean - p.common
    dispersion = p.raw.std(axis=2, keepdims=True)
    return {
        "raw_bp": p.raw,
        "mean_bp": p.mean,
        "sigma_bp": p.scale,
        "common_bp": p.common,
        "residual_bp": residual,
        "volume": volume,
        "prior_median": median,
        "realized_bp": rv,
        "S": -residual / p.scale,
        "A": np.log(volume / median),
        "V": np.log1p(rv),
        "G": p.common / p.scale,
        "D": np.broadcast_to(dispersion, p.raw.shape),
        "Y": p.target,
    }


def walk_forward(data: dict, dates: tuple[str, ...]) -> tuple[dict, list]:
    y = data["Y"]
    if (
        y.ndim != 3
        or y.shape[:2] != (len(dates), len(SIGNALS))
        or len(dates) <= INITIAL
        or tuple(sorted(set(dates))) != dates
        or not np.isfinite(y).all()
        or any(data[k].shape != y.shape for k in MAIN)
    ):
        raise ValueError("Invalid date or ETF alignment")
    x = np.stack([data[k] for k in MAIN], axis=-1)
    predictions, fits = {}, []
    for i in range(INITIAL, len(dates)):
        outputs, trace = forecast(
            x[:i].reshape(-1, len(MAIN)), y[:i].ravel(), x[i].reshape(-1, len(MAIN))
        )
        for name, values in outputs.items():
            predictions.setdefault(name, []).append(values.reshape(y.shape[1:]))
        fits.append({"day": dates[i], "trained_through": dates[i - 1], **trace})
    return {k: np.stack(v) for k, v in predictions.items()}, fits


def ranking(score: np.ndarray, y: np.ndarray) -> tuple[dict, np.ndarray | None]:
    """Keep all observations. Do not turn a tied forecast into an arbitrary ranking."""
    if score.shape != y.shape or y.ndim != 3 or y.shape[-1] % 5:
        raise ValueError("Expected equally sized quintiles")
    width = y.shape[-1] // 5
    low, high = _rank(score, "min") - 1, _rank(score, "max")
    groups = []
    for left in range(0, y.shape[-1], width):
        overlap = np.maximum(0, np.minimum(high, left + width) - np.maximum(low, left))
        groups.append((y * overlap / (high - low)).sum(axis=-1).mean(axis=1) / width)
    a, b = (r - r.mean(axis=-1, keepdims=True) for r in (_rank(score), _rank(y)))
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    invalid = int((den == 0).sum())
    ic = None if invalid else ((a * b).sum(axis=-1) / den).mean(axis=1)
    return {
        "invalid_cross_sections": invalid,
        "ic": daily_mean(ic) if ic is not None else None,
        "quintiles_bp": [float(q.mean()) for q in groups],
        "spread_bp": daily_mean(groups[-1] - groups[0]),
    }, ic


def evaluate(y: np.ndarray, fixed: np.ndarray, predictions: dict, days: tuple[str, ...]) -> dict:
    if (
        not len(days)
        or tuple(sorted(set(days))) != days
        or y.ndim != 3
        or y.shape[:2] != (len(days), len(SIGNALS))
        or any(
            v.shape != y.shape or not np.isfinite(v).all()
            for v in (y, fixed, *predictions.values())
        )
    ):
        raise ValueError("Misaligned forecasts")
    draws = blocks(len(y))
    losses = {k: ((v - y) ** 2).mean(axis=(1, 2)) for k, v in predictions.items()}

    def gain(arm: str, ref: str) -> dict:
        return _summary(1 - _ratios(losses[arm], losses[ref], draws))

    metrics, ic = {}, {}
    metrics["fixed_s"], ic["fixed_s"] = ranking(fixed, y)
    for key, values in predictions.items():
        pos = values > 0
        stats = {
            "mse_bp2": float(losses[key].mean()),
            "r2_vs_mean": gain(key, "mean"),
            "positive_n": int(pos.sum()),
            "positive_up_rate": float((y[pos] > 0).mean()) if pos.any() else None,
            "positive_mean_bp": _summary(
                _ratios((y * pos).sum(axis=(1, 2)), pos.sum(axis=(1, 2)), draws)
            ),
        }
        if key not in ("mean", "zero"):
            ranks, ic[key] = ranking(values, y)
            stats.update(ranks)
        metrics[key] = stats

    arm, ref = "m2_ridge", "m1_ridge"
    primary = gain(arm, ref)
    delta = losses[ref] - losses[arm]
    peak = int(np.argmax(np.abs(delta)))
    rest = np.arange(len(y)) != peak
    den = losses[ref][rest].sum()
    trimmed = float(1 - losses[arm][rest].sum() / den) if den > 0 else None
    checks = {
        "paired_gain": primary["ci95"] is not None and primary["ci95"][0] > 0,
        "without_peak": trimmed is not None and trimmed > 0,
        **{
            f"beats_{k}": bool(losses[arm].mean() < losses[k].mean())
            for k in ("m0_ols", "mean", "zero")
        },
    }
    return {
        "n": y.size,
        "days": len(days),
        "first": days[0],
        "last": days[-1],
        "target_mean_bp": float(y.mean()),
        "metrics": metrics,
        "primary_gain": primary,
        "gain_vs_no_sa": gain(arm, "without_sa_ridge"),
        "sensitivity": {k: gain(f"m2_{k}", f"m1_{k}") for k in ("ols", "lasso")},
        "ic_gain": {
            k: daily_mean(ic[arm] - ic[k]) if ic[arm] is not None and ic[k] is not None else None
            for k in (ref, "fixed_s")
        },
        "better_days": int((delta > 0).sum()),
        "largest_effect": days[peak],
        "gain_excluding_peak": trimmed,
        "checks": checks,
        "candidate": all(checks.values()),
    }
