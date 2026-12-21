"""Paired, date-blocked inference for a balanced historical ETF panel."""

from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 20261217
REPEATS = 2000
BLOCK = 5
MODELS = {
    "base": ("m",),
    "extended": ("m", "v", "h", "mv", "mh"),
    "split": ("overnight", "opening"),
}


def blocks(days: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, days, (REPEATS, (days + BLOCK - 1) // BLOCK))
    return ((starts[:, :, None] + np.arange(BLOCK)) % days).reshape(REPEATS, -1)[:, :days]


def _interval(point: float, samples: np.ndarray) -> dict:
    valid = samples[np.isfinite(samples)]
    return {
        "value": float(point) if np.isfinite(point) else None,
        "ci95": np.quantile(valid, [0.025, 0.975]).tolist()
        if len(valid) >= 0.95 * REPEATS
        else None,
        "draws": len(valid),
    }


def daily_mean(values: np.ndarray) -> dict:
    return _interval(values.mean(), values[blocks(len(values))].mean(axis=1))


def _fit(features: dict, y: np.ndarray, symbols: list[str]) -> dict:
    # Demean within ETF, then restore each training intercept for prediction.
    means = y.mean(axis=0)
    result = {"means": dict(zip(symbols, means.tolist(), strict=True))}
    for name, columns in MODELS.items():
        x = np.stack([features[key] for key in columns], axis=-1)
        centered = x - x.mean(axis=0)
        beta, _, rank, _ = np.linalg.lstsq(
            centered.reshape(-1, len(columns)), (y - means).ravel(), rcond=None
        )
        if rank != len(columns):
            raise ValueError(f"Rank deficient design: {name}")
        intercepts = means - x.mean(axis=0) @ beta
        result[name] = {
            "slopes": dict(zip(columns, beta.tolist(), strict=True)),
            "intercepts": dict(zip(symbols, intercepts.tolist(), strict=True)),
        }
    return result


def _slope(m: np.ndarray, y: np.ndarray, draws: np.ndarray) -> dict:
    # Center within ETF anew in each resample. Sufficient statistics avoid
    # materializing thousands of panels with repeated dates.
    def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (a * b).sum(axis=1)[draws].sum(axis=1) - ((weights @ a) * (weights @ b)).sum(
            axis=1
        ) / len(y)

    weights = np.array([np.bincount(row, minlength=len(y)) for row in draws], dtype=float)
    centered = m - m.mean(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return _interval((centered * y).sum() / (centered**2).sum(), cross(m, y) / cross(m, m))


def _contrast(y: np.ndarray, a: np.ndarray, b: np.ndarray, draws: np.ndarray) -> dict:
    def mean(mask: np.ndarray) -> np.ndarray:
        count = mask.sum(axis=1)
        return (y * mask).sum(axis=1)[draws].sum(axis=1) / count[draws].sum(axis=1)

    with np.errstate(invalid="ignore", divide="ignore"):
        diff = y[a].mean() - y[b].mean() if a.any() and b.any() else np.nan
        return _interval(diff, mean(a) - mean(b))


def study(
    rows: list[dict], symbols: list[str], days: tuple[str, ...], training: dict | None
) -> dict:
    frame = pd.DataFrame(rows).set_index(["day", "symbol"])
    grid = pd.MultiIndex.from_product([days, symbols], names=["day", "symbol"])
    frame = frame.reindex(grid)
    if len(rows) != len(grid) or frame.isna().any().any():
        raise ValueError("Incomplete panel")

    def matrix(key: str) -> np.ndarray:
        return frame[key].to_numpy(dtype=float).reshape(len(days), len(symbols))

    m, y = matrix("momentum_bp"), matrix("tail_bp")
    v, h = matrix("high_volume"), matrix("high_volatility")
    x = {
        "m": m,
        "v": v,
        "h": h,
        "mv": m * v,
        "mh": m * h,
        "overnight": matrix("overnight_bp"),
        "opening": matrix("opening_bp"),
    }
    fitted = _fit(x, y, symbols)
    frozen = fitted if training is None else training
    draws = blocks(len(days))
    errors = {"mean": ((y - [frozen["means"][s] for s in symbols]) ** 2).sum(axis=1)}
    for key in MODELS:
        model = frozen[key]
        forecast = sum(x[k] * w for k, w in model["slopes"].items())
        forecast += np.asarray([model["intercepts"][s] for s in symbols])
        errors[key] = ((y - forecast) ** 2).sum(axis=1)

    def skill(key: str, reference: str) -> dict:
        a, b = errors[key], errors[reference]
        with np.errstate(divide="ignore", invalid="ignore"):
            return _interval(1 - a.sum() / b.sum(), 1 - a[draws].sum(axis=1) / b[draws].sum(axis=1))

    both = (v * h) > 0
    masks = {
        "positive": m > 0,
        "negative": m < 0,
        "flat": m == 0,
        "up_neither": (m > 0) & (v + h == 0),
        "up_volume_only": (m > 0) & (v > h),
        "up_volatility_only": (m > 0) & (h > v),
        "up_joint": (m > 0) & both,
    }
    groups = {
        k: {"n": int(mask.sum()), "mean_bp": float(y[mask].mean()) if mask.any() else None}
        for k, mask in masks.items()
    }
    ranks = pd.DataFrame(m).rank().corrwith(pd.DataFrame(y).rank())
    by_symbol = {}
    for j, s in enumerate(symbols):
        a = m[:, j] - m[:, j].mean()
        by_symbol[s] = {
            "slope": float(a @ y[:, j] / (a @ a)) if a @ a else None,
            "spearman": float(ranks[j]) if np.isfinite(ranks[j]) else None,
        }
    segment = {
        "observations": len(rows),
        "start": days[0],
        "end": days[-1],
        "sessions": len(days),
        "slope": _slope(m, y, draws),
        "mean_spearman": float(ranks.mean()) if ranks.notna().any() else None,
        "by_symbol": by_symbol,
        "descriptive_slopes": {name: fitted[name]["slopes"] for name in MODELS},
        "fit_scope": "in_sample" if training is None else "frozen_training",
        "r2": {name: skill(name, "mean") for name in MODELS},
        "relative_gain": skill("extended", "base"),
        "groups": groups,
        "up_minus_down_bp": _contrast(y, m > 0, m < 0, draws),
        "joint_minus_other_up_bp": _contrast(y, (m > 0) & both, (m > 0) & ~both, draws),
    }
    if training is None:
        segment["training"] = fitted
    universe = frame.loc[days[0]].reindex(symbols)
    subsets = {
        group: np.flatnonzero(universe["group"] == group).tolist()
        for group in universe["group"].unique()
    }
    subsets["without_innovative_drugs"] = [
        i for i, name in enumerate(universe["name"]) if "创新药" not in name
    ]
    segment["diagnostics"] = {
        group: {"count": len(idx), "slope": _slope(m[:, idx], y[:, idx], draws)}
        for group, idx in subsets.items()
        if idx
    }
    return segment
