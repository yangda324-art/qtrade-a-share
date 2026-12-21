"""Clock-adjusted volume as an incremental forecast of 10:30-11:00 risk."""

from __future__ import annotations

from math import log, log1p, sqrt
from statistics import fmean

import numpy as np

from qtrade.backtest.etf_clock import half_hours
from qtrade.backtest.etf_clock_interaction import INITIAL
from qtrade.backtest.etf_momentum_stats import blocks
from qtrade.backtest.etf_opening_edge import _ratios, _summary
from qtrade.data.research_etf_flow import FlowBar
from qtrade.strategies.etf_clock_interaction import observe
from qtrade.strategies.etf_intraday_momentum import LOOKBACK

COLUMNS = ("history", "z1", "z2", "a", "raw", "z3")
DESIGNS = {"base": (0, 1, 2), "adjusted": (0, 1, 2, 3), "raw": (0, 1, 2, 4)}
ARMS = ("history", *DESIGNS)


def realized_bp(bars: tuple[FlowBar, ...]) -> float:
    """Six log returns, starting at the first open, excluding the boundary jump."""
    if len(bars) != 6:
        raise ValueError("Expected six bars")
    prices = [bars[0].open, *(b.close for b in bars)]
    return 10000 * sqrt(
        sum(log(float(q / p)) ** 2 for p, q in zip(prices[:-1], prices[1:], strict=True))
    )


def observations(
    sessions: list[tuple[FlowBar, ...]], days: tuple[str, ...]
) -> list[tuple[float, ...]]:
    if len(days) <= LOOKBACK or tuple(sorted(set(days))) != days:
        raise ValueError("Need ordered sessions and full warmup")
    shares, targets, rows = [], [], []
    for day, bars in zip(days, sessions, strict=True):
        morning = bars[:12]
        features = None
        if len(shares) >= LOOKBACK:
            _, a = observe(morning, shares[-LOOKBACK:])
            v1 = sum(b.volume for b in morning[:6])
            v2 = sum(b.volume for b in morning[6:])
            features = (
                fmean(targets[-LOOKBACK:]),
                log1p(realized_bp(morning[:6])),
                log1p(realized_bp(morning[6:])),
                a,
                log(v2 / v1),
            )
        # The full session is only for the label, audit and tomorrow's history.
        _, volumes = half_hours(bars, day)
        target = log1p(realized_bp(bars[12:18]))
        if features is not None:
            rows.append((*features, target))
        total = sum(volumes)
        shares.append((bars[0].end.date(), volumes[0] / total, volumes[1] / total))
        targets.append(target)
    return rows


def fit(panel: np.ndarray) -> dict:
    """Fit date x ETF x column data with ETF-specific intercepts and shared slopes."""
    if panel.ndim != 3 or panel.shape[-1] != len(COLUMNS) or not np.isfinite(panel).all():
        raise ValueError("Invalid training panel")
    means = panel.mean(axis=0)
    centered = (panel - means).reshape(-1, len(COLUMNS))
    models = {}
    for name, cols in DESIGNS.items():
        beta, _, rank, _ = np.linalg.lstsq(centered[:, cols], centered[:, -1], rcond=None)
        if rank != len(cols):
            raise ValueError("Rank-deficient design")
        models[name] = {
            "slopes": beta.tolist(),
            "intercepts": (means[:, -1] - means[:, cols] @ beta).tolist(),
        }
    return models


def predict(models: dict, x: np.ndarray) -> np.ndarray:
    """Only the five columns known by 10:30, in training ETF order."""
    n = len(models["base"]["intercepts"])
    if x.shape != (n, len(COLUMNS) - 1) or not np.isfinite(x).all():
        raise ValueError("Invalid 10:30 features")
    preds = [x[:, 0]]
    for arm, cols in DESIGNS.items():
        model = models[arm]
        preds.append(np.asarray(model["intercepts"]) + x[:, cols] @ model["slopes"])
    return np.maximum(0, np.column_stack(preds))


def walk_forward(panel: np.ndarray) -> np.ndarray:
    if len(panel) <= INITIAL:
        raise ValueError("Not enough dates after initial fit")
    return np.stack([predict(fit(panel[:i]), panel[i, :, :-1]) for i in range(INITIAL, len(panel))])


def scores(y: np.ndarray, preds: np.ndarray, days: tuple[str, ...], *, stage: str) -> dict:
    if (
        stage not in ("train", "validation", "review")
        or y.ndim != 2
        or preds.shape != (*y.shape, len(ARMS))
        or len(y) != len(days)
        or len(days) < 2
        or tuple(sorted(set(days))) != days
        or not np.isfinite(preds).all()
        or not np.isfinite(y).all()
        or (y < 0).any()
        or (preds < 0).any()
    ):
        raise ValueError("Invalid volatility evaluation panel")
    observed = np.expm1(y)
    losses, metrics = {}, {}
    for i, arm in enumerate(ARMS):
        forecast = preds[:, :, i]
        loss = (forecast - y) ** 2
        losses[arm] = loss
        diff = np.expm1(forecast) - observed
        metrics[arm] = {
            "mse_log": float(loss.mean()),
            "mae_bp": float(np.abs(diff).mean()),
            "rmse_bp": float(np.sqrt((diff**2).mean())),
        }
    draws = blocks(len(days))
    candidate = losses["adjusted"]

    def gain(reference: str) -> dict:
        return _summary(1 - _ratios(candidate.mean(axis=1), losses[reference].mean(axis=1), draws))

    primary, history, raw = gain("base"), gain("history"), gain("raw")
    delta = losses["base"] - candidate
    peak = int(np.abs(delta.mean(axis=1)).argmax())
    keep = np.arange(len(days)) != peak
    denom = losses["base"][keep].sum()
    criterion = (
        primary["value"]
        if stage == "validation"
        else (primary["ci95"][0] if primary["ci95"] is not None else None)
    )
    return {
        "passed": bool(
            criterion is not None
            and criterion > 0
            and history["value"] is not None
            and history["value"] > 0
        ),
        "start": days[0],
        "end": days[-1],
        "days": len(days),
        "n": y.size,
        "mean_realized_bp": float(observed.mean()),
        "zeros": int((y == 0).sum()),
        "metrics": metrics,
        "gain": primary,
        "vs_history": history,
        "vs_raw": raw,
        "better_days": int((delta.mean(axis=1) > 0).sum()),
        "better_etfs": int((delta.mean(axis=0) > 0).sum()),
        "peak_date": days[peak],
        "gain_excluding_peak": float(1 - candidate[keep].sum() / denom) if denom > 0 else None,
    }
