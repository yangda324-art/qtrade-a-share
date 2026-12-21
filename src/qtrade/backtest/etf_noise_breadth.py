"""Training-only, paired tests of abnormal versus ordinary advance breadth."""

from __future__ import annotations

import numpy as np

from qtrade.backtest.etf_momentum_stats import _interval, blocks

LOOKBACK = 14
INITIAL = 40


def breadth(morning: np.ndarray, groups: list[str] | None = None) -> np.ndarray:
    """Return columns [positive share, above-normal share] after the warmup."""
    if (
        morning.ndim != 2
        or len(morning) <= LOOKBACK
        or not morning.shape[1]
        or not np.isfinite(morning).all()
        or (groups is not None and len(groups) != morning.shape[1])
    ):
        raise ValueError("Expected a complete morning panel and aligned classes")
    windows = np.lib.stride_tricks.sliding_window_view(abs(morning[:-1]), LOOKBACK, axis=0)
    today = morning[LOOKBACK:]
    votes = np.stack((today > 0, today > windows.mean(axis=-1)), axis=2)
    if groups is None:
        return votes.mean(axis=1)
    labels = np.asarray(groups)
    return np.mean([votes[:, labels == g].mean(axis=1) for g in sorted(set(groups))], axis=0)


def forecast(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Expanding least squares; x includes the intercept."""
    predictions = []
    for i in range(INITIAL, len(y)):
        beta, _, rank, _ = np.linalg.lstsq(x[:i], y[:i], rcond=None)
        if rank < x.shape[1]:
            raise ValueError("Rank deficient training design")
        predictions.append(x[i] @ beta)
    return np.asarray(predictions)


def _score(pred: np.ndarray, y: np.ndarray) -> dict:
    hit = np.sign(pred) == np.sign(y)
    bull = pred > 0
    return {
        "rmse_bp": float(np.sqrt(np.mean((pred - y) ** 2))),
        "hit": float(hit[y != 0].mean()),
        "ba": float((hit[y > 0].mean() + hit[y < 0].mean()) / 2),
        "bull_days": int(bull.sum()),
        "bull_bp": float(y[bull].mean()) if bull.any() else None,
    }


def _gain(loss: np.ndarray, reference: np.ndarray, draws: np.ndarray) -> dict:
    if not reference.sum():
        raise ValueError("Perfect reference has no relative gain")
    with np.errstate(divide="ignore", invalid="ignore"):
        samples = 1 - loss[draws].sum(axis=1) / reference[draws].sum(axis=1)
    return _interval(1 - loss.sum() / reference.sum(), samples)


def evaluate(morning: np.ndarray, afternoon: np.ndarray, groups: list[str]) -> dict:
    if (
        morning.shape != afternoon.shape
        or not np.isfinite(afternoon).all()
        or len(morning) <= LOOKBACK + INITIAL
    ):
        raise ValueError("Invalid paired panels")
    x = morning[LOOKBACK:].mean(axis=1)
    y = afternoon[LOOKBACK:].mean(axis=1)
    actual = y[INITIAL:]
    if not (actual > 0).any() or not (actual < 0).any():
        raise ValueError("Need both target directions")
    base = np.column_stack((np.ones(len(x)), x))
    predictions = {"mean": forecast(base[:, :1], y), "momentum": forecast(base, y)}
    correlations = {}
    for prefix, labels in (("", None), ("class_", groups)):
        shares = breadth(morning, labels)
        for k, name in enumerate(("ordinary", "abnormal")):
            predictions[prefix + name] = forecast(np.column_stack((base, shares[:, k])), y)
            correlations[prefix + name] = float(np.corrcoef(x[INITIAL:], shares[INITIAL:, k])[0, 1])

    draws = blocks(len(actual))
    losses = {k: (p - actual) ** 2 for k, p in predictions.items()}
    scores = {name: _score(p, actual) for name, p in predictions.items()}
    gains = {
        name: _gain(losses["abnormal"], losses[name], draws)
        for name in ("mean", "momentum", "ordinary")
    }
    gains["class_ordinary"] = _gain(losses["class_abnormal"], losses["class_ordinary"], draws)
    candidate = scores["abnormal"]
    interval = gains["ordinary"]["ci95"]
    checks = {
        "paired_gain": interval is not None and interval[0] > 0,
        "beats_baselines": all(gains[k]["value"] > 0 for k in ("mean", "momentum")),
        "direction": candidate["ba"] > 0.5,
        "gross_hurdle": candidate["bull_days"] >= 10 and candidate["bull_bp"] > 5,
        "class_gain": gains["class_ordinary"]["value"] > 0,
    }
    return {
        "scores": scores,
        "gain_over": gains,
        "morning_correlation": correlations,
        "days": len(actual),
        "up_days": int((actual > 0).sum()),
        "down_days": int((actual < 0).sum()),
        "checks": checks,
        "passed": all(checks.values()),
    }
