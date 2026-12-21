"""Paired directional and cross-sectional tests of the ETF residual reversal."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qtrade.backtest.etf_clock import TAIL, _rank, _tail
from qtrade.backtest.etf_momentum_stats import blocks, daily_mean
from qtrade.backtest.etf_opening_edge import _ratios, _summary
from qtrade.strategies.etf_intraday_momentum import LOOKBACK
from qtrade.strategies.etf_residual import HALF_HOURS, SIGNALS, ZERO_BP, fit


@dataclass(frozen=True)
class Panel:
    raw: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    common: np.ndarray
    target: np.ndarray


def project(moves: np.ndarray) -> Panel:
    """Only history enters the fit. Each signal uses its own completed time slice."""
    if (
        moves.ndim != 3
        or moves.shape[1] != HALF_HOURS
        or len(moves) <= LOOKBACK
        or not np.isfinite(moves).all()
    ):
        raise ValueError("Incomplete half-hour panel")
    raw = moves[LOOKBACK:, SIGNALS, :]
    mu = np.empty((len(raw), 1, moves.shape[2]))
    scale = np.empty_like(mu)
    common = np.empty_like(raw)
    for t, current in enumerate(raw):
        model = fit(moves[t : t + LOOKBACK])
        mu[t], scale[t], common[t] = model.mean, model.scale, model.common(current)
    return Panel(raw, mu, scale, common, moves[LOOKBACK:, np.array(SIGNALS) + 1, :])


def _accuracy(
    signal: np.ndarray, y: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    # weights[0] is the observed calendar; other rows contain bootstrap day counts.
    by_etf = np.zeros((len(weights), y.shape[-1]))
    for side in (1, -1):
        mask = np.sign(y) == side
        hits = (signal == side) + 0.5 * (signal == 0)
        den = weights @ mask.sum(axis=1)
        num = weights @ (hits * mask).sum(axis=1)
        by_etf += 0.5 * np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
    if not np.isfinite(by_etf[0]).all():
        raise ValueError("At least one ETF lacks up or down targets")
    return by_etf.mean(axis=1), by_etf[0]


def _ranking(score: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    a, b = _rank(score), _rank(y)
    a = a - a.mean(axis=-1, keepdims=True)
    b = b - b.mean(axis=-1, keepdims=True)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    if (den == 0).any():
        raise ValueError("Constant cross-section")
    top = (_tail(-score) * y).sum(axis=-1)
    bottom = (_tail(score) * y).sum(axis=-1)
    return {
        "ic": ((a * b).sum(axis=-1) / den).mean(axis=1),
        "top_bp": top.mean(axis=1),
        "bottom_bp": bottom.mean(axis=1),
        "spread_bp": (top - bottom).mean(axis=1),
    }


def evaluate(panel: Panel, stage: str) -> dict:
    y = panel.target
    if (
        stage not in ("train", "validation", "review")
        or y.ndim != 3
        or y.shape != panel.raw.shape
        or y.shape != panel.common.shape
        or not len(y)
        or y.shape[1] != len(SIGNALS)
        or y.shape[2] < 2 * TAIL
        or panel.mean.shape != (len(y), 1, y.shape[-1])
        or panel.mean.shape != panel.scale.shape
        or (panel.scale <= 0).any()
        or not all(np.isfinite(a).all() for a in vars(panel).values())
    ):
        raise ValueError("Misaligned residual predictions")

    centered = panel.raw - panel.mean
    residual = centered - panel.common
    denom = (centered**2).sum(axis=(0, 1))
    if (denom == 0).any():
        raise ValueError("Degenerate decomposition")
    explained = 1 - (residual**2).sum(axis=(0, 1)) / denom
    draws = blocks(len(y))
    weights = np.zeros((len(draws) + 1, len(y)))
    weights[0] = 1
    np.add.at(weights, (np.arange(1, len(weights))[:, None], draws), 1)
    metrics, ba, individual, ranks = {}, {}, {}, {}
    for key, value in (("raw", panel.raw), ("centered", centered), ("residual", residual)):
        score = np.where(abs(value) <= ZERO_BP, 0, -value)
        sign = np.sign(score)
        ba[key], individual[key] = _accuracy(sign, y, weights)
        ranks[key] = _ranking(score / panel.scale, y)

        def conditional(mask: np.ndarray) -> np.ndarray:
            return _ratios((mask * y).sum(axis=(1, 2)), mask.sum(axis=(1, 2)), draws)

        up, down = conditional(sign > 0), conditional(sign < 0)
        metrics[key] = {
            "ba": _summary(ba[key]),
            "ba_by_etf": individual[key].tolist(),
            "calls_up_flat_down": [int((sign == s).sum()) for s in (1, 0, -1)],
            "up_bp": _summary(up),
            "down_bp": _summary(down),
            "gap_bp": _summary(up - down),
            **{k: daily_mean(v) for k, v in ranks[key].items()},
        }
    differences = {}
    for key in ("raw", "centered"):
        differences[key] = {
            "ba": _summary(ba["residual"] - ba[key]),
            "better_funds": int((individual["residual"] > individual[key]).sum()),
            "ic": daily_mean(ranks["residual"]["ic"] - ranks[key]["ic"]),
        }

    def above(stat: dict, floor: float = 0, strict: bool = False) -> bool:
        value = stat["value"]
        return (
            value is not None
            and value > floor
            and (not strict or (stat["ci95"] is not None and stat["ci95"][0] > floor))
        )

    model = metrics["residual"]
    strict = stage != "validation"
    gates = {
        "direction": above(model["ba"], 0.5, strict),
        "vs_raw": above(differences["raw"]["ba"], strict=strict),
        "vs_centered": above(differences["centered"]["ba"]),
        "positive": above(model["up_bp"]),
        "spread": above(model["gap_bp"]),
    }
    return {
        "n": y.size,
        "flat_targets": int((y == 0).sum()),
        "explained_by_etf": explained.tolist(),
        "median_explained": float(np.median(explained)),
        "metrics": metrics,
        "differences": differences,
        "gates": gates,
        "passed": all(gates.values()),
    }
