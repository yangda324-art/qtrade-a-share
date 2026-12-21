"""Offline same-clock screen. Arrays run by trading day, half hour, then ETF."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.backtest.etf_momentum_stats import daily_mean
from qtrade.data.research_etf_flow import FlowBar
from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI
from qtrade.strategies.etf_intraday_momentum import LOOKBACK, change_bp

SLOTS = 8
TAIL = 7


def half_hours(bars: tuple[FlowBar, ...], day: str) -> tuple[list[float], list[int]]:
    if tuple(b.end.time() for b in bars) != BAR_ENDS or any(
        b.end.tzinfo != SHANGHAI or b.end.date().isoformat() != day or b.volume <= 0 for b in bars
    ):
        raise ValueError("Expected one complete, active Shanghai trading day")
    moves, volumes = [], []
    for i in range(0, len(bars), 6):
        moves.append(change_bp(bars[i].open, bars[i + 5].close))
        volumes.append(sum(b.volume for b in bars[i : i + 6]))
    return moves, volumes


def _rank(values: np.ndarray, method: str = "average") -> np.ndarray:
    frame = pd.DataFrame(values.reshape(-1, values.shape[-1]))
    return frame.rank(axis=1, method=method).to_numpy().reshape(values.shape)


def _tail(values: np.ndarray) -> np.ndarray:
    """Lowest seven, sharing the remaining places evenly across cutoff ties."""
    low = _rank(values, "min")
    count = _rank(values, "max") - low + 1
    return np.clip((TAIL + 1 - low) / count, 0, 1) / TAIL


def correlations(moves: np.ndarray) -> np.ndarray:
    """Each day's 8x8 matrix uses only yesterday on its predictor axis."""
    centered = _rank(moves) - (moves.shape[-1] + 1) / 2
    norm = np.linalg.norm(centered, axis=-1, keepdims=True)
    if (norm == 0).any():
        raise ValueError("Constant cross-section has no rank correlation")
    z = centered / norm
    return z[LOOKBACK - 1 : -1] @ z[LOOKBACK:].swapaxes(1, 2)


def _paired(matrix: np.ndarray) -> dict[str, np.ndarray]:
    same = matrix.diagonal(axis1=1, axis2=2).mean(axis=1)
    other = matrix[:, ~np.eye(SLOTS, dtype=bool)].mean(axis=1)
    return {"same": same, "other": other, "advantage": same - other}


def _stats(series: dict[str, np.ndarray]) -> dict:
    return {key: daily_mean(values) for key, values in series.items()}


def profile_errors(volumes: np.ndarray, groups: list[str]) -> dict[str, np.ndarray]:
    """Total variation in percentage points. Today's volume is a label only."""
    shares = volumes / volumes.sum(axis=1, keepdims=True)
    history = np.lib.stride_tricks.sliding_window_view(shares[:-1], LOOKBACK, axis=0)
    own = history.mean(axis=-1)
    category = np.empty_like(own)
    for name in sorted(set(groups)):
        mask = np.asarray(groups) == name
        category[:, :, mask] = own[:, :, mask].mean(axis=2, keepdims=True)

    def error(prediction: np.ndarray) -> np.ndarray:
        return 50 * np.abs(shares[LOOKBACK:] - prediction).sum(axis=1)

    return {
        "own": error(own),
        "category": error(category),
        "universe": error(own.mean(axis=2, keepdims=True)),
    }


def study(
    moves: np.ndarray, volumes: np.ndarray, symbols: list[str], groups: list[str], peers: set[str]
) -> tuple[dict, dict[str, np.ndarray]]:
    if (
        moves.ndim != 3
        or moves.shape != volumes.shape
        or moves.shape[1:] != (SLOTS, len(symbols))
        or len(moves) <= LOOKBACK
        or len(symbols) != len(set(symbols))
        or len(groups) != len(symbols)
        or len(symbols) < 2 * TAIL
        or not np.isfinite(moves).all()
        or not np.isfinite(volumes).all()
        or (volumes <= 0).any()
    ):
        raise ValueError("Invalid half-hour panel")
    matrix = correlations(moves)
    price = _paired(matrix)
    x, y = moves[LOOKBACK - 1 : -1], moves[LOOKBACK:]
    top = (_tail(-x) * y).sum(axis=2).mean(axis=1)
    bottom = (_tail(x) * y).sum(axis=2).mean(axis=1)
    price.update(
        top_bp=top, bottom_bp=bottom, spread_bp=top - bottom, excess_bp=top - y.mean(axis=(1, 2))
    )
    diagnostics = {}
    for name, mask in {
        "equity": np.asarray(groups) == "cross_border_equity",
        "outside_peers": np.array([s not in peers for s in symbols]),
    }.items():
        diagnostics[name] = {
            "size": int(mask.sum()),
            **_stats(_paired(correlations(moves[:, :, mask]))),
        }

    errors = profile_errors(volumes, groups)
    gain = errors["category"] - errors["own"]
    volume = {k: err.mean(axis=1) for k, err in errors.items()}
    volume["gain_pp"] = gain.mean(axis=1)
    by_symbol = dict(zip(symbols, gain.mean(axis=0).tolist(), strict=True))
    improved = sum(v > 0 for v in by_symbol.values())
    p, v = _stats(price), _stats(volume)

    def positive(metric: dict) -> bool:
        return metric["ci95"] is not None and metric["ci95"][0] > 0

    summary = {
        "price": p,
        "ic_matrix": matrix.mean(axis=0).tolist(),
        "diagnostics": diagnostics,
        "volume": v,
        "improved": improved,
        "by_symbol_gain_pp": by_symbol,
        "keep_price": positive(p["same"])
        and positive(p["advantage"])
        and p["spread_bp"]["value"] > 0
        and p["excess_bp"]["value"] > 0,
        "keep_profile": positive(v["gain_pp"]) and improved > len(symbols) / 2,
    }
    return summary, {**price, **volume}
