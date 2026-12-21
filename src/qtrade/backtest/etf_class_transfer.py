"""Out-of-time comparison of the original ETF scores, without model selection."""

from __future__ import annotations

import numpy as np

from qtrade.backtest.etf_class_neutral import CLASSES
from qtrade.strategies.etf_peer_momentum import PEERS
from qtrade.strategies.etf_residual_learning import MAIN, RIDGE, TERMS, design

ARMS = {"m1_ridge": len(MAIN), "m2_ridge": len(TERMS)}


def fit(x: np.ndarray, y: np.ndarray) -> dict:
    """Same standardized design and penalty as training. Coefficients in bp."""
    train, _ = design(x, x[:1])
    if y.shape != (len(x),) or not np.isfinite(y).all() or y.std() <= 1e-12:
        raise ValueError("Invalid training targets")
    model = {"rows": len(x), "mean_bp": float(y.mean()), "slopes": {}}
    for key, n in ARMS.items():
        z = train[:, :n]
        # Scaling y cancels when converting Ridge predictions back to bp.
        penalty = len(y) * RIDGE * np.eye(n)
        beta = np.linalg.solve(z.T @ z + penalty, z.T @ (y - y.mean()))
        model["slopes"][key] = beta.tolist()
    return model


def predict(train: np.ndarray, model: dict, current: np.ndarray) -> dict[str, np.ndarray]:
    """No validation labels; both scalers in design() use the fixed training X."""
    if len(train) != model["rows"] or current.ndim not in (3, 4) or current.shape[-1] != len(MAIN):
        raise ValueError("Forecast shape mismatch")
    _, z = design(train, current.reshape(-1, len(MAIN)))
    result = {"fixed_s": current[..., MAIN.index("S")]}
    for key, n in ARMS.items():
        pred = model["mean_bp"] + z[:, :n] @ model["slopes"][key]
        result[key] = pred.reshape(current.shape[:-1])
    return result


def decision(study: dict, stage: str, round_trip_bp: float) -> dict:
    """Separate the S ranking gate, its relative advantage and economic headroom."""
    if (
        stage not in ("validation", "review")
        or not np.isfinite(round_trip_bp)
        or round_trip_bp <= 0
    ):
        raise ValueError("Invalid decision protocol")
    results = study["results"]
    strict = stage == "review"

    def positive(stat: dict, floor: float = 0.0, lower: bool = False) -> bool:
        value = stat["value"]
        if lower:
            value = stat["ci95"][0] if stat["ci95"] is not None else None
        return value is not None and bool(value > floor)

    def gates(model: str) -> dict:
        checks = {}
        for key in (*CLASSES, *PEERS):
            c = study["coverage"][key]
            checks[f"coverage_{key}"] = c["total"] > 0 and c["valid"] >= 0.9 * c["total"]
        for key in (*PEERS, "neutral", "equal_theme"):
            checks[f"ic_{key}"] = positive(
                results[key][model]["ic"], lower=strict and key not in PEERS
            )
        return checks

    s, m1 = gates("fixed_s"), gates("m1_ridge")
    themes = results["equal_theme"]
    diff = themes["m1_minus_s_ic"]
    advantage = diff["value"] is not None and diff["value"] < 0
    if strict:
        advantage = advantage and diff["ci95"] is not None and diff["ci95"][1] < 0
    price = themes["fixed_s"]
    room = {
        "top_above_cost": positive(price["top_bp"], round_trip_bp),
        "top_above_mean": positive(price["excess_bp"]),
        "top_above_bottom": positive(price["spread_bp"]),
    }
    return {
        "s_checks": s,
        "m1_checks": m1,
        "s_rank": all(s.values()),
        "m1_rank": all(m1.values()),
        "s_beats_m1": advantage,
        "price_checks": room,
        "cost_room": all(room.values()),
    }
