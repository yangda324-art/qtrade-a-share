"""Forward and mirrored five-minute direction tests for disjoint ETF pairs."""

from __future__ import annotations

import numpy as np

from qtrade.backtest.etf_momentum_stats import blocks
from qtrade.backtest.etf_opening_edge import _ratios, _summary
from qtrade.data.research_etf_flow import FlowBar
from qtrade.strategies.etf_intraday_momentum import change_bp
from qtrade.strategies.etf_lead_lag import SLOTS, source_direction

INITIAL = 48
DIRECTIONS = ("active_to_quiet", "quiet_to_active")
COLUMNS = ("own", "source", "next_bp", "shared_bp", "base", "extended")


def examples(
    sessions: dict[str, tuple[FlowBar, ...]], sources: tuple[str, ...], targets: tuple[str, ...]
) -> list[tuple[int, int, float, float]]:
    if len(sources) != 2 or len(targets) != 2 or len(set(sources + targets)) != 4:
        raise ValueError("Need two disjoint pairs")
    a, b = (sessions[s] for s in sources)
    rows = []
    for i in SLOTS:
        lead = source_direction(a[i], b[i])
        for symbol in targets:
            bar, future = sessions[symbol][i : i + 2]
            if (
                bar.end != a[i].end
                or bar.end != future.start
                or min(bar.volume, future.volume) <= 0
            ):
                raise ValueError("Missing or mismatched target bars")
            own = int(bar.close > bar.open) - int(bar.close < bar.open)
            rows.append(
                (
                    own,
                    lead,
                    change_bp(future.open, future.close),
                    change_bp(bar.close, future.close),
                )
            )
    return rows


def predict(counts: np.ndarray, features: np.ndarray) -> np.ndarray:
    """Compare E[sign] from own direction to E[sign] from own and source directions."""
    if counts.shape != (3, 3, 3) or not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("Invalid historical counts")
    if features.ndim != 2 or features.shape[1] != 2 or not np.isin(features, (-1, 0, 1)).all():
        raise ValueError("Expected two ternary directions")
    x, lead = features.astype(int).T + 1

    def score(cells: np.ndarray) -> np.ndarray:
        return (cells[:, 2] - cells[:, 0]) / (cells.sum(axis=1) + 3)

    return np.column_stack((score(counts.sum(axis=1)[x]), score(counts[x, lead])))


def forecast(panel: np.ndarray, frozen: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """One theme and direction. No updating during a day or a held-out window."""
    if panel.ndim != 3 or panel.shape[2] != 4 or not panel.size or not np.isfinite(panel).all():
        raise ValueError("Expected finite daily panels")
    start = INITIAL if frozen is None else 0
    if len(panel) <= start:
        raise ValueError("Insufficient forecasting history")
    counts = np.zeros((3, 3, 3), dtype=int) if frozen is None else frozen.copy()
    output = []
    for i, day in enumerate(panel):
        predictions = predict(counts, day[:, :2])
        if i >= start:
            output.append(np.column_stack((day, predictions)))
        if frozen is None:
            x, lead = day[:, :2].astype(int).T + 1
            np.add.at(counts, (x, lead, np.sign(day[:, 2]).astype(int) + 1), 1)
    return np.stack(output), counts


def _metrics(panel: np.ndarray, draws: np.ndarray) -> tuple[dict, np.ndarray]:
    own, lead, bp, shared, base, extended = np.moveaxis(panel, -1, 0)
    y = np.sign(bp)

    def ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        return _ratios(num.sum(axis=1), den.sum(axis=1), draws)

    def direction(target: np.ndarray) -> dict:
        up = (target > 0) & (lead != 0)
        down = (target < 0) & (lead != 0)
        hits_up, hits_down = up & (lead > 0), down & (lead < 0)
        ba = (ratio(hits_up, up) + ratio(hits_down, down)) / 2
        return {
            "balanced": _summary(ba),
            "accuracy": _summary(ratio(hits_up | hits_down, up | down)),
            "trials": int((up | down).sum()),
            "hits": int((hits_up | hits_down).sum()),
        }

    loss = (y - extended) ** 2
    base_loss = (y - base) ** 2
    gain = 1 - ratio(loss, base_loss)
    positive, negative = lead > 0, lead < 0
    up = ratio(bp * positive, positive)
    down = ratio(bp * negative, negative)
    return {
        "n": y.size,
        "gain": _summary(gain),
        "vs_zero": _summary(1 - ratio(loss, y**2)),
        "base_mse": float(base_loss.mean()),
        "extended_mse": float(loss.mean()),
        "next": direction(y),
        "shared": direction(shared),
        "same_bar": direction(own),
        "after_up_bp": _summary(up),
        "after_down_bp": _summary(down),
        "spread_bp": _summary(up - down),
        "source_up_flat_down": [int((lead == sign).sum()) for sign in (1, 0, -1)],
        "flat_target": int((y == 0).sum()),
    }, gain


def evaluate(panels: dict[str, dict[str, np.ndarray]], stage: str) -> dict:
    """Pool equally sized theme panels and bootstrap paired dates in both directions."""
    if set(panels) != {"health", "tech"} or stage not in ("train", "validation", "review"):
        raise ValueError("Invalid themes or stage")
    arrays = [pair[key] for pair in panels.values() for key in DIRECTIONS]
    if len({a.shape for a in arrays}) != 1 or any(
        a.ndim != 3 or a.shape[-1] != len(COLUMNS) or not a.size or not np.isfinite(a).all()
        for a in arrays
    ):
        raise ValueError("Unbalanced prediction panels")
    draws = blocks(len(arrays[0]))

    def paired(pair: dict[str, np.ndarray]) -> dict:
        forward, g = _metrics(pair[DIRECTIONS[0]], draws)
        mirror, m = _metrics(pair[DIRECTIONS[1]], draws)
        return {"forward": forward, "mirror": mirror, "difference": _summary(g - m)}

    pooled = paired(
        {k: np.concatenate([v[k] for v in panels.values()], axis=1) for k in DIRECTIONS}
    )
    f = pooled["forward"]

    def above(stat: dict, floor: float = 0.0, *, strict: bool = False) -> bool:
        point = stat["value"]
        return (
            point is not None
            and point > floor
            and (not strict or (stat["ci95"] is not None and stat["ci95"][0] > floor))
        )

    gates = {
        "increment": above(f["gain"], strict=stage != "validation"),
        "asymmetry": above(pooled["difference"], strict=stage == "review"),
        "vs_zero": above(f["vs_zero"]),
        "same_direction": above(f["next"]["balanced"], 0.5),
        "positive_after_up": above(f["after_up_bp"]),
        "spread": above(f["spread_bp"]),
    }
    return {
        "passed": all(gates.values()),
        "gates": gates,
        "pooled": pooled,
        "themes": {k: paired(v) for k, v in panels.items()},
    }
