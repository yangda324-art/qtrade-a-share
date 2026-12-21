"""Diagnostics of already frozen cross-sectional forecasts, never portfolio fills."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.backtest.core_screen import _quintiles
from qtrade.backtest.factor_screen import block_probabilities, holm

Q = [f"q{i}" for i in range(1, 6)]
SIZES = ("total", "float")


def _group_metrics(groups: np.ndarray, pool: float) -> dict:
    if not np.isclose(groups.mean(), pool, atol=1e-11, rtol=0):
        raise ValueError("Non-conserving group allocation")
    return dict(zip(Q, groups, strict=True)) | dict(
        pool=pool,
        spread=groups[-1] - groups[0],
        lift=groups[-1] - pool,
        monotone=bool((np.diff(groups) > 0).all()),
    )


def _unit(a: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(a, axis=0)
    if np.any(norms < 1e-10):
        raise ValueError("Constant or collinear ranks")
    return a / norms


def _residual(xy: np.ndarray, controls: np.ndarray) -> np.ndarray:
    q, r = np.linalg.qr(controls)
    if np.linalg.matrix_rank(r) != controls.shape[1]:
        raise ValueError("Cannot separate size exposures")
    return xy - q @ (q.T @ xy)


def panel_stats(frame: pd.DataFrame) -> dict:
    """All size attribution is in rank space, *after* scores have been frozen."""
    if (
        len(frame) < 20
        or not frame.index.is_unique
        or not np.isfinite(frame.to_numpy()).all()
        or (frame[list(SIZES)] <= 0).any().any()
    ):
        raise ValueError("Invalid diagnostic sample")
    rank = frame[["score", "outcome", *SIZES]].rank().to_numpy()
    rank = _unit(rank - rank.mean(axis=0))
    xy, size = rank[:, :2], rank[:, 2:]
    e = _residual(xy, size)
    fitted = xy - e
    signed = _unit(e)
    squares = size**2
    nonlinear = _unit(_residual(xy, np.column_stack((size, squares - squares.mean(axis=0)))))
    result = dict(
        n=len(frame),
        ic=xy[:, 0] @ xy[:, 1],
        partial=signed[:, 0] @ signed[:, 1],
        quadratic=nonlinear[:, 0] @ nonlinear[:, 1],
        size_component=fitted[:, 0] @ fitted[:, 1],
        residual_component=e[:, 0] @ e[:, 1],
    )
    if abs(result["ic"] - result["size_component"] - result["residual_component"]) > 1e-10:
        raise ValueError("Broken IC decomposition")
    for i, key in enumerate(SIZES):
        result["score_vs_" + key] = xy[:, 0] @ size[:, i]
        result["small_" + key + "_ic"] = -xy[:, 1] @ size[:, i]
    return result | _group_metrics(
        _quintiles(frame.score.to_numpy(), frame.outcome.to_numpy()), frame.outcome.mean()
    )


def stratified(frame: pd.DataFrame, key: str) -> tuple[dict, list[dict]]:
    """Compare equal score fractions inside each size band, with identical band weights."""
    if key not in SIZES or len(frame) < 25 or not frame.index.is_unique:
        raise ValueError("Invalid size stratification")
    ordered = frame.sort_index().sort_values(key, kind="stable")
    details = []
    for i, idx in enumerate(np.array_split(np.arange(len(frame)), 5), 1):
        f = ordered.iloc[idx]
        ic = f.score.rank().corr(f.outcome.rank())
        if not np.isfinite(ic):
            raise ValueError("Undefined within-band correlation")
        groups = _quintiles(f.score.to_numpy(), f.outcome.to_numpy())
        details.append(dict(band=i, n=len(f), ic=ic, **_group_metrics(groups, f.outcome.mean())))
    data = pd.DataFrame(details)
    overall = _group_metrics(np.average(data[Q], axis=0, weights=data.n), frame.outcome.mean())
    return dict(n=len(frame), ic=np.average(data.ic, weights=data.n), **overall), details


def _check_dates(frame: pd.DataFrame, year: str) -> None:
    if (
        year not in ("2022", "2023")
        or len(frame) != 11
        or not frame.day.is_unique
        or not frame.day.is_monotonic_increasing
        or not frame.day.str.startswith(year + "-").all()
    ):
        raise ValueError("Expected the 11 ordered review dates")


def summarize(frame: pd.DataFrame, *, year: str = "2022") -> dict:
    _check_dates(frame, year)
    means = frame.mean(numeric_only=True)
    q = means[Q].to_numpy()
    info = dict(means)
    info.update(
        rows=int(frame.n.sum()),
        median=float(frame.ic.median()),
        icir=float(frame.ic.mean() / frame.ic.std(ddof=1)) if frame.ic.std(ddof=1) > 0 else None,
        monotone_dates=int(frame.monotone.sum()),
        increasing=bool((np.diff(q) > 0).all()),
    )
    for k in ("ic", "partial", "spread", "lift"):
        if k in frame:
            info[k + "_wins"] = int((frame[k] > 0).sum())
    info.update({f"step_{j}_{j + 1}": v for j, v in enumerate(np.diff(q), 1)})
    return info


def stress(panels: dict[str, pd.DataFrame], *, year: str = "2022") -> pd.DataFrame:
    """Apply the *same* date masks, defined on pooled IC, to every panel."""
    full = panels["all"]
    _check_dates(full, year)
    ordered = full.sort_values(["ic", "day"])
    drops = {f"top{k}": ordered.day.tail(k) for k in range(1, 4)}
    drops["bottom3"] = ordered.day.head(3)
    drops.update({f"window_{i + 1}": full.day.iloc[i : i + 3] for i in range(9)})
    rows = []
    for scope, frame in panels.items():
        if not frame.day.tolist() == full.day.tolist():
            raise ValueError("Mismatched dates")
        for name, dates in drops.items():
            kept = frame.loc[~frame.day.isin(dates)]
            rows.append(
                dict(
                    scope=scope,
                    test=name,
                    removed=";".join(sorted(dates)),
                    n=len(kept),
                    **kept[["ic", "partial", "spread", "lift"]].mean().to_dict(),
                )
            )
    return pd.DataFrame(rows)


def decide(
    pooled: pd.DataFrame, summary: pd.DataFrame, drops: pd.DataFrame, *, year: str = "2022"
) -> dict:
    _check_dates(pooled, year)
    probs = block_probabilities(pooled[["ic", "partial"]].to_numpy(), simultaneous=False)
    p = dict(zip(["ic", "partial"], probs.tolist(), strict=True))
    adj = holm(p)
    f = summary.loc["all"]
    kept = drops.loc[drops.scope == "all"].set_index("test")
    minimum = float(kept.loc[kept.index.str.startswith("window_"), "ic"].min())
    checks = {
        "time": bool(
            f.ic >= 0.03
            and f.ic_wins >= 7
            and f["median"] > 0
            and kept.at["top2", "ic"] > 0
            and minimum > 0
            and adj["ic"] <= 0.10
        ),
        "size": bool(
            f.partial >= 0.03
            and f.partial_wins >= 7
            and adj["partial"] <= 0.10
            and f.ic > 0
            and f.residual_component >= f.ic / 2
            and all(summary.at["matched_" + key, "spread"] > 0 for key in SIZES)
        ),
        "pools": all(
            min(row.ic, row.partial, row.spread) > 0 and row.ic_wins >= 6
            for row in summary.loc[["original", "expansion"]].itertuples()
        ),
        "groups": bool(f.increasing and min(f.lift_wins, f.spread_wins) >= 7),
    }
    return dict(p=p, holm=adj, worst_window_ic=minimum, checks=checks, passed=all(checks.values()))
