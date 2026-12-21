"""Exposure-only pruning and prespecified style-controlled cross-sectional diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.backtest.factor_screen import block_probabilities, holm


def prune(meta: pd.DataFrame, pairs: pd.DataFrame) -> tuple[list[str], list[dict]]:
    """Resolve conflicts without looking at outcomes or subsequent correlations."""
    if not meta.index.is_unique or not pairs.year.eq("2021").all():
        raise ValueError("Only unique training representatives are allowed")
    neighbors = {k: set() for k in meta.index}
    if len(pairs) != len(meta) * (len(meta) - 1) // 2 or pairs.duplicated(["a", "b"]).any():
        raise ValueError("Incomplete training matrix")
    for row in pairs.itertuples():
        if (
            row.a not in neighbors
            or row.b not in neighbors
            or row.a >= row.b
            or row.periods != 11
            or not 0 <= row.mean_abs_rho <= 1
        ):
            raise ValueError("Invalid training pair")
        if row.mean_abs_rho >= 0.8:
            neighbors[row.a].add(row.b)
            neighbors[row.b].add(row.a)
    removed = []
    while any(neighbors.values()):
        key = max(
            neighbors,
            key=lambda k: (len(neighbors[k]), -meta.at[k, "min_coverage"], -meta.at[k, "size"], k),
        )
        linked = neighbors.pop(key)
        removed.append(dict(factor=key, degree=len(linked), neighbors=";".join(sorted(linked))))
        for other in linked:
            neighbors[other].remove(key)
    return sorted(neighbors), removed


def _quintiles(scores: np.ndarray, returns: np.ndarray) -> np.ndarray:
    """Split each equal-score block uniformly across any boundaries it spans."""
    _, inv, counts = np.unique(scores.round(12), return_inverse=True, return_counts=True)
    means = np.bincount(inv, weights=returns) / counts
    right = counts.cumsum()
    left = right - counts
    edges = np.linspace(0, len(scores), 6)[:, None]
    weight = np.maximum(0, np.minimum(edges[1:], right) - np.maximum(edges[:-1], left))
    return weight @ means * 5 / len(scores)


def _rank(x: np.ndarray) -> np.ndarray:
    rank = pd.DataFrame(x).rank().to_numpy()
    return rank - rank.mean(axis=0)


def evaluate(x: pd.DataFrame, controls: pd.DataFrame, future: pd.Series) -> dict:
    """Controls start with the two size measures. Rerank after pairwise deletion."""
    if (
        not x.index.is_unique
        or not x.columns.is_unique
        or not x.index.equals(future.index)
        or not x.index.equals(controls.index)
        or controls.shape[1] != 6
        or not np.isfinite(future.to_numpy()).all()
        or not np.isfinite(controls.to_numpy()).all()
    ):
        raise ValueError("Invalid or misaligned cross-section")
    out = {}
    masks = {}
    for name in x:
        mask = np.isfinite(x[name].to_numpy())
        if mask.sum() < max(20, len(x) * 0.95) or x.loc[mask, name].nunique() < 5:
            out[name] = {"n": int(mask.sum()), "invalid": "coverage_or_ties"}
        else:
            masks.setdefault(mask.tobytes(), []).append(name)
    for key, names in masks.items():
        mask = np.frombuffer(key, dtype=bool)
        y = future.to_numpy()[mask]
        z = _rank(controls.to_numpy()[mask])
        ranked = _rank(np.column_stack((y, x.loc[mask, names].to_numpy())))
        if np.linalg.matrix_rank(z) != 6:
            raise ValueError("Singular style controls")
        # Centered ranks remove the intercept. QR gives nested size and full projections.
        q, _ = np.linalg.qr(z)
        size = ranked - q[:, :2] @ (q[:, :2].T @ ranked)
        residual = ranked - q @ (q.T @ ranked)
        scores = []
        for a in (ranked, size, residual):
            norm = np.linalg.norm(a, axis=0)
            if norm[0] < 1e-10:
                raise ValueError("Uninformative return ranks")
            unit = a / np.where(norm > 1e-10, norm, 1)
            scores.append(unit[:, 0] @ unit[:, 1:])
        fractions = np.sum(residual**2, axis=0) / np.sum(ranked**2, axis=0)
        for j, name in enumerate(names):
            row = dict(
                n=len(y),
                raw=float(scores[0][j]),
                size_ic=float(scores[1][j]),
                remaining=float(fractions[j + 1]),
            )
            if row["remaining"] < 0.01:
                row["invalid"] = "style_overlap"
            else:
                row.update(
                    partial=float(scores[2][j]), groups=_quintiles(residual[:, j + 1], y).tolist()
                )
            out[name] = row
    return out


def _summary(rows: list[dict], direction: int | None) -> dict:
    if len(rows) != 11 or direction not in (-1, 1, None):
        raise ValueError("Expected one year of diagnostics")
    bad = [r["invalid"] for r in rows if "invalid" in r]
    info = dict(min_n=min(r["n"] for r in rows), direction=direction, passed=False)
    if bad:
        return dict(info, invalid=bad[0], invalid_periods=len(bad))
    raw = np.array([r["partial"] for r in rows])
    sign = direction if direction is not None else (1 if raw.mean() >= 0 else -1)
    ic = raw * sign
    sd = float(ic.std(ddof=1))
    means = np.mean([r["groups"][::sign] for r in rows], axis=0)
    info.update(
        direction=sign,
        raw=float(sign * np.mean([r["raw"] for r in rows])),
        size_ic=float(sign * np.mean([r["size_ic"] for r in rows])),
        min_remaining=float(min(r["remaining"] for r in rows)),
        partial=float(ic.mean()),
        icir=float(ic.mean() / sd) if sd > 0 else 0,
        positive=int((ic > 0).sum()),
        first=float(ic[:5].mean()),
        last=float(ic[5:].mean()),
        without_best=float((ic.sum() - ic.max()) / 10),
        spread=float(means[-1] - means[0]),
        lift=float(means[-1] - means.mean()),
        **{f"q{i}": float(v) for i, v in enumerate(means, 1)},
    )
    info["passed"] = bool(
        sd > 0
        and info["partial"] >= 0.03
        and info["positive"] >= 7
        and min(info[k] for k in ("first", "last", "without_best", "spread", "lift")) > 0
    )
    return info


def annual(panels: dict, locked: dict[str, int] | None = None) -> tuple[dict, dict]:
    """Lock at most five exploratory signals; do not backfill in replication."""
    train = locked is None
    year = "2021" if train else "2022"
    days = sorted(panels)
    if len(days) != 11 or not all(t[:4] == year for t in days):
        raise ValueError("Invalid year")
    names = sorted(panels[days[0]] if train else locked)
    if (
        not names
        or any(set(panels[t]) != set(names) for t in days)
        or (not train and (len(names) > 5 or not set(locked.values()) <= {1, -1}))
    ):
        raise ValueError("Invalid frozen list")
    result = {
        k: _summary([panels[t][k] for t in days], None if train else locked[k]) for k in names
    }
    valid = [k for k in names if "invalid" not in result[k]]
    pvals = dict.fromkeys(names, 1.0)
    if valid:
        matrix = np.array(
            [[panels[t][k]["partial"] * result[k]["direction"] for k in valid] for t in days]
        )
        scales = np.linalg.norm(np.add.reduceat(matrix, np.arange(0, 11, 2), axis=0), axis=0)
        null_p = block_probabilities(matrix / np.where(scales > 0, scales, 1), simultaneous=train)
        pvals.update({k: float(p) for k, p in zip(valid, null_p, strict=True)})
    adjusted = pvals if train else holm(pvals)
    for k in names:
        result[k]["adjusted_p"] = adjusted[k]
        if not train:
            result[k]["one_sided_p"] = pvals[k]
    if not train:
        return result, {}
    eligible = sorted(
        (k for k in valid if result[k]["passed"]), key=lambda k: (-result[k]["icir"], k)
    )
    return result, {k: result[k]["direction"] for k in eligible[:5]}
