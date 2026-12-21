"""Cross-sectional redundancy diagnostics. No forecast targets or performance inputs."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


def quality(panels: list[pd.DataFrame]) -> pd.DataFrame:
    if not panels or any(
        len(x) < 5
        or not x.index.is_unique
        or not x.columns.is_unique
        or not x.columns.equals(panels[0].columns)
        or np.isinf(x.to_numpy()).any()
        for x in panels
    ):
        raise ValueError("Require aligned and unique exposures without infinity")
    table = pd.DataFrame(
        {
            "min_coverage": pd.concat([x.notna().mean() for x in panels], axis=1).min(axis=1),
            "min_levels": pd.concat([x.nunique() for x in panels], axis=1).min(axis=1),
        }
    )
    table["eligible"] = (table.min_coverage >= 0.95) & (table.min_levels >= 5)
    return table


@dataclass(frozen=True)
class Similarity:
    names: list[str]
    signed: np.ndarray
    absolute: np.ndarray
    periods: np.ndarray


def correlations(panels: list[pd.DataFrame], names: list[str]) -> Similarity:
    """Each date has equal weight; pairwise deletion precedes ranking."""
    n = len(names)
    signed = np.zeros((n, n))
    absolute = np.zeros_like(signed)
    periods = np.zeros_like(signed, dtype=int)
    for x in panels:
        a = x[names]
        if a.isna().values.any():
            rho = a.corr(method="spearman", min_periods=math.ceil(len(a) * 0.90)).to_numpy()
        else:
            ranks = a.rank().to_numpy(copy=True)
            ranks -= ranks.mean(axis=0)
            norm = np.linalg.norm(ranks, axis=0)
            ranks /= np.where(norm > 0, norm, np.nan)
            rho = ranks.T @ ranks
        mask = np.isfinite(rho)
        values = np.where(mask, np.clip(rho, -1, 1), 0)
        signed += values
        absolute += abs(values)
        periods += mask
    # Never substitute zero for an undefined or incomplete pair.
    divisor = np.where(periods == len(panels), periods, np.nan)
    return Similarity(names, signed / divisor, absolute / divisor, periods)


def linkage(similarity: np.ndarray) -> np.ndarray:
    """Average linkage, retaining cluster sizes, in scipy linkage row format."""
    n = len(similarity)
    if (
        n < 1
        or similarity.shape != (n, n)
        or not np.isfinite(similarity).all()
        or (
            (similarity < 0).any()
            or (similarity > 1).any()
            or not np.allclose(similarity, similarity.T)
            or not np.allclose(np.diag(similarity), 1)
        )
    ):
        raise ValueError("Incomplete or invalid training similarity")
    dist = 1 - similarity.astype(float)
    np.fill_diagonal(dist, np.inf)
    ids = np.arange(n)
    counts = np.ones(n, dtype=int)
    rows = np.empty((n - 1, 4))
    for step in range(n - 1):
        i, j = divmod(int(dist.argmin()), n)
        total = counts[i] + counts[j]
        rows[step] = ids[i], ids[j], dist[i, j], total
        # A merged cluster represents all original leaves, not two equal subtrees.
        row = (counts[i] * dist[i] + counts[j] * dist[j]) / total
        dist[i, :] = dist[:, i] = row
        dist[j, :] = dist[:, j] = np.inf
        ids[i], counts[i] = n + step, total
    return rows


def cut(tree: np.ndarray, threshold: float) -> list[list[int]]:
    n = len(tree) + 1
    nodes = {i: [i] for i in range(n)}
    for step, (left, right, distance, _) in enumerate(tree):
        if distance > threshold + 1e-12:
            break
        nodes[n + step] = nodes.pop(int(left)) + nodes.pop(int(right))
    return sorted(nodes.values(), key=min)


def fit(sim: Similarity, coverage: pd.Series, names: list[str]) -> tuple[np.ndarray, pd.DataFrame]:
    """Select a descriptive medoid for each cluster, without using subsequent dates."""
    names = sorted(names)
    ids = [sim.names.index(k) for k in names]
    matrix = sim.absolute[np.ix_(ids, ids)]
    tree = linkage(matrix)
    rows = []
    for number, group in enumerate(cut(tree, 0.20), 1):
        scores = matrix[np.ix_(group, group)].mean(axis=1)
        best = min(
            range(len(group)),
            key=lambda i: (
                -round(float(scores[i]), 12),
                -coverage[names[group[i]]],
                names[group[i]],
            ),
        )
        rep = names[group[best]]
        for j in group:
            rows.append((names[j], j, number, rep, len(group), names[j] == rep))
    return tree, pd.DataFrame(
        rows, columns=["factor", "leaf", "cluster", "representative", "size", "is_rep"]
    )
