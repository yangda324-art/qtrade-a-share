"""Fixed-penalty rank regression and exact one-step refits for the size study."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.backtest.development_screen import unit

PENALTY = 0.10
SIZE = ("SmallTotal", "SmallFloat")
WATCH = (*SIZE, "ILLIQ_20D", "Amount_Mean_20D", "Volatility_60D")


def size_ranks(size: np.ndarray) -> np.ndarray:
    """Archive total/float are increasing point-in-time ranks. Small is high."""
    if size.ndim != 2 or size.shape[1] != 2 or not np.isfinite(size).all() or len(size) > 32767:
        raise ValueError("Invalid date-local cap ranks")
    return (2 * pd.DataFrame(size).rank(ascending=False)).to_numpy(np.uint16)


def weights(g: np.ndarray, ids: list[int]) -> np.ndarray:
    return np.linalg.solve(g[np.ix_(ids, ids)] + PENALTY * np.eye(len(ids)), g[ids, -1])


def additions(g: np.ndarray, selected: list[int], candidates: np.ndarray) -> tuple:
    """Each column solves a full augmented system via its scalar Schur complement."""
    if not len(candidates) or set(selected).intersection(candidates):
        raise ValueError("Expected unselected candidates")
    a = g[np.ix_(selected, selected)] + PENALTY * np.eye(len(selected))
    cross = g[np.ix_(selected, candidates)]
    solved = np.linalg.solve(a, np.column_stack([g[selected, -1], cross]))
    base, projection = solved[:, 0], solved[:, 1:]
    denom = g[candidates, candidates] + PENALTY - (projection * cross).sum(axis=0)
    if not np.isfinite(denom).all() or np.any(denom <= 0):
        raise ValueError("Invalid augmented Gram matrix")
    beta = (g[candidates, -1] - base @ cross) / denom
    return base[:, None] - projection * beta, beta


def rank_correlations(scores: np.ndarray, standardized_y: np.ndarray) -> np.ndarray:
    """Rowwise Spearman vs a centered unit-norm target rank; constant scores contribute zero."""
    if scores.shape[1] != len(standardized_y) or not np.isfinite(scores).all():
        raise ValueError("Invalid paired scores")
    # Most composite scores have no ties. Dot the sorted targets with 1..n;
    # recompute tied rows with true midranks instead of arbitrary tie breaking.
    order = np.argsort(scores, axis=1)
    sorted_x = np.take_along_axis(scores, order, axis=1)
    tied = (sorted_x[:, 1:] == sorted_x[:, :-1]).any(axis=1)
    n = scores.shape[1]
    axis = np.arange(n) - (n - 1) / 2
    ic = standardized_y[order] @ (axis / np.linalg.norm(axis))
    if tied.any():
        mid = pd.DataFrame(scores[tied].T).rank().to_numpy()
        ic[tied] = standardized_y @ unit(mid - mid.mean(axis=0))
    return ic


def competition(
    names: np.ndarray, daily: np.ndarray, baseline: np.ndarray, first: bool, quarters: np.ndarray
) -> pd.DataFrame:
    """Rank all candidates before applying the precommitted quarter stability test."""
    delta = daily - baseline[:, None]
    quarterly = np.stack([delta[quarters == q].mean(axis=0) for q in range(4)])
    if not np.isfinite(quarterly).all():
        raise ValueError("Incomplete validation quarters")
    mean = delta.mean(axis=0)
    improves = (quarterly > 0).sum(axis=0)
    eligible = (improves >= 3) & ((mean > 0) if first else (mean >= 0.002))
    table = pd.DataFrame(
        dict(
            factor=names,
            ic=daily.mean(axis=0),
            delta=mean,
            positive_quarters=improves,
            eligible=eligible,
            **{f"delta_q{i + 1}": v for i, v in enumerate(quarterly)},
        )
    )
    key = table.delta.round(12)
    table["rank"] = key.rank(method="min", ascending=False).astype(int)
    table["stable_rank"] = key.where(eligible).rank(method="min", ascending=False).astype("Int64")
    table = table.sort_values(["rank", "factor"]).reset_index(drop=True)
    table["winner"] = False
    if eligible.any():
        table.loc[table.eligible.idxmax(), "winner"] = True
    return table
