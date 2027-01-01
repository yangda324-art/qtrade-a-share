"""Time splits and paired uncertainty for the five predeclared starting portfolios."""

from __future__ import annotations

import numpy as np
import pandas as pd


def inner_folds(clock: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    if (
        not clock.signal.is_monotonic_increasing
        or not clock.signal.is_unique
        or not (
            (clock.signal < clock.entry)
            & (clock.entry < clock.exit)
            & (clock.signal >= "2020")
            & (clock.exit < "2024")
        ).all()
    ):
        raise ValueError("Bad signal calendar")
    bounds = ["2022-01", "2022-04", "2022-07", "2022-10", "2023-01"]
    folds = []
    for start, end in zip(bounds[:-1], bounds[1:], strict=True):
        train = np.flatnonzero(clock.exit < start)
        test = np.flatnonzero((clock.signal >= start) & (clock.exit < end))
        if (
            not len(train)
            or not len(test)
            or clock.exit.iloc[train[-1]] >= clock.signal.iloc[test[0]]
        ):
            raise ValueError("Incomplete or leaking fold")
        folds.append((train, test))
    return folds


def pairwise(ranks: np.ndarray) -> np.ndarray:
    """Exact pairwise Spearman from integer midranks, zero for missing observations."""

    def centered(use: np.ndarray, cols: np.ndarray) -> np.ndarray:
        # Count existing rank codes on the intersection. Ties take the midpoint
        # of their cumulative block; the common 0.5 offset cancels on centering.
        values = ranks[np.ix_(use, cols)].T.copy()
        x = np.empty(values.shape, dtype=float)
        for row, codes in zip(x, values, strict=True):
            counts = np.bincount(codes)
            row[:] = (counts.cumsum() - counts * 0.5)[codes]
        x = x.T
        x -= x.mean(axis=0)
        norm = np.linalg.norm(x, axis=0)
        return x / np.where(norm > 0, norm, np.nan)

    n, p = ranks.shape
    if ranks.dtype.kind not in "iu" or np.any(ranks < 0) or np.any(ranks > 2 * n):
        raise ValueError("Expected nonnegative doubled rank codes")
    valid = ranks > 0
    _, first, groups = np.unique(
        np.packbits(valid.T, axis=1), axis=0, return_index=True, return_inverse=True
    )
    masks = valid.T[first]
    ids = [np.flatnonzero(groups == j) for j in range(len(masks))]
    rho = np.full((p, p), np.nan)
    for j, left in enumerate(ids):
        for k in range(j, len(ids)):
            use = masks[j] & masks[k]
            if use.sum() < 0.90 * n:
                continue
            right = ids[k]
            a = centered(use, left)
            corr = a.T @ (a if k == j else centered(use, right))
            rho[np.ix_(left, right)] = corr
            rho[np.ix_(right, left)] = corr.T
    return np.clip(rho, -1, 1)


def paired(frame: pd.DataFrame, control: pd.DataFrame) -> dict:
    """Four-session-date circular blocks keep labels that share returns together."""
    if (
        not frame.signal.equals(control.signal)
        or not frame.signal.is_monotonic_increasing
        or not frame.signal.is_unique
    ):
        raise ValueError("Unpaired dates")
    d = frame.ic.to_numpy() - control.ic.to_numpy()
    n = len(d)
    if n < 16 or not np.isfinite(d).all():
        raise ValueError("Short or invalid series")
    blocks = np.random.default_rng(1601).integers(n, size=(10000, (n + 3) // 4))
    indices = ((blocks[:, :, None] + np.arange(4)) % n).reshape(len(blocks), -1)[:, :n]
    lcb = float(np.quantile(d[indices].mean(axis=1), 0.05 / 9))
    periods = {}
    for key in ("quarter", "cohort"):
        change = pd.Series(d).groupby(frame[key].to_numpy()).mean()
        if len(change) != 4:
            raise ValueError("Incomplete period comparison")
        periods[key + "s_up"] = int((change > 0).sum())
        periods.update({f"{key}_{k}": v for k, v in change.items()})
    return dict(
        delta=d.mean(),
        lower=lcb,
        **periods,
        top_diff=frame.excess.mean() - control.excess.mean(),
        ic_gate=bool(
            d.mean() >= 0.002
            and periods["quarters_up"] >= 3
            and periods["cohorts_up"] >= 3
            and lcb > 0
        ),
    )
