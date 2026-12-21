"""Date-balanced, no-intercept ranking models for the fixed Phase 5 design."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

COLUMNS = (
    "total",
    "float",
    "Price_Chg20D",
    "Price_Chg120D",
    "Volatility_60D",
    "activity",
    "A",
    "C",
    "D",
    "open_price",
    "gap",
    "body",
    "relative_gap",
    "intraday",
    "gap_sq",
    "body_sq",
    "relative_gap_sq",
    "intraday_sq",
)
GRID = {
    "ols": ((0.0, 0.0),),
    "ridge": ((0.0, 0.02), (0.0, 0.10), (0.0, 0.40)),
    "lasso": ((0.001, 0.0), (0.005, 0.0), (0.020, 0.0)),
    "elastic": ((0.001, 0.02), (0.005, 0.10), (0.020, 0.40)),
}
EPS = 1e-10


def fit(training: dict, penalty: tuple[float, float]) -> pd.Series:
    """Minimize half the date-mean MSE + a*L1 + b*L2^2/2."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import ElasticNet, Lasso, Ridge

    if not training or any(not day.startswith("2022-") for day in training):
        raise ValueError("Training must stay in 2022")
    blocks = []
    for x, y in training.values():
        if (
            tuple(x.columns) != COLUMNS
            or not x.index.equals(y.index)
            or not x.index.is_unique
            or len(x) < 20
        ):
            raise ValueError("Unaligned 18-feature training data")
        blocks.append(np.column_stack((x, y)) / np.sqrt(len(x) * len(training)))
    matrix = np.vstack(blocks)
    X, Y = matrix[:, :-1], matrix[:, -1]
    if not np.isfinite(matrix).all() or np.linalg.matrix_rank(X) != len(COLUMNS):
        raise ValueError("Bad design matrix")
    a, b = penalty
    if a == b == 0:
        beta = np.linalg.lstsq(X, Y, rcond=None)[0]
    elif a == 0:
        beta = Ridge(alpha=b, fit_intercept=False, solver="svd").fit(X, Y).coef_
    else:
        # sklearn divides the squared error by n for Lasso/ElasticNet, not Ridge.
        opts = dict(
            alpha=(a + b) / len(X),
            fit_intercept=False,
            tol=1e-11,
            max_iter=15000,
            selection="cyclic",
        )
        model = ElasticNet(l1_ratio=a / (a + b), **opts) if b else Lasso(**opts)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            beta = model.fit(X, Y).coef_
    grad = X.T @ (X @ beta - Y) + b * beta
    kkt = np.where(beta != 0, abs(grad + a * np.sign(beta)), np.maximum(0, abs(grad) - a))
    if not np.isfinite(kkt).all() or kkt.max() > 1e-8:
        raise ValueError("Unverified penalty scaling or convergence")
    return pd.Series(beta, index=COLUMNS)


def folds(exits: dict[str, str]) -> dict[str, list[str]]:
    days = sorted(exits)
    if len(days) != 11 or any(not d.startswith("2022-") or not d < exits[d] < "2023" for d in days):
        raise ValueError("Expected 11 development windows")
    splits = {d: [p for p in days if exits[p] < d] for d in days[6:]}
    if any(train != days[:i] for i, train in enumerate(splits.values(), 5)):
        raise ValueError("Unexpected overlap or embargo")
    return splits


def tune(training: dict, exits: dict[str, str]) -> tuple[dict, pd.DataFrame]:
    if set(training) != set(exits):
        raise ValueError("Training label mismatch")
    splits = folds(exits)
    rows, selected = [], {}
    for name, grid in GRID.items():
        options = []
        for a, b in grid:
            values = []
            for day, train in splits.items():
                w = fit({t: training[t] for t in train}, (a, b))
                x, y = training[day]
                score = x @ w
                ic = float(score.rank().corr(y)) if score.nunique() > 1 else None
                values.append(ic)
                rows.append(
                    dict(
                        model=name,
                        a=a,
                        b=b,
                        day=day,
                        train_n=len(train),
                        last_exit=exits[train[-1]],
                        ic=ic,
                        nonzero=int((w.abs() > EPS).sum()),
                    )
                )
            if all(v is not None and np.isfinite(v) for v in values):
                options.append((float(np.mean(values)), a, b))
        if not options:
            raise ValueError("No valid temporal candidate: " + name)
        _, a, b = max(options)
        selected[name] = (a, b)
    return selected, pd.DataFrame(rows)


def top(score: pd.Series) -> list[str]:
    if not np.isfinite(score).all() or score.nunique() < 2 or len(score) < 20:
        raise ValueError("Degenerate cross-section")
    return score.sort_index().nlargest(20, keep="first").index.tolist()


def sensitivity(training: dict, test_x: dict, w: pd.Series, penalty: tuple) -> tuple:
    """Omit one training date at a time; hold the penalty and test features fixed."""
    others = pd.DataFrame(
        {t: fit({k: v for k, v in training.items() if k != t}, penalty) for t in training}
    )
    shifts = np.linalg.norm(others.sub(w, axis=0), axis=0) / np.linalg.norm(w)
    signs = np.sign(others.where(others.abs() > EPS, 0))
    active = w.abs() > EPS
    same = signs.eq(np.sign(w.where(active, 0)), axis=0).mean(axis=1)
    weights = pd.DataFrame(
        dict(
            weight=w,
            nonzero=(others.abs() > EPS).sum(axis=1),
            same_nonzero_sign=same.where(active),
            min_weight=others.min(axis=1),
            max_weight=others.max(axis=1),
        )
    )
    keep = []
    for day, x in test_x.items():
        chosen = set(top(x @ w))
        for omitted, score in (x @ others).items():
            keep.append(
                dict(day=day, omitted=omitted, retained=len(chosen.intersection(top(score))) / 20)
            )
    retained = pd.DataFrame(keep)
    stats = dict(
        nonzero=int(active.sum()),
        relative_l2=float(shifts.mean()),
        retention=float(retained.retained.mean()),
        sign_agreement=float(same[active].mean()),
    )
    return stats, weights.rename_axis("feature").reset_index(), retained
