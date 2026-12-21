"""Frozen linear baseline and two low-complexity alternatives for historical panels."""

from __future__ import annotations

from hashlib import sha256
from itertools import combinations_with_replacement

import numpy as np
import pandas as pd

from qtrade.strategies.research_turnover import design, slopes
from qtrade.strategies.research_volatility import remove_controls

COLS = ["R", "T", "V"]
CANDIDATES = ("ridge", "forest")
ARMS = ("base", *CANDIDATES)
SEED = 20261217


def quadratic(x: pd.DataFrame) -> pd.DataFrame:
    """Standardize only among stocks eligible on this signal date."""
    frame = x[COLS].copy()
    for a, b in combinations_with_replacement(COLS, 2):
        frame[a + b] = x[a] * x[b]
    sd = frame.std(ddof=0)
    if not np.isfinite(frame.values).all() or (sd < 1e-10).any():
        raise ValueError("Degenerate polynomial feature")
    return (frame - frame.mean()) / sd


def fit(samples: dict) -> tuple[dict, dict]:
    """Inputs keyed by signal day: (maturity, contemporaneous raw features, future return)."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge

    if len(samples) != 48 or any(
        not "2021-01-04" <= d < row[0] <= "2022-12-30" for d, row in samples.items()
    ):
        raise ValueError("Require 48 training dates with matured labels")
    xs, polys, ys, betas, counts = [], [], [], [], {}
    for day, (_, raw, future) in sorted(samples.items()):
        x = design(raw)
        betas.append(slopes(x, future)["base"])
        y = future.rank()
        if y.std(ddof=0) < 1e-10:
            raise ValueError("Constant training ranks")
        xs.append(x[COLS])
        polys.append(quadratic(x))
        ys.append((y - y.mean()) / y.std(ddof=0))
        counts[day] = len(y)
    w = np.concatenate([np.full(n, 1 / n) for n in counts.values()])
    labels = pd.concat(ys, ignore_index=True)
    base = pd.DataFrame(betas).mean()
    ridge = Ridge(alpha=0.10 * len(samples), fit_intercept=False, solver="cholesky")
    ridge.fit(pd.concat(polys, ignore_index=True), labels, sample_weight=w)
    forest = RandomForestRegressor(
        n_estimators=96,
        max_depth=3,
        min_samples_leaf=200,
        max_features=2,
        bootstrap=True,
        criterion="squared_error",
        random_state=SEED,
        n_jobs=1,
    )
    forest.fit(pd.concat(xs, ignore_index=True), labels, sample_weight=w)
    # Hash learned splits and leaf predictions without storing a pickle.
    digest = sha256()
    for tree in forest.estimators_:
        t = tree.tree_
        for a in (t.children_left, t.children_right, t.feature, t.threshold, t.value):
            digest.update(a.tobytes())
    evidence = dict(
        dates=counts,
        observations=len(labels),
        base=base.to_dict(),
        ridge=dict(zip(ridge.feature_names_in_, ridge.coef_.tolist(), strict=True)),
        alpha=ridge.alpha,
        forest=forest.get_params(),
        forest_sha256=digest.hexdigest(),
    )
    return dict(base=base, ridge=ridge, forest=forest), evidence


def score(models: dict, raw: pd.DataFrame) -> dict[str, pd.Series]:
    """No future returns are supplied. Nonlinear maps can reintroduce size exposure."""
    x = design(raw)
    controls = raw[["total", "listed"]].rank()
    result = {"base": x[COLS].dot(models["base"])}
    for k, frame in (("ridge", quadratic(x)), ("forest", x[COLS])):
        values = pd.Series(models[k].predict(frame), index=x.index)
        result[k] = remove_controls(values, controls)
    return result
