"""Phase 10: three fixed scoring rules on the same eleven active columns."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

FEATURES = (
    "total",
    "float",
    "Price_Chg20D",
    "Price_Chg120D",
    "Volatility_60D",
    "activity",
    "C",
    "gap",
    "body",
    "intraday",
    "gap_sq",
)
MODELS = ("elastic", "logistic", "quantile")
CHALLENGERS = MODELS[1:]


def winners(y: pd.Series) -> pd.Series:
    """Return the future top quintile indicator, using midranks for ties."""
    if len(y) < 20 or not y.index.is_unique or not np.isfinite(y.to_numpy()).all():
        raise ValueError("Invalid cross-section")
    return y.rank(ascending=False, method="average") <= (len(y) + 4) // 5


def _check(x: pd.DataFrame) -> None:
    if (
        tuple(x.columns) != FEATURES
        or not x.index.is_unique
        or len(x) < 20
        or not np.isfinite(x.to_numpy()).all()
    ):
        raise ValueError("Expected the frozen eleven-column design")


def training_arrays(samples: dict, exits: dict) -> tuple:
    if (
        len(samples) != 11
        or set(samples) != set(exits)
        or any(not (d.startswith("2022-") and d < exits[d] < "2023") for d in samples)
    ):
        raise ValueError("Training and label realization must stay in 2022")
    total = sum(len(x) for x, _ in samples.values())
    blocks = []
    for d in sorted(samples):
        x, y = samples[d]
        _check(x)
        if not x.index.equals(y.index):
            raise ValueError("Unpaired training sample")
        outcome = winners(y)
        if outcome.nunique() != 2:
            raise ValueError("Degenerate training labels")
        blocks.append(
            (
                x.to_numpy(),
                y.to_numpy(),
                outcome.astype(int).to_numpy(),
                np.full(len(x), total / (len(samples) * len(x))),
            )
        )
    return tuple(np.concatenate(parts) for parts in zip(*blocks, strict=True))


def fit(samples: dict, exits: dict, frozen: pd.Series) -> dict:
    from scipy.optimize import OptimizeWarning
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression, QuantileRegressor

    x, y, head, mass = training_arrays(samples, exits)
    if (
        tuple(frozen.index) != FEATURES
        or not (frozen != 0).all()
        or np.linalg.matrix_rank(x) != len(FEATURES)
    ):
        raise ValueError("Unexpected baseline or singular design")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        # scipy relays the native HiGHS thread limit even though it is not a scipy keyword.
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected: .*threads.*", category=OptimizeWarning
        )
        lr = LogisticRegression(
            C=1.0, solver="lbfgs", fit_intercept=True, tol=1e-9, max_iter=1000, random_state=0
        ).fit(x, head, sample_weight=mass)
        qr = QuantileRegressor(
            quantile=0.8,
            alpha=0.0,
            solver="highs-ds",
            fit_intercept=True,
            solver_options={"threads": 1},
        ).fit(x, y, sample_weight=mass)
    models = {"elastic": dict(weights=frozen.to_dict(), intercept=0.0)}
    for key, model in (("logistic", lr), ("quantile", qr)):
        beta = np.ravel(model.coef_)
        models[key] = dict(
            weights=dict(zip(FEATURES, beta.tolist(), strict=True)),
            intercept=float(np.ravel(model.intercept_)[0]),
            iterations=int(np.ravel(model.n_iter_)[0]),
        )
    trial = score(pd.DataFrame(x, columns=FEATURES), models)
    if not np.allclose(
        trial.logistic, lr.predict_proba(x)[:, 1], atol=1e-12, rtol=0
    ) or not np.allclose(trial["quantile"], qr.predict(x), atol=1e-12, rtol=0):
        raise ValueError("Saved coefficients do not reproduce estimator output")
    return models


def score(x: pd.DataFrame, models: dict) -> pd.DataFrame:
    _check(x)
    if set(models) != set(MODELS) or any(
        set(m["weights"]) != set(FEATURES) for m in models.values()
    ):
        raise ValueError("Scoring model mismatch")
    weights = pd.DataFrame({k: models[k]["weights"] for k in MODELS}).loc[list(FEATURES)]
    result = x @ weights + pd.Series({k: models[k]["intercept"] for k in MODELS})
    result["logistic"] = np.exp(-np.logaddexp(0.0, -result.logistic))
    if not np.isfinite(result.to_numpy()).all() or (result.nunique() < 2).any():
        raise ValueError("Invalid or constant model score")
    return result
