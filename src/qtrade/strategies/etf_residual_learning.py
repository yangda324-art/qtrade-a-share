"""Small, fixed linear models for the ETF residual interaction study."""

from __future__ import annotations

from warnings import catch_warnings, simplefilter

import numpy as np

MAIN = ("S", "A", "V", "G", "D")
TERMS = (*MAIN, "SA", "SV", "SG")
RIDGE = 0.1
LASSO = 0.005


def _standardize(train: np.ndarray, current: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center, scale = train.mean(axis=0), train.std(axis=0)
    if (scale <= 1e-12).any():
        raise ValueError("Constant training feature")
    return (train - center) / scale, (current - center) / scale


def design(train: np.ndarray, current: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit both scaling steps on previous dates only. Rows are ETF-clock pairs."""
    if (
        train.ndim != 2
        or current.ndim != 2
        or train.shape[1] != len(MAIN)
        or current.shape[1] != len(MAIN)
        or not len(train)
        or not len(current)
        or not np.isfinite(train).all()
        or not np.isfinite(current).all()
    ):
        raise ValueError("Invalid feature matrix")
    x, z = _standardize(train, current)
    a, b = _standardize(x[:, :1] * x[:, 1:4], z[:, :1] * z[:, 1:4])
    return np.column_stack((x, a)), np.column_stack((z, b))


def forecast(
    train: np.ndarray, target: np.ndarray, current: np.ndarray
) -> tuple[dict[str, np.ndarray], dict]:
    """Fit a single fold. No label from the forecast day is accepted."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import Lasso, LinearRegression, Ridge

    x, z = design(train, current)
    if target.shape != (len(x),) or not np.isfinite(target).all() or target.std() <= 1e-12:
        raise ValueError("Invalid training label")
    mu, sigma = float(target.mean()), float(target.std())
    y = (target - mu) / sigma
    predictions = {"mean": np.full(len(z), mu), "zero": np.zeros(len(z))}
    trace = {"train_rows": len(y), "mean_bp": mu, "scale_bp": sigma, "models": {}}
    arms = {
        "m0": (0,),
        "m1": tuple(range(len(MAIN))),
        "m2": tuple(range(len(TERMS))),
        "without_sa": tuple(i for i, term in enumerate(TERMS) if term != "SA"),
    }
    for arm, cols in arms.items():
        models = {
            "ols": LinearRegression(),
            # sklearn Ridge penalizes the sum, not the mean, of squared errors.
            "ridge": Ridge(alpha=RIDGE * len(y), solver="cholesky"),
            "lasso": Lasso(alpha=LASSO, tol=1e-10, max_iter=5000),
        }
        if arm == "m0":
            models = {"ols": models["ols"]}
        elif arm == "without_sa":
            models = {"ridge": models["ridge"]}
        for family, model in models.items():
            name = f"{arm}_{family}"
            with catch_warnings():
                simplefilter("error", ConvergenceWarning)
                model.fit(x[:, cols], y)
            if family == "ols" and model.rank_ != len(cols):
                raise ValueError("Rank-deficient training design")
            predictions[name] = mu + sigma * model.predict(z[:, cols])
            trace["models"][name] = {
                "intercept": float(model.intercept_),
                "standardized_slopes": {
                    TERMS[i]: float(b) for i, b in zip(cols, model.coef_, strict=True)
                },
            }
    return predictions, trace
