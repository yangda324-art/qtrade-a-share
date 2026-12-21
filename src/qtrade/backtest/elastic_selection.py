"""Paired stock selection and exposure accounting. No orders or fitting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.backtest.elastic_attribution import PARTS, STYLES, split
from qtrade.backtest.elastic_crossyear import MODELS
from qtrade.backtest.factor_screen import block_probabilities

SLOT_COUNT = 20
LEG = ["date", "leg"]


def targets(
    x: pd.DataFrame, y: pd.Series, lists: dict[str, list[str]]
) -> tuple[dict, pd.DataFrame]:
    """Equal starting amounts. Project outcomes only after the two lists are locked."""
    if (
        not x.index.is_unique
        or not x.index.equals(y.index)
        or not np.isfinite(y.to_numpy()).all()
        or not np.isfinite(x[STYLES].to_numpy()).all()
    ):
        raise ValueError("Unpaired target universe")
    frame = y.rename("outcome").to_frame()
    for m in MODELS:
        if (
            len(lists[m]) != SLOT_COUNT
            or len(set(lists[m])) != SLOT_COUNT
            or not set(lists[m]) <= set(y.index)
        ):
            raise ValueError("Changed top 20")
        frame[m] = frame.index.isin(lists[m])
    frame["weight_delta"] = (frame.elastic.astype(int) - frame.ols.astype(int)) / SLOT_COUNT
    parts = split(x[STYLES].to_numpy(), y.to_numpy()[:, None])
    for k in ("size", "reversal", "residual"):
        frame[k] = parts[k].ravel()
    frame["contribution"] = frame.weight_delta * y
    change = frame.weight_delta @ frame[["size", "reversal", "residual"]]
    k = int((frame.weight_delta > 0).sum())
    result = dict(pool=float(y.mean()), overlap=SLOT_COUNT - k, **change.to_dict())
    for m, sign in zip(MODELS, (-1, 1), strict=True):
        result[m] = float(y[frame[m]].mean())
        result[m + "_only"] = float(y[frame.weight_delta * sign > 0].mean()) if k else None
    result["spread"] = result["elastic"] - result["ols"]
    exclusive = (result["elastic_only"] - result["ols_only"]) * k / SLOT_COUNT if k else 0.0
    if not np.allclose(
        [change.sum(), frame.contribution.sum(), exclusive], result["spread"], atol=1e-11, rtol=0
    ):
        raise ValueError("Basket spread failed to reconcile")
    return result, frame.loc[frame.ols | frame.elastic].rename_axis("code").reset_index()


def match(detail: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pair the two *invested amounts* at each leg's start, never the realized P&L."""
    amounts = ["basis", "price", "dividend", "net", *PARTS]
    if (
        set(detail.model) != set(MODELS)
        or not set(detail.leg) <= {"night", "day"}
        or detail[LEG + ["model", "code", "signal"]].isna().any().any()
        or detail.duplicated(LEG + ["model", "code"]).any()
        or (detail.signal >= detail.date).any()
        or (detail.groupby(LEG).signal.nunique() != 1).any()
        or not np.isfinite(detail[amounts].to_numpy()).all()
        or (detail.basis < 0).any()
        or not np.allclose(detail[PARTS].sum(axis=1), detail.net, rtol=0, atol=1e-5)
        or not np.allclose(
            detail.price + detail.dividend + detail.cost + detail.tax, detail.net, rtol=0, atol=1e-5
        )
    ):
        raise ValueError("Invalid leg ledger")
    gross = detail.groupby(LEG + ["model"]).basis.sum().unstack(fill_value=0)
    common = gross.min(axis=1)
    scales = gross.rdiv(common, axis=0).fillna(0.0)
    idx = pd.MultiIndex.from_frame(detail[LEG])
    model = detail.model.to_numpy()
    fraction = np.where(model == "elastic", scales.elastic.reindex(idx), scales.ols.reindex(idx))
    sign = np.where(model == "elastic", 1.0, -1.0)
    if not np.isfinite(fraction).all() or (fraction < 0).any() or (fraction > 1).any():
        raise ValueError("Exposure multiplier is not a reduction")
    rows = detail[["signal", *LEG, "code"]].copy()
    for m in MODELS:
        active = model == m
        rows[m + "_base"] = np.where(active, detail.basis, 0.0)
        rows[m + "_raw"] = np.where(active, detail.net, 0.0)
        rows[m + "_net"] = rows[m + "_raw"] * fraction
        rows[m + "_gross"] = np.where(active, detail.price + detail.dividend, 0.0) * fraction
    rows["matched"] = detail.net * sign * fraction
    rows["unmatched"] = detail.net * sign * (1 - fraction)
    rows["gross_delta"] = rows.elastic_gross - rows.ols_gross
    rows["full_charges"] = rows.gross_delta + (detail.cost + detail.tax) * sign
    for k in PARTS:
        rows[k] = detail[k] * sign * fraction
    for m in MODELS:
        check = rows.assign(exposed=rows[m + "_base"] * fraction).groupby(LEG).exposed.sum()
        if not np.allclose(check, common, atol=1e-6, rtol=0):
            raise ValueError("Unequal matched bases")
    legs = rows.groupby(["signal", *LEG]).sum(numeric_only=True)
    legs["common"] = legs[["elastic_base", "ols_base"]].min(axis=1)
    if (
        not np.allclose(
            legs.matched + legs.unmatched, legs.elastic_raw - legs.ols_raw, atol=1e-5, rtol=0
        )
        or not np.allclose(legs.matched, legs[PARTS].sum(axis=1), atol=1e-5, rtol=0)
        or not np.allclose(legs.matched, legs.elastic_net - legs.ols_net, atol=1e-5, rtol=0)
    ):
        raise ValueError("Capital bridge did not reconcile")
    return legs.reset_index(), rows.groupby("code").sum(numeric_only=True).reset_index()


def stability(series: pd.Series, *, money: bool) -> dict:
    if not series.index.is_unique or series.empty or not np.isfinite(series).all():
        raise ValueError("Unknown or duplicate observations")
    tol = 1e-6 if money else 1e-12
    best = series.idxmax()
    rest = series.drop(best)
    return dict(
        total=float(series.sum()),
        mean=float(series.mean()),
        wins=int((series > tol).sum()),
        best=best,
        maximum=float(series.max()),
        ex_best=float(rest.sum()),
        stable=bool(series.sum() > tol and (series > tol).sum() >= 6 and rest.sum() > tol),
    )


def assess_year(periods: pd.DataFrame, year: str) -> dict:
    if (
        year not in {"2023", "2024"}
        or len(periods) != 11
        or not periods.index.is_monotonic_increasing
        or not periods.index.str.startswith(year + "-").all()
    ):
        raise ValueError("Invalid year or signal calendar")
    tests = {
        k: stability(periods[k], money=k == "matched") for k in ("spread", "matched", "residual")
    }
    p = float(block_probabilities(periods[["spread"]].to_numpy(), simultaneous=False)[0])
    gates = {k: t["stable"] for k, t in tests.items()} | {"paired": p <= 0.10}
    return dict(tests=tests, p=p, gates=gates, passed=all(gates.values()))


def verdict(years: dict) -> str:
    if set(years) != {"2023", "2024"}:
        raise ValueError("Both years are required")
    if not years["2024"]["passed"]:
        return "insufficient"
    return "cross_year" if years["2023"]["passed"] else "2024_only"
