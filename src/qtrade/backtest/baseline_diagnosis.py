"""Paired, no-refit diagnostics of a frozen 18-column cross-sectional score."""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from qtrade.backtest.baseline_robustness import panel_stats

YEARS = ("2022", "2023")
GROUPS = {
    "size": ("total", "float"),
    "momentum": ("Price_Chg20D", "Price_Chg120D"),
    "risk_activity": ("Volatility_60D", "activity"),
    "w036": ("A", "C", "D"),
    "distance": ("gap", "relative_gap", "gap_sq", "relative_gap_sq"),
    "body_family": ("body", "intraday", "body_sq", "intraday_sq"),
    "squares": ("gap_sq", "relative_gap_sq", "body_sq", "intraday_sq"),
}


def masks(weights: dict) -> dict:
    expected = set().union(*GROUPS.values()) | {"open_price"}
    if set(weights) != expected or not np.isfinite(list(weights.values())).all():
        raise ValueError("Unexpected baseline weights")
    return GROUPS | {k: (k,) for k in weights}


def paired_max_test(deltas: pd.DataFrame) -> pd.Series:
    """Two-sided max of absolute paired mean changes; shared signs within dates and masks."""
    if (
        not deltas.index.is_unique
        or not deltas.index.is_monotonic_increasing
        or not np.isfinite(deltas.values).all()
    ):
        raise ValueError("Unaligned paired deltas")
    if deltas.index.str[:4].tolist() != [y for y in YEARS for _ in range(11)]:
        raise ValueError("Need both annual panels")
    # Reset at the year boundary: date 11 must not share a block with date 12.
    blocks = np.vstack(
        [
            np.add.reduceat(part, np.arange(0, 11, 2), axis=0)
            for part in np.split(deltas.to_numpy(), 2)
        ]
    )
    null = np.array(list(product((-1, 1), repeat=12))) @ blocks
    observed = np.abs(blocks.sum(axis=0))
    p = (np.abs(null).max(axis=1, keepdims=True) >= observed - 1e-12).mean(axis=0)
    return pd.Series(p, index=deltas.columns)


def contributions(x: pd.DataFrame, frame: pd.DataFrame, weights: dict) -> tuple[list, list]:
    """Keep exact stock set, transformations, full-panel labels and all unmasked weights."""
    groups = masks(weights)
    if not x.index.equals(frame.index) or not x.columns.is_unique or set(x) != set(weights):
        raise ValueError("Design/score mismatch")
    terms = x.mul(pd.Series(weights), axis="columns")
    if not np.allclose(terms.sum(axis=1), frame.score, rtol=0, atol=1e-12):
        raise ValueError("Mismatched frozen score")
    corr = x.corr()
    if np.linalg.matrix_rank(corr) != len(weights):
        raise ValueError("Singular feature correlation")
    vif = pd.Series(np.diag(np.linalg.inv(corr)), index=corr.index)
    full = panel_stats(frame)
    records = []
    for key, cols in groups.items():
        selected = terms[list(cols)]
        effect = selected.sum(axis=1)
        removed = panel_stats(frame.assign(score=frame.score - effect))
        records.append(
            dict(
                mask=key,
                kind="group" if key in GROUPS else "single",
                full_ic=full["ic"],
                without_ic=removed["ic"],
                delta=full["ic"] - removed["ic"],
                partial_delta=full["partial"] - removed["partial"],
                lift_delta=full["lift"] - removed["lift"],
                spread_delta=full["spread"] - removed["spread"],
                contribution_sd=effect.std(ddof=0),
                sum_term_sd=selected.std(ddof=0).sum(),
                score_sd=frame.score.std(ddof=0),
            )
        )
    diagnostics = []
    for key in x:
        v = corr[key].drop(key)
        other = v.abs().idxmax()
        diagnostics.append(
            dict(
                feature=key,
                weight=weights[key],
                vif=vif[key],
                nearest=other,
                correlation=v[other],
                condition=np.linalg.cond(x.to_numpy()),
            )
        )
    return records, diagnostics


def summarize_masks(records: pd.DataFrame) -> pd.DataFrame:
    pivot = records.pivot(index="day", columns="mask", values="delta").sort_index()
    adjusted = paired_max_test(pivot)
    rows = []
    for mask, sub in records.groupby("mask"):
        row = dict(
            mask=mask,
            kind=sub.kind.iloc[0],
            p_max=adjusted[mask],
            mean_delta=sub.delta.mean(),
            mean_partial_delta=sub.partial_delta.mean(),
            mean_lift_delta=sub.lift_delta.mean(),
        )
        for year in YEARS:
            by = sub.loc[sub.day.str.startswith(year)]
            if len(by) != 11 or by.excluded.sum() != 3:
                raise ValueError("Invalid annual deletion sample")
            row.update(
                {
                    key + "_" + year: value
                    for key, value in dict(
                        ic=by.without_ic.mean(),
                        delta=by.delta.mean(),
                        wins=int((by.delta > 0).sum()),
                        losses=int((by.delta < 0).sum()),
                        partial=by.partial_delta.mean(),
                        lift=by.lift_delta.mean(),
                        trimmed=by.loc[~by.excluded, "delta"].mean(),
                        sd=by.contribution_sd.mean(),
                        retained_sd=by.contribution_sd.mean() / by.sum_term_sd.mean(),
                    ).items()
                }
            )
        row["trimmed_delta"] = sub.loc[~sub.excluded, "delta"].mean()
        status = "mixed"
        if row["trimmed_delta"] > 0 and all(
            row["delta_" + y] > 0 and row["wins_" + y] >= 6 for y in YEARS
        ):
            status = "retain" if row["mean_partial_delta"] > 0 else "size_dependent"
        elif row["trimmed_delta"] < 0 and all(
            row["delta_" + y] < 0 and row["losses_" + y] >= 6 for y in YEARS
        ):
            status = "review"
        rows.append(dict(**row, status=status))
    return pd.DataFrame(rows).sort_values(["kind", "mean_delta"], ascending=[True, False])


def diagnose(packed: dict, weights: dict, excluded: set[str]) -> tuple:
    rows, conditions = [], []
    for t, (x, frame) in sorted(packed.items()):
        a, b = contributions(x, frame, weights)
        rows.extend(dict(day=t, excluded=t in excluded, **record) for record in a)
        conditions.extend(dict(day=t, **record) for record in b)
    daily = pd.DataFrame(rows)
    return summarize_masks(daily), daily, pd.DataFrame(conditions)
