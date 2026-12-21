"""Head-selection and paired P&L diagnostics. No live trading or order generation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.backtest.baseline_robustness import panel_stats
from qtrade.backtest.factor_screen import block_probabilities, holm
from qtrade.strategies.research_elastic_head import CHALLENGERS, MODELS, winners
from qtrade.strategies.research_regularization import top


def evaluate(scores: pd.DataFrame, sizes: pd.DataFrame, y: pd.Series, picks: dict) -> pd.DataFrame:
    if (
        not scores.index.equals(y.index)
        or not sizes.index.equals(y.index)
        or tuple(scores.columns) != MODELS
        or set(picks) != set(MODELS)
    ):
        raise ValueError("Mismatched prediction universe")
    actual = winners(y)
    rows = []
    for m in MODELS:
        if top(scores[m]) != picks[m]:
            raise ValueError("Portfolio differs from frozen prediction")
        metrics = panel_stats(sizes.assign(score=scores[m], outcome=y))
        selected = picks[m]
        gross = float(y.loc[selected].mean())
        hits = int(actual.loc[selected].sum())
        rows.append(
            dict(
                model=m,
                n=len(y),
                positive=int(actual.sum()),
                base_rate=actual.mean(),
                hits=hits,
                precision=hits / len(selected),
                gross=gross,
                lift=gross - y.mean(),
                pool=y.mean(),
                ic=metrics["ic"],
                partial=metrics["partial"],
                overlap=len(set(selected).intersection(picks["elastic"])),
            )
        )
    return pd.DataFrame(rows)


def direction(delta: pd.Series, *, tolerance: float = 1e-12) -> dict:
    if (
        len(delta) != 11
        or not delta.index.is_unique
        or not delta.index.is_monotonic_increasing
        or not np.isfinite(delta).all()
    ):
        raise ValueError("Expected eleven ordered differences")
    best = delta.idxmax()
    rest = delta.drop(best)
    wins = int((delta > tolerance).sum())
    return dict(
        mean=float(delta.mean()),
        total=float(delta.sum()),
        wins=wins,
        best=best,
        ex_best=float(rest.sum()),
        ex_best_mean=float(rest.mean()),
        stable=bool(delta.sum() > tolerance and wins >= 6 and rest.sum() > tolerance),
    )


def comparisons(table: pd.DataFrame, year: str) -> dict:
    if (
        year not in ("2023", "2024")
        or set(table.model) != set(MODELS)
        or not table.signal.str.startswith(year + "-").all()
    ):
        raise ValueError("Unexpected forecast set")
    groups = {m: table[table.model == m].set_index("signal") for m in MODELS}
    ref = groups["elastic"]
    hit, ret = {}, {}
    for m in CHALLENGERS:
        f = groups[m]
        if not f[["n", "positive", "pool"]].equals(ref[["n", "positive", "pool"]]):
            raise ValueError("Unpaired cross-sections")
        hit[m] = f.precision - ref.precision
        ret[m] = f.gross - ref.gross
    raw = block_probabilities(pd.DataFrame(hit).to_numpy(), simultaneous=False)
    p = dict(zip(CHALLENGERS, raw.tolist(), strict=True))
    adj = holm(p)
    secondary = block_probabilities(pd.DataFrame(ret).to_numpy(), simultaneous=False)
    result = {}
    for m, p_ret in zip(CHALLENGERS, secondary.tolist(), strict=True):
        gain = direction(ret[m])
        precision = direction(hit[m])
        result[m] = dict(
            precision=precision,
            p=p[m],
            holm=adj[m],
            gross=gain,
            gross_p=p_ret,
            passed=bool(precision["mean"] > 0 and adj[m] <= 0.10 and gain["stable"]),
        )
    return result


def paired_book(base: pd.DataFrame, candidate: pd.DataFrame) -> pd.DataFrame:
    """Use identical starting exposure by overnight/day leg per Phase 8."""
    keys = ["signal", "date", "leg"]

    def group(f: pd.DataFrame) -> pd.DataFrame:
        if (
            f.duplicated([*keys, "code"]).any()
            or (f.basis <= 0).any()
            or not np.isfinite(f[["basis", "net"]].to_numpy()).all()
            or (f.signal >= f.date).any()
        ):
            raise ValueError("Bad holding cash flows")
        return f.groupby(keys)[["basis", "net"]].sum()

    pairs = (
        group(base).join(group(candidate), lsuffix="_base", rsuffix="_new", how="outer").fillna(0.0)
    )
    if pairs.reset_index().duplicated(["date", "leg"]).any():
        raise ValueError("Signals out of sync")
    pairs["common"] = pairs[["basis_base", "basis_new"]].min(axis=1)
    for k in ("base", "new"):
        weight = pairs.common.div(pairs["basis_" + k].replace(0, np.nan)).fillna(0.0)
        pairs["matched_" + k] = weight * pairs["net_" + k]
    pairs["matched"] = pairs.matched_new - pairs.matched_base
    pairs["raw"] = pairs.net_new - pairs.net_base
    return pairs.reset_index()


def economics(base: dict, candidate: dict, pairs: pd.DataFrame) -> dict:
    if not np.isclose(pairs.raw.sum(), candidate["net"] - base["net"], rtol=0, atol=1e-5):
        raise ValueError("Account attribution mismatch")
    stress = direction(pairs.groupby("signal").matched.sum(), tolerance=1e-6)
    checks = dict(
        profit=bool(candidate["return"] > max(0.0, base["return"])),
        drawdown=bool(candidate["drawdown"] <= base["drawdown"]),
        sharpe=bool(candidate["sharpe"] >= base["sharpe"]),
        matched=stress["stable"],
    )
    return dict(stress=stress, checks=checks, passed=all(checks.values()))
