"""Test downside and debt contraction separately; neither amounts to a forced sale."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.backtest.margin_dev import tail
from qtrade.strategies.research_leverage import CONTROLS
from qtrade.strategies.research_volatility import remove_controls


def partial(x: pd.DataFrame, y: pd.Series) -> float:
    if not x.index.equals(y.index) or not np.isfinite(y).all():
        raise ValueError("Invalid label alignment")
    z = x[CONTROLS + ["sh"]]
    z = z.loc[:, z.nunique() > 1].rank()
    if len(x) < z.shape[1] + 5:
        raise ValueError("Insufficient observations")
    a = remove_controls(x.crowding.rank(), z)
    b = remove_controls(y.rank(), z)
    return float(a.corr(b))


def _groups(x: pd.DataFrame, y: pd.Series, extra: set[str]) -> dict:
    groups = {}
    for k, mask in {
        "sh": x.sh == 1,
        "sz": x.sh == 0,
        "original": ~x.index.isin(extra),
        "expansion": x.index.isin(extra),
        "prior_loss": x.ret5 < 0,
    }.items():
        try:
            groups[k] = partial(x.loc[mask], y.loc[mask])
        except ValueError:
            groups[k] = None
    return groups


def _contrast(x: pd.DataFrame, y: pd.Series) -> dict:
    # tail() selects the lowest fifth; negate to select the highest risk scores.
    r = tail(-x.crowding, y)
    return {"high": r["weak"], "pool": r["pool"], "gap": r["spread"]}


def period(x: pd.DataFrame, y: pd.Series, later: dict | None, extra: set[str]) -> dict:
    price = dict(
        n=len(x),
        ic=float(x.crowding.rank().corr((-y).rank())),
        partial=partial(x, -y),
        groups=_groups(x, -y, extra),
        returns=_contrast(x, y),
        loss=_contrast(x, (y <= -0.05).astype(float)),
    )
    if later is None:
        return dict(price=price, contraction=None)
    # Match only for this secondary outcome. A reported zero is not a missing symbol.
    observed = x.loc[x.index.isin(later)]
    m = pd.Series({c: later[c][0] for c in observed.index}, dtype=float)
    if (m < 0).any() or not np.isfinite(m).all():
        raise ValueError("Invalid future debt")
    if len(m) < 0.95 * len(x):
        return dict(price=price, contraction=dict(n=len(m), incomplete=True))
    drop = 1 - m / observed.debt
    debt = dict(
        n=len(m),
        ic=float(observed.crowding.rank().corr(drop.rank())),
        partial=partial(observed, drop),
        groups=_groups(observed, drop, extra),
        frequency=_contrast(observed, (drop > 0).astype(float)),
        joint=_contrast(observed, ((drop > 0) & (y.loc[m.index] < 0)).astype(float)),
        change=_contrast(observed, drop),
        later=m.to_dict(),
    )
    return dict(price=price, contraction=debt)


def _interval(v: np.ndarray) -> list[float]:
    n = len(v)
    if n not in (47, 48) or not np.isfinite(v).all():
        raise ValueError("Incomplete sequence")
    starts = np.random.default_rng(20261217).integers(n, size=(10000, 16))
    indices = ((starts[:, :, None] + np.arange(3)) % n).reshape(10000, 48)[:, :n]
    return np.quantile(v[indices].mean(axis=1), [0.025, 0.975]).tolist()


def _stats(rows: list[dict], keys: tuple) -> dict:
    result = dict(
        dates=len(rows),
        n=sum(r["n"] for r in rows),
        positive=sum(r["partial"] > 0 for r in rows),
        ic=float(np.mean([r["ic"] for r in rows])),
        partial=float(np.mean([r["partial"] for r in rows])),
    )
    for k in keys:
        result[k] = {f: float(np.mean([r[k][f] for r in rows])) for f in ("high", "pool", "gap")}
    return result


def summarize(records: dict) -> dict:
    ordered = sorted(records)
    if len(ordered) != 48 or records[ordered[-1]]["contraction"] is not None:
        raise ValueError("Unexpected coverage")
    checks = {}
    result = {}
    for label, keys in [
        ("price", ("returns", "loss")),
        ("contraction", ("frequency", "joint", "change")),
    ]:
        dates = ordered if label == "price" else ordered[:-1]
        rows = [records[t][label] for t in dates]
        if label == "contraction" and any(r is None or r.get("incomplete") for r in rows):
            checks["balance_coverage"] = False
            continue
        pooled = _stats(rows, keys)
        annual = {
            year: _stats([r for t, r in zip(dates, rows, strict=True) if t.startswith(year)], keys)
            for year in ("2021", "2022")
        }
        ci = _interval(np.array([r["partial"] for r in rows]))
        checks[label + "_floor"] = pooled["partial"] >= 0.01
        checks[label + "_interval"] = ci[0] > 0
        checks[label + "_annual"] = all(a["partial"] > 0 for a in annual.values())
        groups = {}
        for k in rows[0]["groups"]:
            vals = [r["groups"][k] for r in rows if r["groups"][k] is not None]
            groups[k] = dict(dates=len(vals), partial=float(np.mean(vals)) if vals else None)
        result[label] = dict(overall=pooled, annual=annual, ci95=ci, groups=groups)
        if label == "price":
            checks["annual_returns"] = all(a["returns"]["gap"] < 0 for a in annual.values())
            checks["loss"] = pooled["loss"]["gap"] > 0
            result[label]["within_year"] = _stats(
                [records[t][label] for t in dates if records[t]["exit"][:4] == t[:4]], keys
            )
        else:
            checks["frequency"] = pooled["frequency"]["gap"] > 0
    return dict(**result, checks=checks, passed=all(checks.values()))
