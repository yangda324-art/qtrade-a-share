"""Fixed interaction test on non-overlapping historical five-session outcomes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.backtest.leverage_crowding import _interval
from qtrade.strategies.research_crowding_shock import ADJUST
from qtrade.strategies.research_volatility import remove_controls

CELLS = ("base", "shock_only", "crowd_only", "both")


def groups(x: pd.DataFrame) -> pd.Series:
    return 2 * x.high + x.hit


def coverage(x: pd.DataFrame) -> dict:
    sizes = groups(x).value_counts().reindex(range(4), fill_value=0)
    sh = int(x.sh.sum())
    return dict(
        n=len(x),
        sh=sh,
        sz=len(x) - sh,
        cells=dict(zip(CELLS, sizes.tolist(), strict=True)),
        severe=int(((x.high == 1) & (x.shock >= 2)).sum()),
        thick=bool(sizes.min() >= 5),
        ok=bool(sizes.min() > 0 and len(x) >= 60 and min(sh, len(x) - sh) >= 10),
    )


def sufficient(counts: list[dict]) -> bool:
    return (
        len(counts) == 48
        and all(r["ok"] for r in counts)
        and sum(r["thick"] for r in counts) >= 40
        and sum(r["n"] for r in counts) == 3955
    )


def _aligned(x: pd.DataFrame, y: pd.Series) -> None:
    if not x.index.is_unique or not x.index.equals(y.index) or not np.isfinite(y).all():
        raise ValueError("Missing or misaligned observations")


def partial(x: pd.DataFrame, y: pd.Series) -> float:
    _aligned(x, y)
    controls = x[ADJUST]
    controls = controls.loc[:, controls.nunique() > 1].rank()
    if len(x) < controls.shape[1] + 5:
        raise ValueError("Too few stocks for controls")
    a = remove_controls(x.interaction.rank(), controls)
    b = remove_controls(y.rank(), controls)
    return float(a.corr(b))


def contrast(x: pd.DataFrame, y: pd.Series) -> dict:
    _aligned(x, y)
    means = y.groupby(groups(x)).mean().reindex(range(4))
    if means.isna().any():
        raise ValueError("Empty cell")
    base, shock, crowd, both = means.tolist()
    return dict(zip(CELLS, means.tolist(), strict=True), gap=(both - crowd) - (shock - base))


def period(x: pd.DataFrame, y: pd.Series, later: dict | None, extra: set[str]) -> dict:
    _aligned(x, y)
    row = dict(
        **coverage(x),
        partial=partial(x, -y),
        raw=float(x.interaction.rank().corr((-y).rank())),
        returns=contrast(x, y),
        loss=contrast(x, (y <= -0.05).astype(float)),
    )
    sub = {}
    for k, mask in {
        "original": ~x.index.isin(extra),
        "expansion": x.index.isin(extra),
        "sh": x.sh == 1,
        "sz": x.sh == 0,
    }.items():
        try:
            sub[k] = partial(x.loc[mask], -y.loc[mask])
        except ValueError:
            sub[k] = None
    row["sub"] = sub
    row["debt"] = None
    if later is not None:
        z = x.loc[x.index.isin(later)]
        m = pd.Series(later, dtype=float).reindex(z.index)
        if (m < 0).any():
            raise ValueError("Invalid later balance")
        contraction = 1 - m / z.debt
        row["debt"] = dict(
            n=len(z),
            partial=partial(z, contraction),
            change=contrast(z, contraction),
            frequency=contrast(z, (contraction > 0).astype(float)),
        )
    return row


def _means(rows: list[dict], keys: tuple[str, ...]) -> dict:
    out = dict(
        dates=len(rows),
        n=sum(r["n"] for r in rows),
        positive=sum(r["partial"] > 0 for r in rows),
        partial=float(np.mean([r["partial"] for r in rows])),
    )
    for k in keys:
        out[k] = {c: float(np.mean([r[k][c] for r in rows])) for c in (*CELLS, "gap")}
    return out


def summarize(records: dict) -> dict:
    dates = sorted(records)
    rows = [records[d] for d in dates]
    if not sufficient(rows):
        raise ValueError("Insufficient observations")
    keys = ("returns", "loss")
    overall = _means(rows, keys)
    annual = {
        year: _means([records[t] for t in dates if t.startswith(year)], keys)
        for year in ("2021", "2022")
    }
    intervals = {k: _interval(np.array([r[k]["gap"] for r in rows])) for k in keys}
    intervals["partial"] = _interval(np.array([r["partial"] for r in rows]))
    checks = dict(
        floor=overall["partial"] >= 0.01,
        interval=intervals["partial"][0] > 0,
        annual_ic=all(r["partial"] > 0 for r in annual.values()),
        annual_spread=all(r["returns"]["gap"] < 0 for r in annual.values()),
        downside=overall["loss"]["gap"] > 0,
    )
    sub = {}
    for k in rows[0]["sub"]:
        vals = [r["sub"][k] for r in rows if r["sub"][k] is not None]
        sub[k] = dict(dates=len(vals), partial=float(np.mean(vals)) if vals else None)
    debt = [r["debt"] for r in rows if r["debt"] is not None]
    if len(debt) != 47 or rows[-1]["debt"] is not None:
        raise ValueError("Incomplete auxiliary series")
    return dict(
        passed=all(checks.values()),
        checks=checks,
        overall=overall,
        raw=float(np.mean([r["raw"] for r in rows])),
        annual=annual,
        ci95=intervals,
        sub=sub,
        thick=_means([r for r in rows if r["thick"]], keys),
        contraction=_means(debt, ("change", "frequency")),
    )
