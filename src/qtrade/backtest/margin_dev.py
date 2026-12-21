"""Date-level partial ranks and an avoidance diagnostic, not trading profits."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from qtrade.backtest.turnover_alpha import _labels
from qtrade.strategies.research_volatility import remove_controls

CONTROLS = ("initial", "total", "floating", "ret20", "vol20", "beta120", "amount60", "ret5")


def partial(x: pd.DataFrame, y: pd.Series) -> float:
    if not x.index.equals(y.index) or not x.index.is_unique:
        raise ValueError("Panel order changed")
    controls = x[list(CONTROLS)].rank()
    if x["sh"].nunique() > 1:
        controls["venue"] = x["sh"]
    if len(x) < controls.shape[1] + 5:
        raise ValueError("Too few observations")
    residual = remove_controls(x["score"].rank(), controls)
    label = remove_controls(y.rank(), controls)
    return float(residual.corr(label))


def tail(score: pd.Series, y: pd.Series) -> dict:
    """Fractionally weight all names tied at the worst fifth's boundary."""
    if not score.index.equals(y.index) or len(y) == 0:
        raise ValueError("Unaligned tail inputs")
    mass = len(y) * 0.2
    cutoff = score.nsmallest(int(np.ceil(mass))).iloc[-1]
    lower = score < cutoff
    equal = score == cutoff
    weights = lower.astype(float) + equal * ((mass - lower.sum()) / equal.sum())
    if not np.isclose(weights.sum(), mass):
        raise ValueError("Tail weight mismatch")
    pool = float(y.mean())
    weak = float(weights @ y / mass)
    avoided = float((1 - weights) @ y / (len(y) - mass))
    return dict(pool=pool, weak=weak, spread=weak - pool, avoid=avoided - pool)


def date_metrics(x: pd.DataFrame, y: pd.Series, original: set[str]) -> dict:
    if not x.index.equals(y.index) or not np.isfinite(y).all():
        raise ValueError("Invalid returns")
    masks = dict(
        sh=x.sh == 1,
        sz=x.sh == 0,
        original=x.index.isin(original),
        expansion=~x.index.isin(original),
        without_double_zero=~x["both_zero"],
    )
    sub = {}
    for k, mask in masks.items():
        try:
            value = partial(x.loc[mask], y.loc[mask])
        except ValueError:
            # Very small venue slices may not identify all nuisance controls.
            value = None
        sub[k] = dict(n=int(mask.sum()), partial=value)
    return dict(
        n=len(x),
        partial=partial(x, y),
        ic=float(x.score.rank().corr(y.rank())),
        **tail(x.score, y),
        sub=sub,
    )


def evaluate(
    locked: dict, calendar: list[str], tape: dict, events: list, endings: dict, original: set[str]
) -> dict:
    terms = defaultdict(list)
    for event in events:
        terms[event["code"]].append(event)
    records = {}
    last = ""
    for t in sorted(locked):
        j = calendar.index(t)
        days = calendar[j : j + 7]
        if len(days) != 7 or days[1] < last or days[-1] >= "2023":
            raise ValueError("Invalid or overlapping horizon")
        last = days[-1]
        x = pd.DataFrame(**locked[t])
        try:
            y, flags, rights = _labels(x.index.tolist(), days, tape, terms, endings)
        except ValueError as e:
            if not str(e).startswith("Unknown label"):
                raise
            records[t] = dict(error=str(e))
            continue
        records[t] = dict(
            entry=days[1],
            exit=last,
            flags=flags,
            actions=rights,
            future=y.to_dict(),
            **date_metrics(x, y, original),
        )
    return records


def interval(values: np.ndarray) -> list[float]:
    if len(values) != 48 or not np.isfinite(values).all():
        raise ValueError("Expected 48 valid dates")
    starts = np.random.default_rng(20261217).integers(48, size=(10000, 16))
    idx = (starts[:, :, None] + np.arange(3)) % 48
    draws = values[idx].mean(axis=(1, 2))
    return np.quantile(draws, [0.025, 0.975]).tolist()


def _means(rows: list[dict]) -> dict:
    basic = {
        key: float(np.mean([r[key] for r in rows]))
        for key in ("partial", "ic", "weak", "pool", "spread", "avoid")
    }
    sub = {}
    for k in rows[0]["sub"]:
        vals = [r["sub"][k]["partial"] for r in rows if r["sub"][k]["partial"] is not None]
        sub[k] = dict(dates=len(vals), partial=float(np.mean(vals)) if vals else None)
    return dict(dates=len(rows), positive=sum(r["partial"] > 0 for r in rows), **basic, sub=sub)


def summarize(records: dict, quality: bool) -> dict:
    if len(records) != 48 or any("error" in v for v in records.values()):
        return dict(
            passed=False,
            reason="incomplete labels",
            unknown={d: v["error"] for d, v in records.items() if "error" in v},
        )
    ordered = [records[d] for d in sorted(records)]
    by_year = {
        year: _means([records[d] for d in sorted(records) if d.startswith(year)])
        for year in ("2021", "2022")
    }
    pooled = _means(ordered)
    within = _means([r for d, r in records.items() if d[:4] == r["exit"][:4]])
    ci = interval(np.array([r["partial"] for r in ordered]))
    nz = pooled["sub"]["without_double_zero"]
    checks = dict(
        data=quality,
        annual_ic=all(r["partial"] > 0 for r in by_year.values()),
        floor=pooled["partial"] >= 0.01,
        interval=ci[0] > 0,
        annual_spread=all(r["spread"] < 0 for r in by_year.values()),
        without_double_zero=nz["dates"] == 48 and nz["partial"] > 0,
    )
    return dict(
        passed=all(checks.values()),
        checks=checks,
        annual=by_year,
        pooled=pooled,
        within_year=within,
        ci95=ci,
    )
