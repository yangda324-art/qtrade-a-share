"""Development diagnostics, not executable trades or backtests."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from qtrade.backtest.margin_dev import interval
from qtrade.backtest.turnover_alpha import _labels
from qtrade.strategies.research_volatility import remove_controls

CONTROLS = [
    "total",
    "floating",
    "ret20",
    "vol20",
    "beta120",
    "amount60",
    "signal_return",
    "ret5",
    "delta",
    "b0",
    "b1",
    "amount_change",
    "rise",
    "dip",
]


def support(x: pd.DataFrame) -> dict:
    n = len(x)
    sh = int(x.sh.sum())
    event = int((x.score > 0).sum())
    other = int(((x.ret5 < 0) & (x.delta <= 0)).sum())
    more = int(((x.score > 0) & (x.buy1 > x.buy0)).sum())
    return dict(
        n=n,
        sh=sh,
        sz=n - sh,
        event=event,
        other=other,
        more=more,
        thick=min(event, other) >= 5,
        ok=n >= 60 and min(sh, n - sh) >= 10 and min(event, other) > 0,
    )


def sufficient(counts: dict) -> bool:
    return (
        len(counts) == 48
        and all(v["ok"] for v in counts.values())
        and sum(v["thick"] for v in counts.values()) >= 40
    )


def partial(x: pd.DataFrame, y: pd.Series) -> float:
    if not x.index.equals(y.index) or not np.isfinite(y).all():
        raise ValueError("Misaligned or incomplete labels")
    controls = x[CONTROLS].rank()
    if x.sh.nunique() > 1:
        controls["venue"] = x.sh
    if len(x) < controls.shape[1] + 5:
        raise ValueError("Too few independent rows")
    f = remove_controls(x.score.rank(), controls)
    g = remove_controls(y.rank(), controls)
    return float(f.corr(g))


def contrasts(x: pd.DataFrame, y: pd.Series) -> dict:
    if not x.index.equals(y.index) or not np.isfinite(y).all():
        raise ValueError("Label mismatch")
    event = x.score > 0
    other = (x.ret5 < 0) & (x.delta <= 0)
    more = event & (x.buy1 > x.buy0)
    if not event.any() or not other.any():
        raise ValueError("Missing comparison arm")
    base = float(y[other].mean())
    return dict(
        event_mean=float(y[event].mean()),
        other_mean=base,
        spread=float(y[event].mean()) - base,
        more_spread=float(y[more].mean()) - base if more.any() else None,
    )


def evaluate(
    locked: dict, days: list[str], tape: dict, events: list, endings: dict, original: set[str]
) -> dict:
    terms = defaultdict(list)
    for event in events:
        terms[event["code"]].append(event)
    rows = {}
    last = ""
    for t in sorted(locked):
        i = days.index(t)
        h = days[i : i + 7]
        if len(h) != 7 or h[1] <= last or h[-1] >= "2023":
            raise ValueError("Overlapping or late outcomes")
        last = h[-1]
        x = pd.DataFrame(**locked[t])
        y, flags, rights = _labels(x.index.tolist(), h, tape, terms, endings)
        sub = {}
        for name, mask in {
            "sh": x.sh == 1,
            "sz": x.sh == 0,
            "original": x.index.isin(original),
            "expansion": ~x.index.isin(original),
        }.items():
            try:
                sub[name] = partial(x.loc[mask], y.loc[mask])
            except ValueError:
                # Small groups can have no divergence or a singular control matrix.
                sub[name] = None
        rows[t] = dict(
            entry=h[1],
            exit=h[-1],
            flags=flags,
            actions=rights,
            labels=y.to_dict(),
            partial=partial(x, y),
            ic=float(x.score.rank().corr(y.rank())),
            sub=sub,
            **support(x),
            **contrasts(x, y),
        )
    return rows


def _average(rows: list[dict]) -> dict:
    stats = {
        k: float(np.mean([r[k] for r in rows]))
        for k in ("ic", "partial", "event_mean", "other_mean", "spread")
    }
    more = [r["more_spread"] for r in rows if r["more_spread"] is not None]
    return dict(
        dates=len(rows),
        positive=sum(r["partial"] > 0 for r in rows),
        wins=sum(r["spread"] > 0 for r in rows),
        more_dates=len(more),
        more_spread=float(np.mean(more)) if more else None,
        **stats,
    )


def summarize(records: dict) -> dict:
    if not sufficient(records):
        raise ValueError("Insufficient coverage")
    rows = [records[t] for t in sorted(records)]
    overall = _average(rows)
    ci = interval(np.array([r["partial"] for r in rows]))
    annual = {
        year: _average([r for t, r in records.items() if t.startswith(year)])
        for year in ("2021", "2022")
    }
    checks = dict(
        floor=overall["partial"] >= 0.01,
        interval=ci[0] > 0,
        annual_ic=all(v["partial"] > 0 for v in annual.values()),
        annual_spread=all(v["spread"] > 0 for v in annual.values()),
    )
    groups = {}
    for k in rows[0]["sub"]:
        values = [r["sub"][k] for r in rows if r["sub"][k] is not None]
        groups[k] = dict(dates=len(values), partial=float(np.mean(values)) if values else None)
    return dict(
        passed=all(checks.values()),
        checks=checks,
        overall=overall,
        annual=annual,
        ci95=ci,
        groups=groups,
        thick=_average([r for r in rows if r["thick"]]),
        within_year=_average([r for t, r in records.items() if t[:4] == r["exit"][:4]]),
    )
