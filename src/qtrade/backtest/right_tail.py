"""Count large moves in frozen peak-volume picks without fitting or replacing names."""

from __future__ import annotations

from collections import Counter
from math import isfinite
from statistics import mean

import numpy as np
import pandas as pd

from qtrade.backtest.turnover_alpha import YEARS
from qtrade.backtest.volatility_alpha import FACTORS, block_test
from qtrade.strategies.research_peak_volume import ARMS, COLS, forecasts

EXCLUDED = "sh.603536"
CONTROLS = ("base", "add", "pool")
GROUPS = (*ARMS, "pool")
EVENTS = ("large", "relative", "extreme")


def event_counts(picks: dict, returns: pd.Series) -> dict:
    """Eligibility of an existing pick is decided before evaluating its outcome."""
    if not returns.index.is_unique or not np.isfinite(returns).all() or len(returns) < 21:
        raise ValueError("Invalid label set")
    if any(
        len(picks[k]) != 20 or len(set(picks[k])) != 20 or not set(picks[k]) <= set(returns.index)
        for k in ARMS
    ):
        raise ValueError("Expected 20 distinct eligible names")
    y = returns.drop(index=EXCLUDED, errors="ignore")
    members = {k: set(picks[k]) - {EXCLUDED} for k in ARMS}
    members["pool"] = set(y.index)
    big = set(y.index[y >= 0.10])
    rank = y.rank(method="average", ascending=False)
    relative = big & set(y.index[rank <= len(y) // 20])
    extreme = set(y.index[y >= 0.20])
    data = {
        "size": {k: len(names) for k, names in members.items()},
        "large_returns": {c: float(y[c]) for c in sorted(big)},
    }
    for key, hit in zip(EVENTS, (big, relative, extreme), strict=True):
        data[key] = {k: sorted(names & hit) for k, names in members.items()}
    return data


def evaluate(records: dict, plans: dict, beta: dict) -> dict:
    """Verify original top-20 rankings before excluding the case that prompted this study."""
    if set(beta) != set(COLS) or not all(isfinite(v) for v in beta.values()):
        raise ValueError("Invalid frozen coefficients")
    if set(records) != set(YEARS) or set(plans) != set(YEARS):
        raise ValueError("Unexpected review years")
    last_exit = ""
    result = {}
    for year in YEARS:
        if len(records[year]) != 23:
            raise ValueError("Incomplete signal year")
        for d, row in sorted(records[year].items()):
            if not (
                year + "-01-01" <= d < row["entry"] < row["exit"] <= year + "-12-31"
                and last_exit <= row["entry"]
            ):
                raise ValueError("Overlapping or unbounded labels")
            last_exit = row["exit"]
            x = pd.DataFrame(row["features"], index=row["codes"], columns=COLS)
            if (
                not x.index.is_unique
                or len(x) != row["eligible"]
                or not np.isfinite(x.values).all()
            ):
                raise ValueError("Invalid feature panel")
            pred = forecasts(x, beta)
            picks = {k: pred[k].sort_index().nlargest(20).index.tolist() for k in ARMS}
            if any(picks[k] != plans[year][k][d] or picks[k] != row[k]["target"] for k in ARMS):
                raise ValueError("Archived forecast mismatch")
            y = pd.Series(row["future"], index=x.index, dtype=float)
            result[d] = dict(entry=row["entry"], exit=row["exit"], **event_counts(picks, y))
    return result


def _rate(row: dict, k: str, event: str) -> float:
    return len(row[event][k]) / row["size"][k]


def _summary(rows: dict, event: str) -> dict:
    out = {}
    for k in GROUPS:
        hits = [r[event][k] for r in rows.values()]
        codes = Counter(c for entries in hits for c in entries)
        out[k] = dict(
            slots=sum(r["size"][k] for r in rows.values()),
            hits=codes.total(),
            names=len(codes),
            dates=sum(bool(h) for h in hits),
            rate=mean(_rate(r, k, event) for r in rows.values()),
        )
    for k in ARMS:
        n = out["pool"]["hits"]
        out[k]["recall"] = out[k]["hits"] / n if n else None
    return out


def _contrast(rows: dict, k: str) -> dict:
    diff = np.array(
        [
            [
                _rate(r, "interaction", "large") - _rate(r, k, "large")
                for d, r in sorted(rows.items())
                if d[:4] == year
            ]
            for year in YEARS
        ]
    )
    test = block_test(diff)
    # Retain equal annual weights even when a date is left out.
    loo = (
        (diff.sum(axis=1, keepdims=True) - diff) / (diff.shape[1] - 1)
        + diff.mean(axis=1, keepdims=True)[::-1]
    ) / 2
    return dict(
        **test,
        annual=diff.mean(axis=1).tolist(),
        leave_one_out=[float(loo.min()), float(loo.max())],
    )


def _attribution(rows: dict) -> dict:
    changes = {k: dict(added=0, lost=0, shared=0) for k in ("base", "add")}
    exclusive = []
    for d, r in rows.items():
        c = set(r["large"]["interaction"])
        for k, counts in changes.items():
            control = set(r["large"][k])
            counts["added"] += len(c - control)
            counts["lost"] += len(control - c)
            counts["shared"] += len(c & control)
        for code in sorted(c.difference(r["large"]["base"], r["large"]["add"])):
            exclusive.append(dict(signal=d, code=code, gross=r["large_returns"][code]))
    exclusive.sort(key=lambda v: (-v["gross"], v["signal"], v["code"]))
    days = Counter(x["signal"] for x in exclusive)
    names = Counter(x["code"] for x in exclusive)
    return dict(
        changes=changes,
        exclusive=exclusive,
        names=len(names),
        dates=len(days),
        peak_dates=days.most_common(),
        peak_codes=names.most_common(),
    )


def diagnostics(rows: dict) -> dict:
    if len(CONTROLS) != len(FACTORS) or len(rows) != 46:
        raise ValueError("Three contrasts on 46 review dates required")
    by_year = {y: {d: r for d, r in rows.items() if d[:4] == y} for y in YEARS}
    if any(len(group) != 23 for group in by_year.values()):
        raise ValueError("Incomplete date pairs")
    summary = {
        s: {e: _summary(group, e) for e in EVENTS}
        for s, group in (by_year | {"pooled": rows}).items()
    }
    tests = {k: _contrast(rows, k) for k in CONTROLS}
    return dict(
        summary=summary,
        attribution=_attribution(rows),
        tests=tests,
        consider_classifier=all(t["passed"] for t in tests.values()),
    )
