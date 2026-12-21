"""Historical cross-sectional volatility study. No fitted portfolio weights."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import pandas as pd

from qtrade.backtest.swing_study import verify
from qtrade.backtest.turnover_alpha import YEARS, _labels, evaluate_scores
from qtrade.strategies.research_volatility import (
    ARMS,
    FACTORS,
    SIZE,
    cross_section,
    remove_controls,
)


def prediction(scores: pd.DataFrame, ranks: pd.DataFrame, future: pd.Series) -> dict:
    """Separate the IC of a tradable sort from partial rank correlation."""
    y = future.loc[ranks.index].rank()
    result = {k: evaluate_scores(scores[k], future) for k in ARMS}
    sizes = ranks[list(SIZE)]
    y_size = remove_controls(y, sizes)
    for k in FACTORS:
        x = scores["unique_" + k]
        y_unique = remove_controls(y, ranks.drop(columns=k))
        result[k].update(
            size_ic=float(remove_controls(ranks[k], sizes).corr(y_size)),
            partial=float(x.corr(y_unique)),
            retained=float(x.var() / ranks[k].var()),
        )
    result["pairs"] = {
        a + "_" + b: dict(
            correlation=float(ranks[a].corr(ranks[b])),
            overlap=len(set(result[a]["target"]).intersection(result[b]["target"])),
        )
        for a, b in combinations(FACTORS, 2)
    }
    return result


def factor_panel(
    snapshots: dict, tape: dict, events: list, endings: dict, calendar: list, market: dict
) -> tuple[dict, dict]:
    if (
        calendar != sorted(set(calendar))
        or calendar[-1] != "2024-12-31"
        or list(market) != calendar
    ):
        raise ValueError("Unexpected market calendar")
    actions = verify(events, calendar)
    terms = defaultdict(list)
    for event in events:
        terms[event["code"]].append(event)
    records = {k: {} for k in ("dev", *YEARS)}
    plans = {y: {k: {} for k in ARMS} for y in YEARS}
    last_exit = ""
    for d in sorted(snapshots):
        if d == "2022-12-26":
            continue
        i = calendar.index(d)
        dates = calendar[i : i + 12]
        stage = "dev" if d < "2023" else d[:4]
        if i < 240 or len(dates) != 12 or dates[1] < last_exit:
            raise ValueError("Incomplete or overlapping signal windows")
        if dates[-1] > ("2022-12-30" if stage == "dev" else stage + "-12-31"):
            raise ValueError("Cross-stage label")
        history = calendar[i - 60 : i + 1]
        scores, ranks = cross_section(
            history, {t: tape[t] for t in history}, market, actions, snapshots[d]
        )
        fixed = {k: scores[k].nlargest(20, keep="first").index.tolist() for k in ARMS}
        if stage in YEARS:
            for k in ARMS:
                plans[stage][k][d] = fixed[k]
        future, flags, count = _labels(scores.index.tolist(), dates, tape, terms, endings)
        stats = prediction(scores, ranks, future)
        if any(stats[k]["target"] != fixed[k] for k in ARMS):
            raise ValueError("Changed selection after labels")
        last_exit = dates[-1]
        records[stage][d] = dict(
            entry=dates[1],
            exit=last_exit,
            eligible=len(scores),
            flags=flags,
            actions=count,
            **stats,
        )
    if [len(r) for r in records.values()] != [48, 23, 23]:
        raise ValueError("Unexpected stage size")
    for models in plans.values():
        for schedule in models.values():
            schedule[calendar[calendar.index(max(schedule)) + 10]] = []
    return records, plans


def block_test(samples: np.ndarray) -> dict:
    """Fixed annual weights and the same circular date draws for all three tests."""
    if samples.shape != (2, 23) or not np.isfinite(samples).all():
        raise ValueError("Expected two complete years of date-level partial IC")
    rng = np.random.default_rng(20261217)
    means = np.zeros(5000)
    for year in samples:
        starts = rng.integers(0, 23, size=(5000, 8))
        indices = ((starts[..., None] + np.arange(3)) % 23).reshape(5000, 24)[:, :23]
        means += year[indices].mean(axis=1) / 2
    tail = 0.05 / (2 * len(FACTORS))
    interval = np.quantile(means, [tail, 1 - tail]).tolist()
    passed = min(samples.mean(axis=1)) > 0 and samples.mean() >= 0.005 and interval[0] > 0
    return dict(mean=float(samples.mean()), interval=interval, passed=bool(passed))


def diagnostics(records: dict) -> dict:
    stats = {}
    for stage, dates in records.items():
        rows = list(dates.values())
        info = dict(
            periods=len(rows),
            observations=sum(r["eligible"] for r in rows),
            flags=dict(sum((Counter(r["flags"]) for r in rows), Counter())),
            actions=sum(r["actions"] for r in rows),
            pairs={
                key: {
                    f: float(np.mean([r["pairs"][key][f] for r in rows]))
                    for f in ("correlation", "overlap")
                }
                for key in rows[0]["pairs"]
            },
        )
        for k in ARMS:
            fields = ("ic", "top", "lift", "spread")
            if k in FACTORS:
                fields += ("size_ic", "partial", "retained")
            info[k] = {f: float(np.mean([r[k][f] for r in rows])) for f in fields}
            info[k]["groups"] = np.mean([r[k]["quintiles"] for r in rows], axis=0).tolist()
        stats[stage] = info
    stats["independent"] = {
        k: block_test(np.array([[r[k]["partial"] for r in records[y].values()] for y in YEARS]))
        for k in FACTORS
    }
    return stats


def verdict(stats: dict, accounts: dict) -> dict:
    profitable = {}
    for arm in ARMS:
        profitable[arm] = all(
            "invalid" not in a and a["reverse_matched"] and a["net"] > 0
            for a in (accounts[y][arm] for y in YEARS)
        )
    result = {}
    for k in FACTORS:
        arm = "unique_" + k
        passes = stats["independent"][k]["passed"]
        lift = all(stats[y][arm]["lift"] > 0 for y in YEARS)
        result[k] = dict(
            predictive=passes,
            raw_profit=profitable[k],
            unique_profit=profitable[arm],
            unique_lift=lift,
            keep=passes and lift and profitable[arm],
        )
    return result
