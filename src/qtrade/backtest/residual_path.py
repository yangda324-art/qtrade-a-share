"""Date-paired IC, economic labels, and historical acceptance for the path study."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from qtrade.backtest.swing_study import interval, verify
from qtrade.backtest.turnover_alpha import YEARS, _groups, _labels, evaluate_scores
from qtrade.strategies.research_residual_path import ARMS, cross_section

COMPARISONS = (("raw", "residual"), ("residual", "quality"))


def factor_panel(
    snapshots: dict,
    tape: dict,
    events: list,
    endings: dict,
    calendar: list,
    market: dict,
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
        i = calendar.index(d)
        dates = calendar[i : i + 12]
        if i < 240 or len(dates) != 12 or dates[1] < last_exit:
            raise ValueError("Overlapping or incomplete dates")
        stage = "dev" if d < "2023" else d[:4]
        if d == "2022-12-26":
            continue
        if dates[-1] > ("2022-12-30" if stage == "dev" else stage + "-12-31"):
            raise ValueError("Label leaked across stages")
        history = calendar[i - 240 : i + 1]
        x, q = cross_section(history, {t: tape[t] for t in history}, market, actions, snapshots[d])
        strongest = _groups(x["residual"], 5)[-1]
        lo, _, hi = _groups(q.loc[strongest], 3)
        if stage in YEARS:
            for k in ARMS:
                plans[stage][k][d] = x[k].nlargest(20, keep="first").index.tolist()
        y, flags, count = _labels(x.index.tolist(), dates, tape, terms, endings)
        result = {k: evaluate_scores(x[k], y) for k in ARMS}
        if stage in YEARS and any(result[k]["target"] != plans[stage][k][d] for k in ARMS):
            raise ValueError("Changed after labels")
        records[stage][d] = dict(
            entry=dates[1],
            exit=dates[-1],
            eligible=len(x),
            flags=flags,
            actions=count,
            path_gap=float(y.loc[hi].mean() - y.loc[lo].mean()),
            **result,
        )
        last_exit = dates[-1]
    if [len(r) for r in records.values()] != [48, 23, 23]:
        raise ValueError("Unexpected historical sample")
    for arms in plans.values():
        for schedule in arms.values():
            schedule[calendar[calendar.index(max(schedule)) + 10]] = []
    return records, plans


def paired_delta(samples: list[list[float]]) -> dict:
    """Two prespecified tests: within-year circular blocks, Bonferroni 97.5% CI."""
    if len(samples) != 2 or any(len(data) != 23 or not np.isfinite(data).all() for data in samples):
        raise ValueError("Incomplete date pairs")
    rng = np.random.default_rng(20261217)
    means = np.zeros(5000)
    for data in samples:
        start = rng.integers(0, 23, size=(5000, 8))
        idx = ((start[..., None] + np.arange(3)) % 23).reshape(5000, 24)[:, :23]
        means += np.asarray(data)[idx].mean(axis=1) / 2
    return dict(mean=float(np.mean(samples)), ci975=np.quantile(means, [0.0125, 0.9875]).tolist())


def diagnostics(records: dict) -> dict:
    stats = {}
    for stage, rows in records.items():
        values = list(rows.values())
        summary = {
            k: {
                "ic": interval([r[k]["ic"] for r in values], 3),
                "lift": interval([r[k]["lift"] for r in values], 3),
                "groups": np.mean([r[k]["quintiles"] for r in values], axis=0).tolist(),
                "spread": interval([r[k]["spread"] for r in values], 3),
            }
            for k in ARMS
        }
        summary.update(
            n=len(rows),
            observations=sum(r["eligible"] for r in values),
            flags=dict(sum((Counter(r["flags"]) for r in values), Counter())),
            actions=sum(r["actions"] for r in values),
            path_gap=interval([r["path_gap"] for r in values], 3),
        )
        stats[stage] = summary
    for old, new in COMPARISONS:
        pairs = [[r[new]["ic"] - r[old]["ic"] for r in records[y].values()] for y in YEARS]
        delta = paired_delta(pairs)
        delta["wins"] = sum(d > 0 for p in pairs for d in p)
        delta["passed"] = (
            delta["mean"] >= 0.005
            and delta["ci975"][0] > 0
            and all(
                stats[y][new]["ic"]["mean"] > max(0, stats[y][old]["ic"]["mean"]) for y in YEARS
            )
        )
        stats["delta_" + new] = delta
    return stats


def verdict(stats: dict, accounts: dict) -> dict:
    result = {}
    for old, new in COMPARISONS:
        checks = {}
        for year in YEARS:
            a, b = accounts[year][old], accounts[year][new]
            ok = all("invalid" not in obj and obj["reverse_matched"] for obj in (a, b))
            checks[year] = dict(
                settled=ok,
                profit=ok and b["net"] > max(0, a["net"]),
                drawdown=ok and b["drawdown"] <= a["drawdown"],
                sharpe=ok
                and b["sharpe"] is not None
                and a["sharpe"] is not None
                and b["sharpe"] >= a["sharpe"],
            )
        prediction = stats["delta_" + new]["passed"]
        economic = all(all(v.values()) for v in checks.values())
        result[new] = dict(
            checks=checks, predictive=prediction, economic=economic, keep=prediction and economic
        )
    return result
