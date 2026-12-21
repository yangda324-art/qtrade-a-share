"""Paired historical prediction test for market-conditioned factor weights."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from qtrade.backtest.turnover_alpha import YEARS, _labels, evaluate_scores, paired_interval
from qtrade.strategies.research_regime import FACTORS, STATES, market_state, weights
from qtrade.strategies.research_turnover import characteristics, design, slopes

ARMS = ("base", "conditional")


def stage_panel(
    stage: str,
    caps: dict,
    calendar: list[str],
    tape: dict,
    terms: dict,
    actions: dict,
    endings: dict,
    market: dict,
    *,
    model: dict | None = None,
) -> tuple[dict, dict]:
    training = stage == "train"
    if stage not in ("train", *YEARS) or training != (model is None):
        raise ValueError("Require training before evaluation")
    if calendar != sorted(set(calendar)) or calendar[-1] != "2024-12-31":
        raise ValueError("Unexpected calendar")
    if training:
        dates = sorted(d for d in caps if "2021" <= d < "2023" and d != "2022-12-26")
    else:
        dates = sorted(d for d in caps if d[:4] == stage)
    if len(dates) != (48 if training else 23):
        raise ValueError("Incomplete signal dates")
    plans = {} if training else {k: {} for k in ARMS}
    rows, last_exit = {}, ""
    for d in dates:
        i = calendar.index(d)
        horizon = calendar[i : i + 12]
        if (
            i < 20
            or len(horizon) != 12
            or horizon[1] < last_exit
            or horizon[-1] > ("2022-12-30" if training else stage + "-12-31")
        ):
            raise ValueError("Overlapping or out-of-stage label")
        last_exit = horizon[-1]
        days = calendar[i - 20 : i + 1]
        history = {t: tape[t] for t in days}
        codes = sorted(caps[d])
        raw = pd.DataFrame.from_dict(
            {c: characteristics(c, days, history, actions, caps[d][c]) for c in codes},
            orient="index",
        )
        x = design(raw)
        state = market_state([market[t] for t in days], raw["T"])
        row = dict(entry=horizon[1], exit=last_exit, eligible=len(codes), state=state)
        if model is not None:
            dynamic, clipped = weights(model, state)
            row.update(weights=dynamic, clipped=clipped)
            scores = {
                k: x[FACTORS].dot(pd.Series(w))
                for k, w in zip(ARMS, (model["base"], dynamic), strict=True)
            }
            for k in ARMS:
                plans[k][d] = scores[k].sort_index().nlargest(20).index.tolist()

        # Outcomes cannot change the state, rankings or eligibility.
        y, flags, rights = _labels(codes, horizon, tape, terms, endings)
        row.update(flags=flags, actions=rights)
        if training:
            row["beta"] = slopes(x, y)["base"]
        else:
            row["pool"] = float(y.mean())
            for k in ARMS:
                row[k] = evaluate_scores(scores[k], y)
                if row[k]["target"] != plans[k][d]:
                    raise ValueError("Targets changed during scoring")
            row["overlap"] = len(set(plans["base"][d]).intersection(plans["conditional"][d]))
        rows[d] = row
    for plan in plans.values():
        plan[calendar[calendar.index(last_exit) - 1]] = []
    return rows, plans


def _describe(rows: list[dict]) -> dict:
    if not rows:
        return dict(n=0)
    stats = dict(
        n=len(rows),
        observations=sum(r["eligible"] for r in rows),
        pool=float(np.mean([r["pool"] for r in rows])),
        overlap=float(np.mean([r["overlap"] for r in rows])),
        clipped=dict(Counter(k for r in rows for k in r["clipped"])),
    )
    for k in ARMS:
        stats[k] = {
            f: float(np.mean([r[k][f] for r in rows])) for f in ("ic", "top", "lift", "spread")
        }
        stats[k]["groups"] = np.mean([r[k]["quintiles"] for r in rows], axis=0).tolist()
    for f in ("ic", "top"):
        diff = [r["conditional"][f] - r["base"][f] for r in rows]
        stats["delta_" + f] = float(np.mean(diff))
        stats["wins_" + f] = sum(v > 0 for v in diff)
    return stats


def diagnostics(records: dict, model: dict) -> dict:
    annual = {}
    all_rows = []
    for y in YEARS:
        if len(records[y]) != 23 or any(d[:4] != y for d in records[y]):
            raise ValueError("Require 23 paired periods per year")
        rows = [records[y][d] for d in sorted(records[y])]
        annual[y] = _describe(rows)
        all_rows.extend(rows)
    pooled = _describe(all_rows)
    intervals = {}
    for f in ("ic", "top"):
        delta = [r["conditional"][f] - r["base"][f] for r in all_rows]
        intervals[f] = paired_interval(delta[:23], delta[23:])
    splits = {}
    for k in STATES:
        buckets = {"upper": [], "lower": []}
        for r in all_rows:
            v = r["state"][k]
            high = v >= 0 if k == "G" else v > model["mean"][k]
            buckets["upper" if high else "lower"].append(r)
        splits[k] = {side: _describe(group) for side, group in buckets.items()}
    checks = dict(
        size=intervals["ic"]["mean"] >= 0.005,
        precision=intervals["ic"]["ci95"][0] > 0,
        both_years=all(a["conditional"]["ic"] > 0 and a["delta_ic"] > 0 for a in annual.values()),
        beats_base=pooled["delta_top"] > 0,
        beats_pool=pooled["conditional"]["lift"] > 0,
    )
    return dict(
        annual=annual,
        pooled=pooled,
        intervals=intervals,
        splits=splits,
        checks=checks,
        prediction_pass=all(checks.values()),
    )
