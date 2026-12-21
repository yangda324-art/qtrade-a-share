"""A-share daily signal diagnostics. No account is implied by a top-20 gross label."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from qtrade.backtest.monthly_selection import rank_ic
from qtrade.backtest.swing_study import verify
from qtrade.backtest.turnover_alpha import YEARS, _labels, evaluate_scores
from qtrade.backtest.volatility_alpha import FACTORS as PRIOR_TESTS
from qtrade.backtest.volatility_alpha import block_test
from qtrade.strategies.research_signal_alpha import FACTORS, cross_section
from qtrade.strategies.research_volatility import remove_controls


def factor_panel(
    caps: dict, tape: dict, events: list, endings: dict, calendar: list[str], market: dict
) -> tuple[dict, dict]:
    if (
        calendar != sorted(set(calendar))
        or calendar[-1] != "2024-12-31"
        or list(market) != calendar
        or "2022-12-26" not in caps
    ):
        raise ValueError("Unexpected market calendar or signal dates")
    actions = verify(events, calendar)
    terms = defaultdict(list)
    for event in events:
        terms[event["code"]].append(event)
    records = {k: {} for k in ("dev", *YEARS)}
    plans = {y: {k: {} for k in FACTORS} for y in YEARS}
    last_exit = ""
    for d in sorted(caps):
        if d == "2022-12-26":
            continue
        i = calendar.index(d)
        h = calendar[i : i + 12]
        stage = "dev" if d < "2023" else d[:4]
        if (
            i < 240
            or len(h) != 12
            or h[1] < last_exit
            or h[-1] > ("2022-12-30" if stage == "dev" else stage + "-12-31")
        ):
            raise ValueError("Invalid or overlapping label dates")
        last_exit = h[-1]
        days = calendar[i - 240 : i + 1]
        raw, controls, scores = cross_section(
            days, {t: tape[t] for t in days}, market, actions, caps[d]
        )
        codes = scores.index.tolist()
        targets = {k: scores[k].sort_index().nlargest(20).index.tolist() for k in FACTORS}
        if stage in YEARS:
            for k in FACTORS:
                plans[stage][k][d] = targets[k]
        future, flags, n = _labels(codes, h, tape, terms, endings)
        y = remove_controls(future.rank(), controls)
        row = dict(
            entry=h[1],
            exit=last_exit,
            eligible=len(codes),
            flags=flags,
            actions=n,
            pool=float(future.mean()),
            codes=codes,
            future=future.tolist(),
            y=y.tolist(),
        )
        for k in FACTORS:
            metrics = evaluate_scores(scores[k], future)
            direct = rank_ic(raw[k].tolist(), future.tolist())
            if metrics["target"] != targets[k] or direct is None:
                raise ValueError("Undefined IC or changed selection")
            row[k] = dict(
                **metrics,
                raw_ic=direct,
                partial=float(scores[k].corr(y)),
                raw=raw[k].tolist(),
                scores=scores[k].tolist(),
            )
        records[stage][d] = row
    if [len(r) for r in records.values()] != [48, 23, 23]:
        raise ValueError("Incomplete historical stages")
    for arms in plans.values():
        for plan in arms.values():
            plan[calendar[calendar.index(max(plan)) + 10]] = []
    return records, plans


def _summary(rows: list[dict]) -> dict:
    result = dict(
        periods=len(rows),
        observations=sum(row["eligible"] for row in rows),
        pool=float(np.mean([row["pool"] for row in rows])),
    )
    for k in FACTORS:
        result[k] = {
            f: float(np.mean([row[k][f] for row in rows]))
            for f in ("raw_ic", "partial", "ic", "top", "lift", "spread")
        }
        result[k]["groups"] = np.mean([row[k]["quintiles"] for row in rows], axis=0).tolist()
        result[k]["wins"] = sum(row[k]["lift"] > 0 for row in rows)
    return result


def diagnostics(records: dict) -> dict:
    # The historical block test adjusts the tails for exactly three candidates.
    if len(FACTORS) != len(PRIOR_TESTS) or len(records["dev"]) != 48:
        raise ValueError("Unexpected hypothesis count or training size")
    review = [[records[y][d] for d in sorted(records[y])] for y in YEARS]
    stats = dict(
        dev=_summary(list(records["dev"].values())), pooled=_summary(review[0] + review[1])
    )
    stats.update({y: _summary(rows) for y, rows in zip(YEARS, review, strict=True)})
    gates = {}
    for k in FACTORS:
        test = block_test(np.array([[r[k]["partial"] for r in rows] for rows in review]))
        checks = dict(
            dev=stats["dev"][k]["partial"] > 0,
            independent=test["passed"],
            ranking=all(stats[y][k]["ic"] > 0 for y in YEARS),
            top=stats["pooled"][k]["lift"] > 0,
        )
        gates[k] = dict(test=test, checks=checks, passed=all(checks.values()))
    return dict(stages=stats, gates=gates)


def admitted_plans(stats: dict, plans: dict) -> dict:
    names = [k for k in FACTORS if stats["gates"][k]["passed"]]
    if not names:
        return {}
    return {y: {k: plans[y][k] for k in names} for y in YEARS}
