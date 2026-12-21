"""Cost quality gate precedes all forward-return access."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.backtest.salience import diagnostics, evaluate
from qtrade.backtest.swing_study import verify
from qtrade.backtest.turnover_alpha import YEARS
from qtrade.strategies.research_cost_overhang import estimate, independent


def quality(frame: pd.DataFrame) -> dict:
    ok = frame.loc[frame.mass >= 0.8]
    counts = dict(total=len(frame), usable=len(ok), coverage=len(ok) / len(frame))
    ranks = ok[["cgo", "close_cgo", "anchor_cgo"]].rank()
    if len(ok) < 2 or (ranks.nunique() < 2).any():
        return dict(**counts, close_corr=None, anchor_corr=None)
    return dict(
        **counts,
        close_corr=float(ranks.cgo.corr(ranks.close_cgo)),
        anchor_corr=float(ranks.cgo.corr(ranks.anchor_cgo)),
    )


def audit_stage(rows: dict) -> dict:
    total = sum(r["total"] for r in rows.values())
    usable = sum(r["usable"] for r in rows.values())
    worst = min(rows, key=lambda d: rows[d]["coverage"])
    minimum = min(r["usable"] for r in rows.values())
    coverage = usable / total
    checks = dict(
        coverage=coverage >= 0.7, every_date=rows[worst]["coverage"] >= 0.6 and minimum >= 100
    )
    corr = {}
    for k in ("close_corr", "anchor_corr"):
        values = [r[k] for r in rows.values()]
        corr[k] = None if None in values else float(np.mean(values))
        checks[k] = corr[k] is not None and corr[k] >= 0.95
    return dict(
        total=total,
        usable=usable,
        coverage=coverage,
        worst=worst,
        minimum_coverage=rows[worst]["coverage"],
        minimum=minimum,
        **corr,
        checks=checks,
        passed=all(checks.values()),
    )


def readiness(
    caps: dict, tape: dict, events: list, calendar: list[str], panel: dict
) -> tuple[dict, dict]:
    actions = verify(events, calendar)
    sections = {k: {} for k in ("dev", *YEARS)}
    last = ""
    for d in sorted(caps):
        if d == "2022-12-26":
            continue
        k = "dev" if "2021" <= d < "2023" else d[:4]
        i = calendar.index(d)
        h = calendar[i : i + 12]
        end = "2022-12-30" if k == "dev" else k + "-12-31"
        if k not in sections or i < 240 or len(h) != 12 or h[1] < last or h[-1] > end:
            raise ValueError("Incorrect signal horizon")
        last = h[-1]
        days = calendar[i - 240 : i + 1]
        sections[k][d] = estimate(
            days, {t: tape[t] for t in days}, actions, sorted(caps[d]), panel, i + 1
        )
    if list(map(len, sections.values())) != [48, 23, 23]:
        raise ValueError("Missing signal periods")
    periods = {k: {d: quality(f) for d, f in section.items()} for k, section in sections.items()}
    stages = {k: audit_stage(rows) for k, rows in periods.items()}
    return sections, dict(
        periods=periods, stages=stages, passed=all(x["passed"] for x in stages.values())
    )


def select(
    sections: dict, prior: dict, calendar: list[str], audit: dict
) -> tuple[dict, dict, dict, dict]:
    if not audit["passed"]:
        raise ValueError("Cost coverage gate failed")
    schedules = {y: {} for y in YEARS}
    universe = {}
    samples = {}
    overlap = {}
    for k, section in sections.items():
        samples[k] = {}
        overlap[k] = {}
        for d, f in section.items():
            raw, x, score = independent(f, prior[k][d])
            i = calendar.index(d)
            names = score.sort_index().nlargest(20).index.tolist()
            samples[k][d] = (calendar[i + 1], calendar[i + 11], raw, x, score, names)
            universe[d] = raw.index.tolist()
            overlap[k][d] = dict(
                correlation=x.corrwith(raw.rank()).to_dict(),
                retained=float(score.var() / raw.rank().var()),
            )
            if k in schedules:
                schedules[k][d] = names
    for plan in schedules.values():
        plan[calendar[calendar.index(max(plan)) + 10]] = []
    return samples, schedules, universe, overlap


def assess(samples: dict, sections: dict, labels: dict) -> tuple[dict, dict]:
    restricted = {}
    for k, rows in samples.items():
        restricted[k] = {}
        if rows.keys() != labels[k].keys():
            raise ValueError("Changed source dates")
        for d, (_, _, raw, _, _, _) in rows.items():
            old = labels[k][d]
            if old["codes"] != sections[k][d].index.tolist():
                raise ValueError("Unaligned original labels")
            future = dict(zip(old["codes"], old["future"], strict=True))
            restricted[k][d] = dict(
                entry=old["entry"],
                exit=old["exit"],
                codes=raw.index.tolist(),
                future=[future[c] for c in raw.index],
            )
    records = evaluate(samples, restricted)
    return records, diagnostics(records)
