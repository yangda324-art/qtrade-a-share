"""One pre-specified salience test, with all selections frozen before labels."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.backtest.monthly_selection import rank_ic
from qtrade.backtest.swing_study import verify
from qtrade.backtest.turnover_alpha import YEARS, evaluate_scores, paired_interval
from qtrade.strategies.research_salience import cross_section
from qtrade.strategies.research_volatility import remove_controls


def select(
    caps: dict, tape: dict, events: list, calendar: list[str], market: dict
) -> tuple[dict, dict]:
    if (
        calendar != sorted(set(calendar))
        or calendar[-1] != "2024-12-31"
        or calendar != list(market)
        or "2022-12-26" not in caps
    ):
        raise ValueError("Historical calendar or cutoff drift")
    actions = verify(events, calendar)
    samples = {stage: {} for stage in ("dev", *YEARS)}
    schedules = {y: {} for y in YEARS}
    last_exit = ""
    for d in sorted(caps):
        if d == "2022-12-26":
            continue
        i = calendar.index(d)
        h = calendar[i : i + 12]
        stage = "dev" if "2021" <= d < "2023" else d[:4]
        end = "2022-12-30" if stage == "dev" else stage + "-12-31"
        if stage not in samples or i < 240 or len(h) != 12 or h[1] < last_exit or h[-1] > end:
            raise ValueError("Overlapping or cross-period labels")
        last_exit = h[-1]
        days = calendar[i - 240 : i + 1]
        raw, controls, score = cross_section(
            days, {t: tape[t] for t in days}, market, actions, caps[d]
        )
        names = score.sort_index().nlargest(20).index.tolist()
        samples[stage][d] = (h[1], h[-1], raw, controls, score, names)
        if stage in YEARS:
            schedules[stage][d] = names
    if list(map(len, samples.values())) != [48, 23, 23]:
        raise ValueError("Unexpected number of signal dates")
    for plan in schedules.values():
        plan[calendar[calendar.index(max(plan)) + 10]] = []
    return samples, schedules


def evaluate(samples: dict, labels: dict) -> dict:
    """The stored controls are never fitted on pooled dates or on outcomes."""
    if samples.keys() != labels.keys():
        raise ValueError("Changed label periods")
    records = {}
    for stage, section in samples.items():
        if section.keys() != labels[stage].keys():
            raise ValueError("Signal dates changed")
        records[stage] = {}
        for d, (entry, exit_day, raw, controls, score, names) in section.items():
            prior = labels[stage][d]
            if (
                prior["codes"] != score.index.tolist()
                or entry != prior["entry"]
                or exit_day != prior["exit"]
            ):
                raise ValueError("Label alignment changed")
            y = pd.Series(prior["future"], index=score.index, dtype=float)
            if not np.isfinite(y).all():
                raise ValueError("Missing label")
            result = evaluate_scores(score, y)
            direct = rank_ic(raw.tolist(), y.tolist())
            if direct is None or result["target"] != names:
                raise ValueError("Changed ranking or undefined IC")
            ranks = raw.rank()
            records[stage][d] = dict(
                **result,
                entry=entry,
                exit=exit_day,
                codes=prior["codes"],
                raw=raw.tolist(),
                scores=score.tolist(),
                raw_ic=direct,
                pool=float(y.mean()),
                partial=float(score.corr(remove_controls(y.rank(), controls))),
                no_market_corr=float(ranks.corr(controls["no_market"])),
                residual_share=float(score.var() / ranks.var()),
            )
    return records


def _summary(rows: list[dict]) -> dict:
    metrics = (
        "pool",
        "raw_ic",
        "partial",
        "ic",
        "top",
        "lift",
        "spread",
        "residual_share",
        "no_market_corr",
    )
    return dict(
        periods=len(rows),
        observations=sum(len(r["codes"]) for r in rows),
        positive=sum(r["partial"] > 0 for r in rows),
        wins=sum(r["lift"] > 0 for r in rows),
        groups=np.mean([r["quintiles"] for r in rows], axis=0).tolist(),
        **{k: float(np.mean([r[k] for r in rows])) for k in metrics},
    )


def diagnostics(records: dict) -> dict:
    rows = {k: [records[k][d] for d in sorted(records[k])] for k in ("dev", *YEARS)}
    if list(map(len, rows.values())) != [48, 23, 23]:
        raise ValueError("Incomplete stages")
    test = paired_interval(*[[r["partial"] for r in rows[y]] for y in YEARS])
    stages = {k: _summary(r) for k, r in rows.items()}
    stages["pooled"] = _summary(rows["2023"] + rows["2024"])
    checks = dict(
        development=stages["dev"]["partial"] > 0,
        both_years=all(stages[y]["partial"] > 0 for y in YEARS),
        minimum=test["mean"] >= 0.005,
        confidence=test["ci95"][0] > 0,
        ranking=all(stages[y]["ic"] > 0 for y in YEARS),
        top=stages["pooled"]["lift"] > 0,
    )
    return dict(stages=stages, test=test, checks=checks, passed=all(checks.values()))


def admitted_plans(stats: dict, schedules: dict) -> dict:
    if not stats["passed"]:
        return {}
    return {year: {"salience": schedules[year]} for year in YEARS}
