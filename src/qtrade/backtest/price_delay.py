"""Separate feature redundancy from forecasting ability in the price delay study."""

from __future__ import annotations

import numpy as np

from qtrade.backtest.salience import diagnostics, evaluate
from qtrade.backtest.swing_study import verify
from qtrade.backtest.turnover_alpha import YEARS
from qtrade.strategies.research_price_delay import BASE, OLD, cross_section
from qtrade.strategies.research_volatility import remove_controls


def select(
    caps: dict, tape: dict, events: list, calendar: list[str], market: dict
) -> tuple[dict, dict, dict]:
    if (
        calendar != sorted(set(calendar))
        or calendar[-1] != "2024-12-31"
        or list(market) != calendar
        or "2022-12-26" not in caps
    ):
        raise ValueError("Historical calendar drift")
    actions = verify(events, calendar)
    samples = {k: {} for k in ("dev", *YEARS)}
    audits = {k: {} for k in samples}
    schedules = {y: {} for y in YEARS}
    end = ""
    for date in sorted(caps):
        if date == "2022-12-26":
            continue
        stage = "dev" if "2021" <= date < "2023" else date[:4]
        stop = "2022-12-30" if stage == "dev" else stage + "-12-31"
        i = calendar.index(date)
        period = calendar[i : i + 12]
        if (
            stage not in samples
            or i < 240
            or len(period) != 12
            or period[1] < end
            or period[-1] > stop
        ):
            raise ValueError("Unbounded or overlapping labels")
        end = period[-1]
        days = calendar[i - 240 : i + 1]
        raw, x, score, r2 = cross_section(
            days, {d: tape[d] for d in days}, market, actions, caps[date]
        )
        names = score.sort_index().nlargest(20).index.tolist()
        samples[stage][date] = (period[1], end, raw, x, score, names)
        if stage in YEARS:
            schedules[stage][date] = names
        ranks = raw.rank()
        audits[stage][date] = dict(
            codes=raw.index.tolist(),
            d1=raw.tolist(),
            score=score.tolist(),
            target=names,
            controls=x.to_dict(orient="list"),
            r2=r2.tolist(),
            retained13=float(remove_controls(ranks, x[list(BASE)]).var() / ranks.var()),
            retained20=float(remove_controls(ranks, x[list(OLD)]).var() / ranks.var()),
            retained21=float(score.var() / ranks.var()),
            correlation=x.corrwith(ranks).to_dict(),
        )
    if list(map(len, samples.values())) != [48, 23, 23]:
        raise ValueError("Incomplete stages")
    for plan in schedules.values():
        plan[calendar[calendar.index(max(plan)) + 10]] = []
    return samples, schedules, audits


def overlap(audits: dict) -> dict:
    stages = {}
    for k, group in (audits | {"pooled": audits["2023"] | audits["2024"]}).items():
        rows = list(group.values())
        if len(rows) != {"dev": 48, "2023": 23, "2024": 23, "pooled": 46}[k]:
            raise ValueError("Incomplete overlap samples")
        corrs = {
            col: float(np.mean([abs(r["correlation"][col]) for r in rows]))
            for col in (*OLD, "current_r2")
        }
        keep = {
            col: float(np.mean([r[col] for r in rows]))
            for col in ("retained13", "retained20", "retained21")
        }
        if not np.isfinite([*corrs.values(), *keep.values()]).all():
            raise ValueError("Nonfinite overlap")
        peak = max(OLD, key=corrs.get)
        r2 = np.concatenate([r["r2"] for r in rows])
        stages[k] = dict(
            **keep,
            mean_abs_corr=corrs,
            closest=peak,
            weak_full=int((r2[:, 1] < 0.10).sum()),
            observations=len(r2),
            median_r2=np.median(r2, axis=0).tolist(),
            distinct=keep["retained20"] >= 0.5 and corrs[peak] < 0.60,
        )
    return dict(stages=stages, passed=all(stages[k]["distinct"] for k in ("dev", "pooled")))


def assess(samples: dict, labels: dict, distinct: dict) -> tuple[dict, dict]:
    # The previous single-score study has identical date, rank and bootstrap conventions.
    records = evaluate(samples, labels)
    stats = diagnostics(records)
    stats["prediction_passed"] = stats["passed"]
    stats["checks"]["distinct"] = distinct["passed"]
    stats["passed"] = all(stats["checks"].values())
    return records, stats
