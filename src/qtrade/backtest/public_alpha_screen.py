"""Second public-formula screen. Redundancy is determined without future returns."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.backtest.factor_screen import LIMIT, block_probabilities, holm, replicate, summarize

# Keep only one variant per close family, even when empirical correlations fall below 0.8.
FAMILIES = (
    ("W009", "W010"),
    ("W046", "W049", "W051"),
    ("G009", "G068"),
    ("G011", "G060"),
    ("G021", "G147"),
    ("G029", "G134", "G178"),
    ("G031", "G065", "G071"),
    ("G043", "G084", "G094"),
    ("G047", "G072", "G082"),
    ("G057", "G096"),
    ("G063", "G067", "G079", "G162"),
    ("G070", "G095"),
    ("G097", "G100"),
    ("G161", "G175"),
    ("G024", "G151"),
    ("G160", "G174"),
    ("G093", "G187"),
    ("W017", "G142"),
    ("W025", "G163"),
    ("W028", "G191"),
    ("W043", "G085"),
    ("W077", "G077"),
    ("W085", "G115"),
)


def deduplicate(
    new: dict[str, pd.DataFrame], old: dict[str, pd.DataFrame]
) -> tuple[dict, pd.DataFrame]:
    if len(new) != 11 or set(new) != set(old) or any(not d.startswith("2021-") for d in new):
        raise ValueError("Deduplicate on the 2021 panel only")
    dates = sorted(new)
    names = list(new[dates[0]])
    ref = list(old[dates[0]])
    valid = set(names)
    for d in dates:
        x = new[d]
        if not x.index.equals(old[d].index) or list(x) != names or list(old[d]) != ref:
            raise ValueError("Misaligned factor panels")
        valid.intersection_update(x.columns[(x.notna().mean() >= 0.95) & (x.nunique() >= 5)])
    active = [k for k in names if k in valid]
    # Pairwise ranks on common rows, average absolute correlation by date, never pooled.
    corr = sum(
        pd.concat([old[d], new[d][active]], axis=1).corr(method="spearman").abs() for d in dates
    ) / len(dates)
    retained = []
    decisions = {}
    for k in names:
        if k not in valid:
            decisions[k] = dict(status="coverage_or_ties")
            continue
        likeness = corr.loc[k, ref].dropna()
        best = likeness.idxmax()
        record = dict(nearest=best, rho=float(likeness.at[best]))
        if record["rho"] >= 0.95:
            record["status"] = "previous:" + best
        else:
            twin = next((other for other in retained if corr.at[k, other] >= 0.95), None)
            if twin:
                record.update(status="duplicate:" + twin, within_rho=float(corr.at[k, twin]))
            else:
                retained.append(k)
                record["status"] = "test"
        decisions[k] = record
    return decisions, corr.loc[active, active]


def select(decisions: dict, corr: pd.DataFrame, stats: dict, sources: dict) -> tuple[dict, dict]:
    if len(stats) != 11 or any(not t.startswith("2021-") for t in stats):
        raise ValueError("Select on training dates only")
    families = {k: i for i, group in enumerate(FAMILIES) for k in group}
    summary = {}
    usable = []
    dates = sorted(stats)
    for k, item in decisions.items():
        row = item | dict(source=sources[k])
        if row["status"] == "test":
            row.update(summarize([stats[t][k] for t in dates]))
            if "invalid" in row:
                row["status"] = "invalid"
            else:
                usable.append(k)
                row["status"] = "training_failed"
        summary[k] = row
    if not usable:
        return summary, {}
    panel = np.array([[stats[t][k]["partial"] for k in usable] for t in dates])
    for k, p in zip(usable, block_probabilities(panel, simultaneous=True), strict=True):
        summary[k]["max_p"] = float(p)
    chosen = {}
    for k in sorted(
        (k for k in usable if summary[k]["passed"]), key=lambda k: (-summary[k]["icir"], k)
    ):
        match = next(
            (
                other
                for other in chosen
                if corr.at[k, other] >= 0.8 or families.get(k, k) == families.get(other, other)
            ),
            None,
        )
        if match:
            summary[k]["status"] = "similar:" + match
        elif len(chosen) >= LIMIT:
            summary[k]["status"] = "quota"
        else:
            summary[k]["status"] = "selected"
            chosen[k] = summary[k]["direction"]
    return summary, chosen


def validate(locked: dict, rows: dict, prior: dict) -> dict:
    result = replicate(locked, rows)
    if len(prior) != 5 or set(prior) & set(result):
        raise ValueError("Unexpected first-round validation family")
    pooled = holm({k: v["p"] for k, v in (prior | result).items()})
    for k, r in result.items():
        r["both_holm"] = pooled[k]
        r["across_rounds"] = r["supported"] and pooled[k] <= 0.10
    return result
