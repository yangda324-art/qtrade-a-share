"""Replay factor selection at four past cutoffs; never refit a trading model."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scripts import screen_development_atlas as base
from scripts.build_development_ranks import PANEL, RANKS, raw, stage

NAME = "ashare_factor_roll_v1"
OUT = base.src.OUT.parent / NAME
PLAN = raw.ROOT / "research" / NAME / "PLAN.md"
PIN = "d6dfdfe67782972e2011d25d4c37a5b95f0e6b753e74eb775bb0d1879557c1c9"
FIXED = base.src.OUT / "screen" / "shortlist.csv"
REFERENCE = "24eb32a33e81fba98f7ee362fa6ef297c10660d6fed986d0abdb295a58f97f0d"
PERIODS = ("2023Q1", "2023Q2", "2023Q3", "2023Q4")


def inner(clock: pd.DataFrame, stop: int) -> list:
    """Last four assessable quarters within a prefix, using earlier mature labels only."""
    past = clock.iloc[:stop]
    if not past.signal.is_monotonic_increasing or not past.signal.is_unique:
        raise ValueError("Bad signal order")
    if not ((past.signal < past.exit) & (past.exit < "2024") & (past.signal >= "2022")).all():
        raise ValueError("Outside development clock")
    signal = pd.to_datetime(past.signal).dt.to_period("Q")
    end = pd.to_datetime(past.exit).dt.to_period("Q")
    folds = []
    for quarter in signal.unique()[1:]:
        train = np.flatnonzero(end < quarter)
        test = np.flatnonzero((signal == quarter) & (end == quarter))
        if (
            not len(train)
            or len(test) <= 4
            or past.exit.iloc[train].max() >= past.signal.iloc[test].min()
        ):
            raise ValueError("Insufficient or leaking inner fold")
        folds.append((train, test))
    if len(folds) < 3:
        raise ValueError("Three positive quarters would be impossible")
    return folds[-4:]


def schedule(dates: list, outer: list) -> tuple:
    clock = (
        pq.ParquetFile(PANEL / "train_outcomes.parquet")
        .read(columns=["signal", "exit"], use_threads=False)
        .to_pandas()
        .drop_duplicates()
        .reset_index(drop=True)
    )
    if clock.signal.tolist() != dates:
        raise ValueError("Changed label alignment")
    runs = {}
    for name, (train, val) in zip(PERIODS, outer, strict=True):
        q = pd.Period(name, freq="Q")
        start, end = str(q.start_time.date()), str(q.end_time.date())
        if (
            not np.array_equal(train, np.flatnonzero(clock.exit < start))
            or not np.array_equal(train, np.arange(len(train)))
            or not np.array_equal(
                val, np.flatnonzero((clock.signal >= start) & (clock.exit <= end))
            )
        ):
            raise ValueError("Unpurged outer fold")
        runs[name] = inner(clock, len(train))
    runs["replay"] = inner(clock, len(clock))
    for new, original in zip(runs["replay"], outer, strict=True):
        if not all(np.array_equal(a, b) for a, b in zip(new, original, strict=True)):
            raise ValueError("Reference calendar changed")
    return clock, runs


def pair_ids(clusters: tuple) -> np.ndarray:
    return clusters[3] * len(clusters[2]) + clusters[4]


def select(
    moments: dict, all_pairs: np.ndarray, catalog: pd.DataFrame, folds: list, clusters: tuple
) -> tuple:
    """Isolate dates and hypotheses before directions, pair fits and multiplicity correction."""
    stop = int(folds[-1][1][-1]) + 1
    if any(train.max() >= test.min() or test.max() >= stop for train, test in folds):
        raise ValueError("Unsafe fit dates")
    pairs = pair_ids(clusters)
    ix = np.searchsorted(all_pairs, pairs)
    if not np.array_equal(all_pairs[ix], pairs):
        raise ValueError("Missing conditional moment")
    prefix = {k: v[:stop] for k, v in moments.items() if k != "rho"}
    prefix["rho"] = moments["rho"][:stop, ix]
    info, extra, _ = base.evaluate(prefix, catalog, folds, clusters)
    return info, extra


def admitted(info: pd.DataFrame) -> pd.Series:
    return (
        info[info.decision.isin(["candidate", "watch"])].set_index("factor").direction.sort_index()
    )


def compare(chosen: pd.Series, reference: pd.Series, similarity: pd.DataFrame) -> tuple:
    common = reference.index.intersection(chosen.index)
    agree = (chosen.loc[common] == reference.loc[common]).sum()
    absent = reference.index.difference(chosen.index)
    alternatives = similarity.loc[absent, chosen.index]
    best = alternatives.max(axis=1)
    near = best[best >= 0.85].index
    replacements = []
    for factor in near:
        alt = alternatives.loc[factor].idxmax()
        replacements.append(dict(fixed=factor, rolling=alt, similarity=best[factor]))
    return dict(
        selected=len(chosen),
        shared=len(common),
        same_direction=int(agree),
        opposite=int(len(common) - agree),
        only_rolling=len(chosen) - len(common),
        only_fixed=len(absent),
        similar_alternative=len(near),
        jaccard=len(common) / len(reference.index.union(chosen.index)),
    ), replacements


def forward(ic: np.ndarray, names: list, chosen: pd.Series, test: np.ndarray) -> np.ndarray:
    if chosen.empty:
        return np.full(len(test), np.nan)
    idx = [names.index(f) for f in chosen.index]
    return (ic[np.ix_(test, idx)] * chosen.to_numpy()).mean(axis=1)


def save(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, mode="x", index=False, float_format="%.10g", encoding="utf-8-sig")


def report(
    out: Path,
    clock: pd.DataFrame,
    catalog: pd.DataFrame,
    runs: dict,
    clusters: dict,
    results: dict,
    outer: list,
    ic: np.ndarray,
) -> None:
    # The post-hoc reference is read only after all historical selections have finished.
    if raw.fingerprint(FIXED) != REFERENCE:
        raise ValueError("Changed comparison list")
    reference = admitted(pd.read_csv(FIXED))
    if len(reference) != 136 or not reference.equals(admitted(results["replay"])):
        raise ValueError("Failed to reproduce the original 136 and their signs")
    names = catalog.factor.tolist()
    table = pd.DataFrame(index=names)
    table["fixed"] = reference
    summary, daily, replacements = [], [], []
    for q, (train, test) in zip(PERIODS, outer, strict=True):
        info = results[q]
        chosen = admitted(info)
        table[q] = chosen
        sim = pd.DataFrame(clusters[q][0], index=names, columns=names)
        counts, near = compare(chosen, reference, sim)
        replacements.extend(dict(period=q, **row) for row in near)
        a, b = (forward(ic, names, s, test) for s in (chosen, reference))
        daily.extend(
            dict(
                period=q,
                signal=clock.signal[i],
                exit=clock.exit[i],
                rolling_ic=u,
                fixed_posthoc_ic=v,
            )
            for i, u, v in zip(test, a, b, strict=True)
        )
        summary.append(
            dict(
                period=q,
                train=len(train),
                through=clock.exit.iloc[train].max(),
                initial=len(runs[q][0][0]),
                inner_test=sum(len(v) for _, v in runs[q]),
                quality_pass=int((info.group > 0).sum()),
                groups=int(info.group.max()),
                watch_line=int(info.watch.sum()),
                formal=int((info.decision == "candidate").sum()),
                **counts,
                forward_n=len(test),
                rolling_ic=a.mean(),
                fixed_posthoc_ic=b.mean(),
            )
        )
    table = table.fillna(0).astype(int)
    signs = table[list(PERIODS)]
    table["times"] = (signs != 0).sum(axis=1)
    table["stable"] = (table.times == 4) & (signs.nunique(axis=1) == 1)
    table["agreement"] = (signs.eq(table.fixed, axis=0) & (signs != 0)).sum(axis=1)
    table["source"] = catalog.set_index("factor").source
    table = (
        table.rename_axis("factor")
        .reset_index()
        .sort_values(
            ["times", "stable", "agreement", "factor"], ascending=[False, False, False, True]
        )
    )
    table.columns = ["因子", "固定136", *PERIODS, "入选次数", "四次同向", "与固定同向次数", "来源"]
    save(table, out / "comparison.csv")
    save(table[table["四次同向"]], out / "stable.csv")
    save(pd.DataFrame(summary), out / "summary.csv")
    save(pd.DataFrame(daily), out / "daily.csv")
    save(
        pd.DataFrame(replacements, columns=["period", "fixed", "rolling", "similarity"]),
        out / "alternatives.csv",
    )
    print(pd.DataFrame(summary).to_string(index=False))


def run(out: Path) -> None:
    start = time.monotonic()
    if raw.fingerprint(PLAN) != PIN or out.exists():
        raise ValueError("Changed plan or output already exists")
    audit, dates, catalog, outer = base.inputs()
    clock, runs = schedule(dates, outer)
    cache = {}
    clusters = {}
    for q, folds in runs.items():
        initial = folds[0][0]
        key = tuple(initial)
        if key not in cache:
            cache[key] = base.cluster(audit, dates, initial)
        clusters[q] = cache[key]
    # The shared pass batches independent cross sections, not a shared sample fit.
    pairs = np.unique(np.concatenate([pair_ids(c) for c in cache.values()]))
    m = base.moments(audit, dates, outer, *np.divmod(pairs, len(catalog)))
    results = {}
    out.mkdir(parents=True, exist_ok=False)
    for q, folds in runs.items():
        info, extra = select(m, pairs, catalog, folds, clusters[q])
        results[q] = info
        if q != "replay":
            save(info, out / (q + ".csv"))
            save(
                extra[
                    extra.candidate.isin(info[info.watch].factor)
                    & extra.given.isin(admitted(info).index)
                ],
                out / (q + "_comparisons.csv"),
            )
        print(q, len(admitted(info)), flush=True)
    report(out, clock, catalog, runs, clusters, results, outer, m["ind"])
    files = [
        Path(__file__),
        Path(base.__file__),
        Path(base.stats.__file__),
        RANKS / "audit.json",
        RANKS / "catalog.csv",
        PANEL / "folds.json",
        PANEL / "train_features.parquet",
        PANEL / "train_outcomes.parquet",
    ]
    meta = dict(
        plan=PIN,
        reference=REFERENCE,
        reference_reproduced=True,
        inputs={str(p.relative_to(raw.ROOT)): raw.fingerprint(p) for p in files},
        splits={
            q: [
                dict(train=clock.signal.iloc[t].tolist(), test=clock.signal.iloc[v].tolist())
                for t, v in folds
            ]
            for q, folds in runs.items()
        },
        outputs={p.name: raw.fingerprint(p) for p in out.glob("*.csv")},
        usage=stage.usage(start),
    )
    with (out / "audit.json").open("x") as f:
        json.dump(meta, f, indent=2)
    print(meta["usage"])


if __name__ == "__main__":
    sys.addaudithook(stage._no_network)
    run(OUT)
