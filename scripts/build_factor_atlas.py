"""Build a new, standalone exposure database and two feature-only cluster trees."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import resource
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from qtrade.backtest.factor_clustering import Similarity, correlations, cut, fit, quality
from qtrade.strategies.research_factor_atlas import (
    ALIASES,
    CONSTANTS,
    FLOW,
    SERIES,
    VOLATILITY,
    additions,
)
from qtrade.strategies.research_factor_library import GUOJIN
from scripts.run_etf_bos_volume import _no_network
from scripts.study_public_alphas import (
    CAL,
    CAP,
    CATALOG,
    ROOT,
    SOURCE,
    _write_new,
    catalog,
    checked,
    features,
    fingerprint,
    grid,
    history,
    public_features,
    schedule,
    share_panel,
    usage,
)

PLAN = "research/ashare_factor_atlas_v1/PLAN.md"
PIN = "07a213ae707380da14488fb4cface28f0521f99307bc942038e394851c9d8941"
FILES = [
    PLAN,
    "scripts/build_factor_atlas.py",
    "scripts/study_factor_screen.py",
    "scripts/study_public_alphas.py",
    "src/qtrade/backtest/factor_clustering.py",
    *[
        f"src/qtrade/strategies/research_{x}.py"
        for x in (
            "factor_atlas",
            "factor_library",
            "public_alphas",
            "broker_factors",
            "signal_alpha",
        )
    ],
]


def describe(name: str, sources: dict) -> tuple[str, str, str, str]:
    if name in sources:
        source = sources[name]
        op = {"Alpha101": "_world", "Alpha191": "_guotai"}.get(source, "_brokers")
        return "v2", source, name, "research_public_alphas.py:" + op
    if name in FLOW or name in VOLATILITY:
        family = "ta.volume" if name in FLOW else "TTR.volatility"
        return "new", family, (FLOW | VOLATILITY)[name], "research_factor_atlas.py:indicators"
    for prefix in SERIES:
        if name.startswith(prefix) and name[len(prefix) :].isdigit() and name != prefix + "0":
            lag = name[len(prefix) :]
            denominator = "(VOLUME[t]+1e-12)" if prefix == "VOLUME" else "CLOSE[t]"
            return (
                "lag",
                "Alpha360",
                f"{prefix}[t-{lag}]/{denominator}",
                "research_factor_atlas.py:indicators",
            )
    if name in GUOJIN:
        return "v1", "GJQuant", name, "research_factor_library.py:features"
    if name in ("amplitude", "upper", "lower", "ubl"):
        return (
            "v1",
            "Kaiyuan" if name == "amplitude" else "Soochow",
            name,
            "research_broker_factors.py:signed_scores",
        )
    return "v1", "Alpha158", name, "research_factor_library.py:alpha158"


def manifest(names: list[str], sources: dict) -> pd.DataFrame:
    table = pd.DataFrame(
        [describe(k, sources) for k in names],
        index=names,
        columns=["batch", "source", "formula_or_id", "implementation"],
    )
    if table.batch.value_counts().to_dict() != {"v1": 167, "v2": 149, "new": 11, "lag": 350}:
        raise ValueError("Unexpected catalog")
    return table


def snapshots(year: str, inputs: tuple, sources: dict) -> dict[str, pd.DataFrame]:
    days, caps, tape, actions, shares = inputs
    panels = {}
    for t in grid(days, caps, year)[:-1:2]:
        i = days.index(t)
        window = days[i - 240 : i + 1]
        base = features(window, caps[t], tape, actions)
        prior = public_features(window, list(base.index), caps[t], tape, actions, shares)
        extra = additions(window, base, tape, actions)
        if set(prior) != set(sources) or not base.index.equals(prior.index):
            raise ValueError("Unexpected legacy panel")
        panels[t] = pd.concat([base, prior[list(sources)], extra], axis=1, verify_integrity=True)
    if len(panels) != 11 or sum(map(len, panels.values())) != {"2021": 1881, "2022": 1935}[year]:
        raise ValueError("Changed research sample")
    return panels


def save_exposures(db: sqlite3.Connection, panels: dict[str, pd.DataFrame]) -> None:
    names = list(next(iter(panels.values())))
    if any(not re.fullmatch("[a-zA-Z][a-zA-Z_0-9]*", n) for n in names):
        raise ValueError("Unexpected identifier")
    cols = ",".join(f'"{n}" REAL' for n in names)
    db.execute(
        f"CREATE TABLE IF NOT EXISTS exposures(day TEXT, code TEXT,{cols},PRIMARY KEY(day,code)) WITHOUT ROWID"
    )
    if [r[1] for r in db.execute("PRAGMA table_info(exposures)")][2:] != names:
        raise ValueError("Schema changed")
    stmt = "INSERT INTO exposures VALUES(" + ",".join(["?"] * (len(names) + 2)) + ")"
    for day, x in panels.items():
        if list(x) != names or not ("2021" <= day < "2023"):
            raise ValueError("Invalid exposure date or columns")
        db.executemany(stmt, ((day, *row) for row in x.itertuples(name=None)))


def save_pairs(db: sqlite3.Connection, year: str, s: Similarity) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS pairs(
        year TEXT, a TEXT, b TEXT, rho REAL, mean_abs_rho REAL, periods INTEGER,
        PRIMARY KEY(year,a,b)) WITHOUT ROWID""")
    db.executemany(
        "INSERT INTO pairs VALUES (?,?,?,?,?,?)",
        (
            (year, a, b, float(s.signed[i, j]), float(s.absolute[i, j]), int(s.periods[i, j]))
            for i, a in enumerate(s.names)
            for j, b in enumerate(s.names)
            if i < j
        ),
    )


def associations(members: pd.DataFrame, sim: Similarity, year: str) -> None:
    pos = {k: i for i, k in enumerate(sim.names)}
    ix = (members.factor.map(pos).to_numpy(), members.representative.map(pos).to_numpy())
    members["abs_" + year] = sim.absolute[ix]
    members["signed_" + year] = sim.signed[ix]


def export(db: sqlite3.Connection, out: Path, key: str, table: pd.DataFrame) -> None:
    table.to_sql(key, db, index=False)
    table.to_csv(
        out / (key + ".csv"), index=False, encoding="utf-8-sig", mode="x", float_format="%.10g"
    )


def save_registry(db: sqlite3.Connection, out: Path) -> None:
    rows = [("Alpha360", name, "alias", ref) for name, ref in ALIASES.items()]
    rows.extend(("Alpha360", name, "constant", "") for name in CONSTANTS)
    with (SOURCE / "catalog.csv").open() as stream:
        rows.extend(
            (row["source"], row["id"], row["disposition"], "")
            for row in csv.DictReader(stream)
            if row["disposition"] != "compute"
        )
    export(db, out, "excluded", pd.DataFrame(rows, columns=["source", "name", "reason", "maps_to"]))


def build(out: Path) -> None:
    started = time.monotonic()
    checked(ROOT / PLAN, PIN)
    sources = catalog()
    out.mkdir(parents=True, exist_ok=False)
    protocol = dict(
        files=fingerprint(FILES),
        calendar=CAL,
        cap=CAP,
        catalog=CATALOG,
        training="2021",
        review="2022",
    )
    _write_new(out / "protocol.json", protocol)
    days, caps, _ = schedule()
    tape, _, actions, _, _, _ = history(days)
    inputs = days, caps, tape, actions, share_panel(days)
    train = snapshots("2021", inputs, sources)
    q = quality(list(train.values()))
    registry = manifest(list(q.index), sources).join(q)
    names = sorted(q.index[q.eligible])
    corr = correlations(list(train.values()), names)
    trees, groups, summary = {}, {}, {}
    for scope, cols in (
        ("all", names),
        ("core", [n for n in names if registry.at[n, "batch"] != "lag"]),
    ):
        tree, m = fit(corr, q.min_coverage, cols)
        associations(m, corr, "2021")
        trees[scope] = tree
        groups[scope] = m
        m.to_csv(out / f"locked_{scope}.csv", index=False, mode="x")
        summary[scope] = dict(
            columns=len(cols),
            clusters=len(cut(tree, 0.2)),
            near_duplicates_cut=len(cut(tree, 0.05)),
        )
    print("Locked:", summary, usage(started), flush=True)

    # Only after both cluster assignments have been frozen can review data enter diagnostics.
    review = snapshots("2022", inputs, sources)
    valid = quality(list(review.values()))
    if not valid.index.equals(q.index):
        raise ValueError("Changed feature names")
    registry = registry.join(valid.add_suffix("_2022"))
    other = correlations(list(review.values()), names)
    tmp = out / "partial.sqlite"
    with closing(sqlite3.connect(tmp)) as db:
        save_registry(db, out)
        export(db, out, "factors", registry.rename_axis("factor").reset_index())
        for year, panels, s in [("2021", train, corr), ("2022", review, other)]:
            save_exposures(db, panels)
            save_pairs(db, year, s)
            db.commit()
        for scope, m in groups.items():
            associations(m, other, "2022")
            m["source"] = m.factor.map(registry.source)
            m["batch"] = m.factor.map(registry.batch)
            export(db, out, scope + "_members", m)
            link = pd.DataFrame(trees[scope], columns=["left_id", "right_id", "distance", "size"])
            link["node"] = np.arange(len(link)) + len(m)
            export(
                db,
                out,
                scope + "_tree",
                link.astype({"left_id": int, "right_id": int, "size": int}),
            )
            nonrep = m[~m.is_rep]
            summary[scope].update(
                singletons=int((m["size"] == 1).sum()),
                comparable=int(nonrep.abs_2022.count()),
                still_similar=int((nonrep.abs_2022 >= 0.8).sum()),
                sign_flip=int((nonrep.signed_2021 * nonrep.signed_2022 < 0).sum()),
            )
        db.execute("CREATE TABLE metadata(protocol TEXT)")
        db.execute("INSERT INTO metadata VALUES (?)", (json.dumps(protocol),))
        db.commit()
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("Invalid database")
        rows, codes = db.execute("SELECT COUNT(*),COUNT(DISTINCT code) FROM exposures").fetchone()
    tmp.rename(out / "atlas.sqlite")
    summary.update(
        rows=rows, stocks=codes, bytes=(out / "atlas.sqlite").stat().st_size, **usage(started)
    )
    _write_new(out / "summary.json", summary)
    print(summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    for key in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        if os.environ.get(key) != "1":
            parser.error(f"Set {key}=1 before starting Python")
    sys.addaudithook(_no_network)
    resource.setrlimit(resource.RLIMIT_CPU, (90, 90))
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 1024**2, 64 * 1024**2))
    build(args.output)


if __name__ == "__main__":
    main()
