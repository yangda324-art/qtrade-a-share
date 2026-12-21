"""Frozen W036 E interaction study. Exposures and economic labels only."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sqlite3
import time
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from qtrade.backtest.factor_screen import block_probabilities, holm
from qtrade.backtest.turnover_alpha import _labels
from qtrade.strategies.research_w036 import reconstruct
from qtrade.strategies.research_w036_e import GROUPS, TERMS, design, positions, quadrants, standard
from scripts.study_core_screen import (
    ATLAS,
    BASE,
    CAL,
    CAP,
    PIN,
    ROOT,
    _write_new,
    checked,
    fingerprint,
    grid,
    history,
    limits,
    schedule,
    styles,
    usage,
)
from scripts.study_w036 import FILES, partial

PLAN = "32b2e8baa2a26e3a35ea2d1435c57f6f71d0c34587ec59583889fb32c16a6ce4"
REFERENCE = "7943914968d29f2e33fd19013a3f24ce5b6d629352193b599d83e4aae1a5943a"


def group_stats(price: pd.DataFrame, y: pd.Series) -> dict:
    if not price.index.equals(y.index) or not np.isfinite(y).all():
        raise ValueError("Unaligned outcomes")
    groups = quadrants(price)
    result = dict(n=len(y), pool=float(y.mean()), tie=int(groups.eq("tie").sum()))
    for g in GROUPS:
        values = y[groups == g]
        result[g + "_n"] = len(values)
        result[g] = float(values.mean())
        result[g + "_excess"] = result[g] - result["pool"]
    result["eligible"] = min(result[g + "_n"] for g in GROUPS) >= 5
    result["above_diff"] = result["above_up"] - result["above_down"]
    result["below_diff"] = result["below_up"] - result["below_down"]
    result["contrast"] = result["above_diff"] - result["below_diff"]
    return result


def target(y: pd.Series) -> pd.Series:
    return standard(y.rank().to_frame("target"))["target"]


def interaction_ic(x: pd.DataFrame, y: pd.Series) -> dict:
    """Project products and future ranks on the same additive specification."""
    if not x.index.equals(y.index):
        raise ValueError("Unaligned response")
    base = x.drop(columns=list(TERMS)).to_numpy()
    values = np.column_stack([target(y), x[list(TERMS)]])
    coef, _, rank, _ = np.linalg.lstsq(base, values, rcond=None)
    residual = values - base @ coef
    fraction = (residual**2).mean(axis=0)
    if rank != base.shape[1] or fraction[0] < 1e-10 or fraction[1:].min() < 0.01:
        raise ValueError("Unidentified interaction")
    ic = np.corrcoef(residual.T)[0, 1:]
    return dict(zip(TERMS, ic.tolist(), strict=True))


def fit(training: dict) -> dict:
    """Give each training date equal weight, regardless of eligible stock count."""
    if len(training) != 11 or any(not d.startswith("2021-") for d in training):
        raise ValueError("Fit only on 11 development dates")
    models = {}
    for key in ("base", *TERMS):
        rows = []
        for x, y in training.values():
            if not x.index.equals(y.index):
                raise ValueError("Training labels out of order")
            cols = [k for k in x if k not in TERMS or k == key]
            rows.append(pd.concat([x[cols], target(y)], axis=1) / np.sqrt(len(x)))
        train = pd.concat(rows, ignore_index=True)
        if train.isna().any().any():
            raise ValueError("Mismatched training columns")
        matrix = train.drop(columns="target")
        coef, _, rank, _ = np.linalg.lstsq(matrix, train.target, rcond=None)
        if rank != matrix.shape[1]:
            raise ValueError("Singular training design")
        models[key] = dict(zip(matrix.columns, coef.tolist(), strict=True))
    return models


def predict(x: pd.DataFrame, models: dict) -> pd.DataFrame:
    return pd.DataFrame(
        {key: x[list(weights)] @ pd.Series(weights) for key, weights in models.items()}
    )


def forecast_stats(pred: pd.DataFrame, y: pd.Series) -> dict:
    if not pred.index.equals(y.index) or pred.nunique().min() < 2:
        raise ValueError("Invalid forecast")
    actual = target(y)
    result = {}
    for k in pred:
        result[k + "_ic"] = float(pred[k].rank().corr(actual))
        result[k + "_mse"] = float(((actual - pred[k]) ** 2).mean())
    return result


def summarize(dates: pd.DataFrame) -> pd.DataFrame:
    if len(dates) != 11 or not dates.day.is_unique or dates.day.str[:4].nunique() != 1:
        raise ValueError("Invalid annual sample")
    dates = dates.sort_values("day")
    values = dates[list(TERMS)]
    p = block_probabilities(values.to_numpy(), simultaneous=False)
    probs = dict(zip(TERMS, p.tolist(), strict=True))
    result = pd.DataFrame(
        {
            "mean": values.mean(),
            "positive": (values > 0).sum(),
            "without_best": (values.sum() - values.max()) / 10,
            "p": pd.Series(probs),
            "holm": pd.Series(holm(probs)),
            "prior_ma": [dates[k + "_prior"].mean() for k in TERMS],
        }
    )
    result["passed"] = (
        (result["mean"] >= 0.03)
        & (result.positive >= 7)
        & (result.without_best > 0)
        & (result.holm <= 0.10)
        & (result.prior_ma > 0)
    )
    return result


def collect(out: Path, db: sqlite3.Connection, reference: pd.DataFrame) -> tuple:
    days, caps, _ = schedule()
    tape, events, actions, endings, _, _ = history(days)
    terms = defaultdict(list)
    for e in events:
        terms[e["code"]].append(e)
    records, groups, review = [], [], []
    training = {}
    lock = out / "frozen.json"
    for year in ("2021", "2022"):
        if year == "2022":
            models = json.loads(lock.read_bytes())
        for t in grid(days, caps, year)[:-1:2]:
            i = days.index(t)
            if i < 240 or days[i + 21][:4] != year:
                raise ValueError("Out of bounds")
            fields = ",".join(["W036", *BASE])
            x = pd.read_sql_query(
                f"SELECT code,{fields} FROM exposures WHERE day=? ORDER BY code",
                db,
                params=(t,),
                index_col="code",
            )
            past = days[i - 240 : i + 1]
            parts = reconstruct(past, x.W036, tape, actions).dropna()
            price, prior = positions(past, parts.index, tape, actions)
            z = styles(x.loc[parts.index], caps[t], t)
            if not price.raw.rank().equals((-parts.E).rank()) or not price.body.rank().equals(
                (-parts.B).rank()
            ):
                raise ValueError("Mismatched E or B orientation")
            features = design(price, z, parts)
            if year == "2022":
                predictions = predict(features, models)
            y, _, _ = _labels(list(parts.index), days[i : i + 22], tape, terms, endings)
            if year == "2021":
                training[t] = (features, y)
            else:
                review.append(dict(day=t, **forecast_stats(predictions, y)))
            single = partial(price.raw, y, z)
            unique = partial(price.raw, y, pd.concat([z, parts.drop(columns="E")], axis=1))
            ref = reference.loc[t]
            if len(y) != ref.n or not np.allclose(
                [single, unique], [ref.single, ref.unique_ic], atol=1e-10, rtol=0
            ):
                raise ValueError("Original E check failed")
            groups.append(dict(year=year, day=t, **group_stats(price, y)))
            row = dict(
                year=year, day=t, single=single, unique_ic=unique, **interaction_ic(features, y)
            )
            row.update(
                {k + "_prior": v for k, v in interaction_ic(design(prior, z, parts), y).items()}
            )
            records.append(row)
        if year == "2021":
            _write_new(lock, fit(training))
    return pd.DataFrame(records), pd.DataFrame(groups), pd.DataFrame(review)


def run(out: Path) -> None:
    limits()
    started = time.monotonic()
    checked(ROOT / "research/ashare_w036_e_v1/PLAN.md", PLAN)
    with ATLAS.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != PIN:
            raise ValueError("Unexpected atlas")
    ref = pd.read_csv(
        io.BytesIO(checked(ROOT / "data/research/ashare_w036_v1/dates.csv", REFERENCE))
    )
    ref = ref.loc[ref.term == "E"].set_index("day")
    if len(ref) != 22 or not ref.index.is_unique:
        raise ValueError("Missing E reference")
    out.mkdir(exist_ok=False, parents=True)
    files = FILES + ["scripts/study_w036_e.py", "src/qtrade/strategies/research_w036_e.py"]
    _write_new(
        out / "protocol.json",
        dict(
            plan=PLAN,
            reference=REFERENCE,
            atlas=PIN,
            calendar=CAL,
            cap=CAP,
            files=fingerprint(files),
        ),
    )
    with closing(sqlite3.connect(ATLAS.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        dates, groups, review = collect(out, db, ref)
    annual = pd.concat(
        {k: summarize(v) for k, v in dates.groupby("year")}, names=["year", "variant"]
    )
    stats = groups[groups.eligible].groupby("year").mean(numeric_only=True)
    stats["periods"] = groups.groupby("year").eligible.sum()
    stats = stats.drop(columns=["eligible"])
    if len(review) != 11 or not review.day.str.startswith("2022-").all():
        raise ValueError("Incomplete replication")
    decision = {}
    for k in TERMS:
        delta = review[k + "_ic"] - review.base_ic
        err = review[k + "_mse"] - review.base_mse
        passed = bool(
            annual.xs(k, level="variant").passed.all()
            and delta.mean() > 0
            and (delta > 0).sum() >= 7
            and err.mean() < 0
        )
        decision[k] = dict(
            gain=float(delta.mean()),
            improved=int((delta > 0).sum()),
            mse_delta=float(err.mean()),
            supported=passed,
        )
    for name, table in (
        ("dates", dates),
        ("annual", annual.reset_index()),
        ("groups", groups),
        ("group_means", stats.reset_index()),
        ("replication", review),
    ):
        table.to_csv(
            out / f"{name}.csv", mode="x", encoding="utf-8-sig", float_format="%.12g", index=False
        )
    result = dict(
        rows=int(groups.n.sum()), ties=int(groups.tie.sum()), decision=decision, **usage(started)
    )
    _write_new(out / "summary.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
