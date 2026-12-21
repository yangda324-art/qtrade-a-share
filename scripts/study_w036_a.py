"""Offline fixed 2 x 2 study of W036 A. No portfolio, price requests, or rule changes."""

from __future__ import annotations

import argparse
import hashlib
import io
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
from qtrade.strategies.research_w036_a import historical_responses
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

PLAN = "1bba1c61feaab7d38cdc250ba15c1045e408533c5170ebcd7982c2fabc2b5905"
REFERENCE = "7943914968d29f2e33fd19013a3f24ce5b6d629352193b599d83e4aae1a5943a"
CASES = ("A00", "A10", "A01", "A11")


def reaction(relative: np.ndarray, returns: np.ndarray) -> dict:
    """Piecewise slopes after removing stock and day means in a balanced panel."""
    if (
        relative.shape != returns.shape
        or relative.ndim != 2
        or not np.isfinite(relative).all()
        or not np.isfinite(returns).all()
    ):
        raise ValueError("Require balanced observations")
    d = relative - 1
    block = np.stack((np.maximum(d, 0), np.minimum(d, 0), returns), axis=-1)
    within = (
        block
        - block.mean(axis=0, keepdims=True)
        - block.mean(axis=1, keepdims=True)
        + block.mean(axis=(0, 1))
    )
    high, low, y = within.reshape(-1, 3).T
    coefs, _, rank, _ = np.linalg.lstsq(np.column_stack([high, low]), y, rcond=None)
    if rank != 2:
        raise ValueError("Unidentified asymmetry")
    up, down = float(coefs[0] * 1000), float(-coefs[1] * 1000)
    return dict(
        high_n=int((d > 0).sum()),
        low_n=int((d < 0).sum()),
        flat_n=int((d == 0).sum()),
        up10_bp=up,
        down10_bp=down,
        asymmetry_bp=up + down,
    )


def diagnostics(
    scores: pd.DataFrame,
    parts: pd.DataFrame,
    z: pd.DataFrame,
    y: pd.Series,
    original: set,
    ref: pd.Series,
) -> tuple[list[dict], dict]:
    if (
        len(y) != ref.n
        or not scores.index.equals(parts.index)
        or not scores.A00.rank().equals((-parts.A).rank())
    ):
        raise ValueError("Changed original A or universe")
    controls = pd.concat([z, parts.drop(columns="A")], axis=1)
    results = []
    for name in CASES:
        single = partial(scores[name], y, z)
        ic = partial(scores[name], y, controls)
        row = dict(
            variant=name,
            single=single,
            ic=ic,
            rank_agreement=float(scores[name].rank().corr(scores.A00.rank())),
        )
        if name in ("A00", "A11"):
            h = partial(scores[name + "_high"], y, controls)
            low = partial(scores[name + "_low"], y, controls)
            row.update(
                high_only=h,
                low_only=low,
                high_contribution=(h + ic - low) / 2,
                low_contribution=(low + ic - h) / 2,
            )
        results.append(row)
    if not np.allclose(
        [results[0]["single"], results[0]["ic"]], [ref.single, ref.unique_ic], atol=1e-10, rtol=0
    ):
        raise ValueError("W036 A statistics changed")
    old = scores.index.isin(original)
    pool = {}
    for name, mask in (("original", old), ("expansion", ~old)):
        pool[name] = partial(scores.loc[mask, "A00"], y[mask], controls.loc[mask])
        pool[name + "_n"] = int(mask.sum())
    return results, pool


def annual(panel: pd.DataFrame) -> pd.DataFrame:
    values = panel.pivot(index="day", columns="variant", values="ic").sort_index()
    if (
        values.shape != (11, 4)
        or set(values) != set(CASES)
        or panel.day.str[:4].nunique() != 1
        or not np.isfinite(values.to_numpy()).all()
    ):
        raise ValueError("Incomplete year")
    summary = panel.groupby("variant")[
        [
            "single",
            "ic",
            "rank_agreement",
            "high_only",
            "low_only",
            "high_contribution",
            "low_contribution",
        ]
    ].mean()
    summary["positive"] = (values > 0).sum()
    summary["without_best"] = (values.sum() - values.max()) / 10
    diffs = values.subtract(values.A00, axis=0).drop(columns="A00")
    p = dict(
        zip(
            diffs.columns,
            block_probabilities(diffs.to_numpy(), simultaneous=False).tolist(),
            strict=True,
        )
    )
    summary["gain"] = values.mean() - values.A00.mean()
    summary["gain_p"] = pd.Series(p)
    summary["holm"] = pd.Series(holm(p))
    summary["eligible"] = (
        (summary.ic >= 0.03)
        & (summary.positive >= 7)
        & (summary.without_best > 0)
        & (summary.gain > 0)
        & (summary.holm <= 0.10)
    )
    return summary.loc[list(CASES)]


def reactions_by_year(daily: pd.DataFrame) -> pd.DataFrame:
    stats = []
    probs = {}
    for year, part in daily.groupby("year"):
        ordered = part.sort_values("day")
        v = ordered.asymmetry_bp.to_numpy()[:, None]
        probs[year] = float(block_probabilities(v, simultaneous=True)[0])
        stats.append(
            dict(
                year=year,
                **ordered[["up10_bp", "down10_bp", "asymmetry_bp", "original", "expansion"]]
                .mean()
                .to_dict(),
                **ordered[["high_n", "low_n", "flat_n"]].sum().to_dict(),
            )
        )
    result = pd.DataFrame(stats).set_index("year")
    result["p_two_sided"] = pd.Series(probs)
    result["holm"] = pd.Series(holm(probs))
    return result


def gap_bounds(panel: pd.DataFrame) -> tuple[float, float]:
    means = []
    for year in ("2021", "2022"):
        values = (
            panel.loc[(panel.year == year) & (panel.variant == "A00")]
            .sort_values("day")
            .ic.to_numpy()
        )
        means.append(
            np.array([np.delete(values, np.s_[i : i + 2]).mean() for i in range(0, 11, 2)])
        )
    gaps = means[1][:, None] - means[0]
    return float(gaps.min()), float(gaps.max())


def collect(db: sqlite3.Connection, ref: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    days, caps, _ = schedule()
    tape, events, actions, endings, _, original = history(days)
    terms = defaultdict(list)
    for e in events:
        terms[e["code"]].append(e)
    rows, daily = [], []
    for year in ("2021", "2022"):
        for t in grid(days, caps, year)[:-1:2]:
            i = days.index(t)
            if i < 240 or days[i + 21][:4] != year:
                raise ValueError("Unexpected horizon")
            fields = ",".join(["W036", *BASE])
            x = pd.read_sql_query(
                f"SELECT code,{fields} FROM exposures WHERE day=? ORDER BY code",
                db,
                params=(t,),
                index_col="code",
            )
            past = days[i - 240 : i + 1]
            parts = reconstruct(past, x.W036, tape, actions).dropna()
            features = historical_responses(past, parts.index, tape, actions)
            price_response = reaction(features.relative, features.intraday)
            z = styles(x.loc[parts.index], caps[t], t)
            y, _, _ = _labels(list(parts.index), days[i : i + 22], tape, terms, endings)
            obs, pools = diagnostics(features.scores, parts, z, y, original, ref.loc[t])
            rows.extend(dict(day=t, year=year, n=len(y), **row) for row in obs)
            daily.append(dict(day=t, year=year, n=len(y), **pools, **price_response))
    return pd.DataFrame(rows), pd.DataFrame(daily)


def run(out: Path) -> None:
    limits()
    started = time.monotonic()
    checked(ROOT / "research/ashare_w036_a_v1/PLAN.md", PLAN)
    with ATLAS.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != PIN:
            raise ValueError("Unexpected atlas")
    ref = pd.read_csv(
        io.BytesIO(checked(ROOT / "data/research/ashare_w036_v1/dates.csv", REFERENCE))
    )
    ref = ref.loc[ref.term == "A"].set_index("day")
    if not ref.index.is_unique or len(ref) != 22:
        raise ValueError("Expected 22 distinct reference dates")
    out.mkdir(parents=True, exist_ok=False)
    files = FILES + ["scripts/study_w036_a.py", "src/qtrade/strategies/research_w036_a.py"]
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
        panel, daily = collect(db, ref)
    summary = pd.concat({k: annual(v) for k, v in panel.groupby("year")}, names=["year", "variant"])
    responses = reactions_by_year(daily)
    passed = summary.groupby("variant").eligible.all()
    asym = bool((responses.holm <= 0.1).all() and responses.asymmetry_bp.prod() > 0)
    for name, table in (
        ("dates", panel),
        ("annual", summary.reset_index()),
        ("reactions", daily),
        ("reaction_summary", responses.reset_index()),
    ):
        table.to_csv(
            out / f"{name}.csv", encoding="utf-8-sig", index=False, mode="x", float_format="%.12g"
        )
    report = dict(
        signals=len(daily),
        rows=int(daily.n.sum()),
        supported=list(passed.index[passed]),
        asymmetry_supported=asym,
        leave_block_out_gap=gap_bounds(panel),
        **usage(started),
    )
    _write_new(out / "summary.json", report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
