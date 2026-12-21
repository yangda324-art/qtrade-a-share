"""Reproduce, then stress the 2022 forecasts of the fixed Phase 2 baseline."""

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

from qtrade.backtest.baseline_robustness import (
    SIZES,
    decide,
    panel_stats,
    stratified,
    stress,
    summarize,
)
from qtrade.backtest.turnover_alpha import _labels
from qtrade.strategies.research_w036 import reconstruct
from qtrade.strategies.research_w036_e import TERMS, design, positions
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
from scripts.study_w036_e import forecast_stats, predict

PLAN = "f23ca77b79322bbc97551dcda4f4d6f86fafe4d885dbc35d22087ae9186e5310"
SOURCE = ROOT / "data/research/ashare_w036_e_v1"
PINS = {
    "protocol.json": "e4dd515ccd91a9509d99f8a3b03ba51ea57fe260f1e21cb2190a861c2f9f46c0",
    "frozen.json": "965b43d04ff3c0816a0aa15ffe07256c2d32500f55aa3eb62dec084449ce4a8a",
    "replication.csv": "74fb90738c22773aa046cf2fef262738368f176574144e537cc3b8fec98da168",
    "groups.csv": "3d107cc7ff66e425fcdb931fbef47ae3b931572fbc9779f235a0267a00b29e29",
}
FILES = [
    "scripts/study_baseline_robustness.py",
    "src/qtrade/backtest/baseline_robustness.py",
    "src/qtrade/backtest/core_screen.py",
    "scripts/study_w036_e.py",
]


def locked_inputs() -> tuple[dict, pd.DataFrame]:
    blobs = {k: checked(SOURCE / k, v) for k, v in PINS.items()}
    protocol = json.loads(blobs["protocol.json"])
    if (protocol["atlas"], protocol["calendar"], protocol["cap"]) != (PIN, CAL, CAP):
        raise ValueError("Changed Phase 2 source")
    if fingerprint(list(protocol["files"])) != protocol["files"]:
        raise ValueError("Changed Phase 2 calculations")
    coef = json.loads(blobs["frozen.json"])["base"]
    if len(coef) != 18 or set(coef).intersection(TERMS):
        raise ValueError("Expected baseline only")
    ref = pd.read_csv(io.BytesIO(blobs["replication.csv"]), index_col="day")[
        ["base_ic", "base_mse"]
    ]
    counts = pd.read_csv(io.BytesIO(blobs["groups.csv"]), index_col="day")["n"]
    return {"base": coef}, ref.join(counts, validate="one_to_one")


def verify(pred: pd.DataFrame, y: pd.Series, ref: pd.Series) -> None:
    stats = forecast_stats(pred, y)
    if len(y) != ref.n or not np.allclose(
        [stats["base_ic"], stats["base_mse"]], [ref.base_ic, ref.base_mse], atol=1e-10, rtol=0
    ):
        raise ValueError("Failed to reproduce frozen forecast")


def collect(db: sqlite3.Connection, model: dict, ref: pd.DataFrame) -> tuple:
    days, caps, _ = schedule()
    dates = grid(days, caps, "2022")[:-1:2]
    if dates != ref.index.tolist() or len(dates) != 11:
        raise ValueError("Changed review clock")
    tape, events, actions, endings, _, original = history(days)
    terms = defaultdict(list)
    for e in events:
        terms[e["code"]].append(e)
    rows, bands, audit = defaultdict(list), [], {}
    for t in dates:
        i = days.index(t)
        past = days[i - 240 : i + 1]
        horizon = days[i : i + 22]
        if len(past) != 241 or len(horizon) != 22 or not horizon[-1].startswith("2022-"):
            raise ValueError("Invalid review window")
        fields = ",".join(["W036", *BASE])
        x = pd.read_sql_query(
            f"SELECT code,{fields} FROM exposures WHERE day=? ORDER BY code",
            db,
            params=(t,),
            index_col="code",
        )
        parts = reconstruct(past, x.W036, tape, actions).dropna()
        price, _ = positions(past, parts.index, tape, actions)
        z = styles(x.loc[parts.index], caps[t], t)
        features = design(price, z, parts)
        pred = predict(features, model)
        y, flags, count = _labels(list(parts.index), horizon, tape, terms, endings)
        verify(pred, y, ref.loc[t])
        frame = z[list(SIZES)].assign(score=pred.base, outcome=y)
        old = frame.index.isin(original)
        for scope, subset in (
            ("all", frame),
            ("original", frame.loc[old]),
            ("expansion", frame.loc[~old]),
        ):
            rows[scope].append(dict(day=t, **panel_stats(subset)))
        for key in SIZES:
            overall, details = stratified(frame, key)
            rows["matched_" + key].append(dict(day=t, **overall))
            bands.extend(dict(day=t, size=key, **item) for item in details)
        audit[t] = dict(n=len(y), entry=horizon[1], exit=horizon[-1], flags=flags, actions=count)
    return {key: pd.DataFrame(v) for key, v in rows.items()}, pd.DataFrame(bands), audit


def run(out: Path) -> None:
    limits()
    started = time.monotonic()
    checked(ROOT / "research/ashare_baseline_robustness_v1/PLAN.md", PLAN)
    with ATLAS.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != PIN:
            raise ValueError("Unexpected factor atlas")
    model, ref = locked_inputs()
    out.mkdir(parents=True, exist_ok=False)
    _write_new(
        out / "protocol.json", dict(plan=PLAN, pins=PINS, atlas=PIN, files=fingerprint(FILES))
    )
    with closing(sqlite3.connect(ATLAS.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        panels, bands, audit = collect(db, model, ref)
    stats = pd.DataFrame.from_dict({k: summarize(v) for k, v in panels.items()}, orient="index")
    stats.index.name = "scope"
    drops = stress({k: panels[k] for k in ("all", "original", "expansion")})
    result = decide(panels["all"], stats, drops)
    daily = pd.concat(panels, names=["scope", "row"]).reset_index(level="scope")
    for name, table in (
        ("summary", stats.reset_index()),
        ("dates", daily),
        ("deletions", drops),
        ("bands", bands),
    ):
        table.to_csv(
            out / (name + ".csv"), mode="x", index=False, encoding="utf-8-sig", float_format="%.12g"
        )
    _write_new(out / "audit.json", audit)
    result.update(usage(started))
    _write_new(out / "result.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
