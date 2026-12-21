"""Phase 9: account for prediction-to-holding gaps without creating any new orders."""

from __future__ import annotations

import io
import json
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow as pa

from qtrade.backtest.elastic_conversion import (
    BUDGET,
    MISSING,
    STAGES,
    STEPS,
    WEIGHTS,
    attribute_leg,
    bridge,
    consistency,
    ideal_legs,
    ranking,
)
from qtrade.backtest.elastic_crossyear import MODELS
from scripts import study_elastic_selection as previous
from scripts.study_baseline_diagnosis import _save
from scripts.study_core_screen import ROOT, _write_new, checked, fingerprint, limits, usage

STUDY = "ashare_elastic_conversion_v1"
PLAN = "f5666c98286621739be1013a8806ff0a0e6fc820b833cff21228d53774b3b7b4"
PINS = {
    "protocol.json": "507bc1a042f810f81bd65aa6deb57785e3fb2f9a4ddf04607b2b391b4b024de3",
    "summary.json": "b538eeec9d7c7e7fd916e6d1006f714cff7372cfe837a31a93f70645b24580fd",
    "2023/periods.csv": "6e3cf97db815ec59da08d4f6074758a1f2c8ca213475950a4c699976678238a7",
    "2023/legs.csv": "63092d024409a06bd3b95df8bb00bf0fce03df85a816d8c2bbab1657414054fe",
    "2024/periods.csv": "d71e2d52fe6d22575f8d5842db1378b8d6287fe6ccf7c640989d119a1745eea9",
    "2024/legs.csv": "20849a361e8195273aa9a3dc0d097d65aaa0721216a210742cd111dba9c5a588",
}
YEARS = ("2023", "2024")


def inputs() -> tuple:
    checked(ROOT / "research" / STUDY / "PLAN.md", PLAN)
    saved = {k: checked(previous.DATA / previous.STUDY / k, h) for k, h in PINS.items()}
    protocol = json.loads(saved["protocol.json"])
    if (
        protocol["files"] != fingerprint(list(protocol["files"]))
        or protocol["plan"] != previous.PLAN
        or protocol["cutoff"] != "2024-12-31"
        or protocol["previous"] != previous.PINS
    ):
        raise ValueError("Phase 8 code or inputs changed")
    weights, signals = previous.locked_inputs()
    source, _ = previous.previous.source_data()
    return saved, weights, signals, source


def book_data(detail: pd.DataFrame, ledger: dict) -> tuple:
    positions = {}
    for key, g in detail.groupby(["date", "leg"]):
        if not g.code.is_unique or (g.basis <= 0).any() or g.signal.nunique() != 1:
            raise ValueError("Invalid held stock amounts")
        positions[key] = (
            g.signal.iloc[0],
            {r.code: (r.basis, (r.price + r.dividend) / r.basis) for r in g.itertuples()},
            g.tax.sum(),
            g.cost.sum(),
            g.net.sum(),
        )
    buys = defaultdict(list)
    for a in ledger["attempts"]:
        if a["side"] == "buy":
            buys[a["date"]].append(a)
    return positions, buys


def measure(
    signal: str,
    names: list[str],
    window: list[str],
    tape: dict,
    active: dict,
    book: tuple,
    reference: pd.DataFrame,
    m: str,
) -> pd.DataFrame:
    positions, buys = book
    older = positions.get((window[1], "night"))
    carry = set(older[1]).intersection(names) if older else set()
    blocked = {}
    rows = []
    for d, leg, ideal in ideal_legs(names, window, tape, active):
        # A failed buy at the open can only explain a gap from the day leg onward.
        if leg == "day":
            for a in buys[d]:
                if a["code"] not in names:
                    raise ValueError("Off-list buy")
                if a["quantity"]:
                    blocked.pop(a["code"], None)
                else:
                    blocked[a["code"]] = a["reason"]
        origin, actual, tax, cost, raw = positions[d, leg]
        if signal != origin:
            raise ValueError("Overlapping signals at open")
        ref = reference.loc[(signal, d, leg)]
        data = attribute_leg(ideal, actual, float(ref.common), carry, blocked)
        scale = ref.common / data["held"]
        data.update(tax=tax * scale, cost=cost * scale, raw=raw, net=raw * scale)
        if not np.allclose(
            [data["held"], data["gross"], data["net"], raw],
            [ref[m + "_" + k] for k in ("base", "gross", "net", "raw")],
            rtol=0,
            atol=1e-5,
        ):
            raise ValueError(f"Matched leg changed: {signal} {d} {leg} {m}")
        rows.append(dict(signal=signal, model=m, date=d, leg=leg, **data))
    return pd.DataFrame(rows)


def stages(year: str, source: tuple, weights: pd.DataFrame, signals: dict, saved: dict) -> tuple:
    _, _, tape, _, active, _, _ = source
    xs, plans, ys, windows, detail, _ = previous.reconcile(source, year, weights, signals)
    _, ref, ledgers = previous.history(year)
    if "scope" in ref:
        ref = ref[ref.scope == "all"]
    legs = (
        pd.read_csv(io.BytesIO(saved[f"{year}/legs.csv"]))
        .set_index(["signal", "date", "leg"])
        .sort_index()
    )
    old = pd.read_csv(io.BytesIO(saved[f"{year}/periods.csv"])).set_index("signal")
    if (
        len(legs) != 440
        or not legs.index.is_unique
        or (legs.common <= 0).any()
        or list(old.index) != list(xs)
    ):
        raise ValueError("Expected the Phase 8 common holding intervals")
    pieces = []
    frames = {}
    for m in MODELS:
        books = book_data(detail.loc[detail.model == m], ledgers[m])
        known = ref[ref.model == m].set_index("day")
        rows = []
        for d, x in xs.items():
            names = plans[m][d]
            score = pd.Series(signals["scores"][d][m]).loc[x.index]
            r = ranking(score, ys[d], names)
            if not np.allclose(
                [r["ic"], r["broad"] / BUDGET, r["target"] / BUDGET],
                [known.at[d, "ic"], known.at[d, "q5"], old.at[d, m]],
                rtol=0,
                atol=1e-10,
            ):
                raise ValueError("Ranking diagnostic changed")
            f = measure(d, names, windows[d], tape, active, books, legs, m)
            pieces.append(f)
            rows.append(dict(signal=d, **bridge(r, f)))
        frames[m] = pd.DataFrame(rows).set_index("signal")
    rows = pd.concat(pieces, ignore_index=True)
    for m, g in rows.groupby("model"):
        index = g.set_index(["signal", "date", "leg"]).sort_index().index
        if not index.equals(legs.index):
            raise ValueError(f"Incorrect intervals for {m}")
    delta = frames["elastic"] - frames["ols"]
    if not np.allclose(delta.target / BUDGET, old.spread, atol=1e-10, rtol=0) or not np.allclose(
        delta[["gross", "net", "unmatched", "tax", "cost"]].to_numpy(),
        old[["gross_delta", "matched", "unmatched", "tax", "cost"]].to_numpy(),
        atol=1e-5,
        rtol=0,
    ):
        raise ValueError("Unreconciled previous signal report")
    return frames, delta, rows


def diagnose(delta: pd.DataFrame, old: dict) -> dict:
    levels = {k: consistency(delta[k]) for k in ("ic", *STAGES)}
    drags = {k: consistency(delta[k], loss=True) for k in (*STEPS, "construction")}
    if (
        levels["target"]["stable"] != old["gates"]["spread"]
        or levels["net"]["stable"] != old["gates"]["matched"]
    ):
        raise ValueError("Previous verdict inconsistent with period contributions")
    return dict(
        levels=levels,
        drags=drags,
        paired=old["p"],
        target_pass=bool(levels["target"]["stable"] and old["p"] <= 0.10),
    )


def run() -> None:
    limits()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    start = time.monotonic()
    out = previous.DATA / STUDY
    if out.exists():
        raise FileExistsError(out)
    saved, weights, signals, source = inputs()
    old = json.loads(saved["summary.json"])["years"]
    summaries, segments, periods, annual = {}, [], [], []
    for year in YEARS:
        frames, delta, legs = stages(year, source, weights, signals[year], saved)
        summaries[year] = diagnose(delta, old[year])
        segments.append(legs)
        for label, rows in (frames | {"delta": delta}).items():
            periods.append(rows.reset_index().assign(model=label))
            avg = rows[["ic", "head_ic", "rest_ic", "pool"]].mean().to_dict()
            cash = (
                rows[[*STAGES, *STEPS, "construction", *MISSING.values(), *WEIGHTS, "unmatched"]]
                .sum()
                .to_dict()
            )
            annual.append(dict(year=year, model=label, **avg, **cash))
        print(year, "verified", usage(start), flush=True)
    recurring = [
        k
        for k in (*STEPS, "construction")
        if all(v["drags"][k]["stable"] for v in summaries.values())
    ]
    if not all(v["target_pass"] for v in summaries.values()):
        verdict = "target_already_unstable"
    elif not all(v["levels"]["net"]["stable"] for v in summaries.values()):
        verdict = "portfolio_stage"
    else:
        verdict = "stable_matched"
    out.mkdir(parents=True, exist_ok=False)
    _write_new(
        out / "protocol.json",
        dict(
            plan=PLAN,
            previous=PINS,
            cutoff="2024-12-31",
            account_replays=0,
            files=fingerprint(
                ["scripts/study_elastic_conversion.py", "src/qtrade/backtest/elastic_conversion.py"]
            ),
        ),
    )
    _save(out, "annual", pd.DataFrame(annual))
    _save(out, "periods", pd.concat(periods, ignore_index=True))
    _save(out, "segments", pd.concat(segments, ignore_index=True))
    _write_new(
        out / "summary.json",
        dict(years=summaries, recurring=recurring, verdict=verdict, **usage(start)),
    )
    print(verdict, recurring, usage(start))


if __name__ == "__main__":
    run()
