"""Phase 4: run only the prespecified 18 vs 14 comparison, with no network or trading."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from qtrade.backtest.baseline_diagnosis import YEARS
from qtrade.backtest.baseline_robustness import panel_stats
from qtrade.backtest.baseline_simplification import (
    compare,
    eligible,
    evaluate,
    geometry,
    locked_pair,
    yearly,
)
from qtrade.backtest.turnover_alpha import _labels
from scripts import study_baseline_diagnosis as prior
from scripts.study_core_screen import ROOT, _write_new, checked, fingerprint, limits, usage

PLAN = "c5d0d25b146468d52df1743440c228b38be89d2312cd74ffdae06921686a5810"
PHASE3 = ROOT / "data/research" / prior.STUDY
PROTOCOL = "f72f2c34424a94d72c762f7f2c7664d9dc226f27b085d5aa45e9f278b5f547f4"
PAIRS = "6c3ea7e3cb549b27cec3cad4072c4263a209dc92506576383fcf84504bc3d9b6"
WEIGHTS = "233686fda3ab0a81d9909aada8cbfd09197763b978fe39f815a761b2d697e784"
FILES = [
    "src/qtrade/backtest/baseline_simplification.py",
    "scripts/study_baseline_simplification.py",
]


def inputs() -> tuple:
    checked(ROOT / "research/ashare_baseline_simplification_v1/PLAN.md", PLAN)
    meta = json.loads(checked(PHASE3 / "protocol.json", PROTOCOL))
    previous, ref = prior.locked_inputs()
    models = locked_pair(previous["base"])
    if (
        meta["weights"] != models["base"]
        or meta["cutoff"] != "2023-12-29"
        or meta["files"] != fingerprint(prior.FILES)
        or hashlib.sha256(json.dumps(models["simple"], sort_keys=True).encode()).hexdigest()
        != WEIGHTS
    ):
        raise ValueError("Frozen model or input code changed")
    table = pd.read_csv(io.BytesIO(checked(PHASE3 / "paired_dates.csv", PAIRS)))
    paired = table.loc[table["mask"] == "squares"].set_index("day")
    if len(paired) != 22 or not paired.index.is_unique:
        raise ValueError("Unexpected reference")
    return meta, models, ref, paired


def study(year: str, source: tuple, models: dict, ref: pd.DataFrame) -> tuple:
    days, caps, tape, terms, actions, endings, original = source
    if year not in ("2021", *YEARS) or days[-1] != "2023-12-29":
        raise ValueError("Development only")
    start = days.index(min(t for t in caps if t[:4] == year))
    clock = days[start : start + 221 : 10]
    if (
        start < 240
        or len(clock) != 23
        or not set(clock) <= set(caps)
        or days[start + 226][:4] != year
    ):
        raise ValueError("Incomplete annual schedule")
    rows = {k: defaultdict(list) for k in models}
    audit, diagnostics = {}, []
    for t in clock[:-1:2]:
        i = days.index(t)
        window = days[i : i + 22]
        x, sizes = prior._matrix(days[i - 240 : i + 1], caps[t], tape, actions)
        scores = prior.predict(x, models)
        removed = [k for k in models["base"] if k not in models["simple"]]
        effect = x[removed] @ pd.Series(models["base"])[removed]
        if not np.allclose(scores.base - scores.simple, effect, atol=1e-12, rtol=0):
            raise ValueError("Unexpected change beyond squares")
        for k, w in models.items():
            diagnostics.append(dict(day=t, model=k, **geometry(x[list(w)])))
        y, flags, n = _labels(list(x.index), window, tape, terms, endings)
        if not scores.index.equals(y.index) or not np.isfinite(y).all():
            raise ValueError("Outcome mismatch")
        if year == "2022":
            prior.verify(scores[["base"]], y, ref.loc[t])
        audit[t] = dict(n=len(y), entry=window[1], exit=window[-1], flags=flags, actions=n)
        for k in models:
            frame = sizes.assign(score=scores[k], outcome=y)
            values = {"all": panel_stats(frame)} if year == "2021" else evaluate(frame, original)
            for scope, stats in values.items():
                rows[k][scope].append(dict(day=t, **stats))
    if sum(a["n"] for a in audit.values()) != {"2021": 1881, "2022": 1935, "2023": 2003}[year]:
        raise ValueError("Changed annual sample")
    return (
        {k: {s: pd.DataFrame(v) for s, v in scopes.items()} for k, scopes in rows.items()},
        diagnostics,
        audit,
    )


def run(out: Path) -> None:
    limits()
    start = time.monotonic()
    meta, models, ref, paired = inputs()
    out.mkdir(exist_ok=False, parents=True)
    _write_new(
        out / "protocol.json",
        dict(
            plan=PLAN,
            previous=PROTOCOL,
            reference=PAIRS,
            cutoff=meta["cutoff"],
            prefix_sha256=meta["prefix_sha256"],
            models=models,
            files=fingerprint(FILES),
            refit=False,
        ),
    )
    source, digest = prior.load()
    if digest != meta["prefix_sha256"]:
        raise ValueError("Historical input prefix changed")
    reports, diagnostics, audit = {}, [], {}
    dates, summaries, drops, deltas = [], [], [], []
    for year in ("2021", *YEARS):
        panels, details, checks = study(year, source, models, ref)
        diagnostics.extend(details)
        audit.update(checks)
        for k, scopes in panels.items():
            for scope, f in scopes.items():
                dates.append(
                    f.assign(model=k, scope=scope, stage="fit" if year == "2021" else "development")
                )
        if year == "2021":
            continue
        diff, report = compare(
            panels["base"]["all"].set_index("day"),
            panels["simple"]["all"].set_index("day"),
            paired.loc[paired.index.str.startswith(year)],
        )
        deltas.append(diff.reset_index())
        for k, scopes in panels.items():
            table, stress, verdict = yearly(scopes, year)
            summaries.append(table.assign(year=year, model=k))
            drops.append(stress.assign(year=year, model=k))
            report[k] = verdict
        reports[year] = report
        print(year, report["simple"], report["relative"], flush=True)
    for name, tables in (
        ("dates", dates),
        ("summary", summaries),
        ("stress", drops),
        ("deltas", deltas),
    ):
        prior._save(out, name, pd.concat(tables, ignore_index=True))
    prior._save(out, "geometry", pd.DataFrame(diagnostics))
    _write_new(out / "audit.json", audit)
    result = dict(years=reports, fee_backtest_eligible=eligible(reports), **usage(start))
    _write_new(out / "result.json", result)
    print("Eligible for fee replay:", result["fee_backtest_eligible"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
