"""Offline Phase 10. Reuse sealed Phase 9 scores without fitting or rescreening."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qtrade.backtest import negative_screen as ns
from scripts import study_neutral_target as prev

NAME = "ashare_negative_screen_v1"
PLAN = prev.PLAN.parent.parent / NAME / "PLAN.md"
PIN = "1554fef7c3c22fa7e525fb2ed5c5e3fef867a0ca0947888252a905dab877a37f"
PARENT = "02e89edf34699e12e6d10d66b5666866da10b97403d15b87108a35b67695ca8d"
OUT = prev.OUT.parent / NAME
LIQUIDITY = ["Amount_Mean_20D", "ILLIQ_20D"]
f = prev.f


def seal(out: Path, dates: pd.DataFrame, plans: dict, locked: dict) -> str:
    stamps = {}
    schedules = {y: {m: {} for m in ("base", "screen")} for y in plans}
    folder = out / "members"
    folder.mkdir()
    for row in dates.itertuples(index=False):
        d = row.signal
        source = locked["signals"][d]
        with np.load(
            f.checked(prev.OUT / "predictions" / (d + ".npz"), source["file"]), allow_pickle=False
        ) as z:
            codes, cells, size = z["codes"], z["cells"], z["size"]
            scores = z["scores"][:, locked["columns"].index("new_ridge")]
        design = prev.nt.design(codes, size)
        if not np.array_equal(design[:, :15].argmax(axis=1), cells):
            raise ValueError("Unexpected size cells")
        w = ns.groups(scores)
        if row.scheduled:
            for model, names in ns.portfolios(codes, scores, cells).items():
                schedules[d[:4]][model][d] = names
        file = folder / (d + ".npz")
        with file.open("xb") as stream:
            np.savez_compressed(stream, codes=codes, weight=w, size=size)
        stamps[d] = f.raw.fingerprint(file)
    for year, account in schedules.items():
        prior = plans[year]["ridge"]
        for schedule in account.values():
            if set(schedule) != {k for k, v in prior.items() if v}:
                raise ValueError("Not the original rebalance dates")
            schedule.update({k: [] for k, v in prior.items() if not v})
    return prev.rh.save(
        out / "lock.json",
        dict(
            parent=PARENT,
            plan=PIN,
            model="new_ridge",
            signals=stamps,
            plans=schedules,
            controls=LIQUIDITY,
        ),
    )


def study(out: Path) -> None:
    start = time.monotonic()
    f.checked(PLAN, PIN)
    f.checked(prev.PLAN, prev.PIN)
    audit = json.loads(f.checked(prev.OUT / "audit.json", PARENT).read_text())
    for path in (Path(prev.__file__), Path(prev.nt.__file__)):
        f.checked(path, audit["sources"][path.name])
    locked = json.loads(f.checked(prev.OUT / "lock.json", audit["lock"]).read_text())
    dates, inputs, plans = prev.calendar()
    if (
        locked["plan"] != prev.PIN
        or sorted(locked["signals"]) != dates.signal.tolist()
        or any(locked["signals"][d]["source"] != inputs[d]["digest"] for d in dates.signal)
    ):
        raise ValueError("Changed source calendar")
    catalog = f.dev.roll.base.inputs()[2].factor.tolist()
    ix = [catalog.index(c) for c in LIQUIDITY]
    digest = seal(out, dates, plans, locked)
    print("Sealed memberships & conditional plans:", digest, f.stage.usage(start), flush=True)
    stamps = json.loads(f.checked(out / "lock.json", digest).read_text())["signals"]
    baseline = pd.read_csv(f.checked(prev.OUT / "daily.csv", audit["files"]["daily.csv"]))
    base = baseline[(baseline.model == "ridge") & (baseline.version == "new")].set_index("signal")
    rows = []
    for row in dates.itertuples(index=False):
        d = row.signal
        with np.load(
            f.checked(out / "members" / (d + ".npz"), stamps[d]), allow_pickle=False
        ) as saved:
            codes, weight = saved["codes"], saved["weight"]
            z = prev.nt.design(codes, saved["size"])
        path = f.checked(prev.p.PANEL / (d + ".npz"), locked["signals"][d]["source"])
        with np.load(path, allow_pickle=False) as panel:
            if not np.array_equal(codes, panel["codes"]):
                raise ValueError("Label order mismatch")
            result = ns.measure(weight, z, panel["ranks"][:, ix], panel["gross"])
        ref = base.loc[d]
        if (
            abs(result["style_low"] - ref.g5) > 1e-10
            or result["labels"] != ref.labels
            or result["n"] != ref.n
            or ref.entry != row.entry
            or ref.exit != row.exit
            or ref.scheduled != row.scheduled
            or ref.cohort != row.cohort
        ):
            raise ValueError("Phase 9 G5 or calendar not reproduced: " + d)
        rows.append(dict(**row._asdict(), **result))
    daily = pd.DataFrame(rows)
    summary, verdict = ns.assess(daily)
    daily.to_csv(out / "daily.csv", index=False, mode="x")
    summary.to_csv(out / "summary.csv", index=False, mode="x")
    usage = f.stage.usage(start)
    prev.rh.save(
        out / "audit.json",
        dict(
            parent=PARENT,
            plan=PIN,
            lock=digest,
            usage=usage,
            results=verdict,
            files={p.name: f.raw.fingerprint(p) for p in out.glob("*.csv")},
            sources={
                p.name: f.raw.fingerprint(p)
                for p in (
                    Path(__file__),
                    Path(ns.__file__),
                    Path(prev.fm.__file__),
                    Path(prev.nt.__file__),
                )
            },
        ),
    )
    print(
        "Passed:",
        verdict["passed"],
        "Failed:",
        [k for k, v in verdict["checks"].items() if not v],
        usage,
    )


if __name__ == "__main__":
    prev.prior.run.limits()
    if OUT.exists():
        raise FileExistsError(OUT)
    with tempfile.TemporaryDirectory(dir=OUT.parent) as tmp:
        study(Path(tmp))
        Path(tmp).rename(OUT)
