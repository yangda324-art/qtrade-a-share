"""Phase 7 offline volatility gate. Forecasts are committed before opening labels."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from qtrade.backtest import ashare_vol_target as bt
from scripts import explore_fixed_validation as ex
from scripts import study_ashare_timing as t
from scripts.vol_workspace import OUT, PATCH, PIN, PLAN, rh

p = t.p
f = rh.f
TIMING = "e69defb30dae48b7e292af4ae4f2413c46f4e3e55429cb070944b8f8c8f853dc"


def predictions() -> pd.DataFrame:
    frozen = json.loads(f.checked(t.OUT / "audit.json", TIMING).read_text())

    def read(name: str) -> pd.DataFrame:
        path = f.checked(t.OUT / name, frozen["files"][name])
        return pd.read_csv(path, float_precision="round_trip")

    train = read("development.csv")
    test = pd.concat([read(y + "_signals.csv") for y in p.YEARS], ignore_index=True)
    if len(train) != 93 or len(test) != 120 or frozen["plan"] != t.PIN:
        raise ValueError("Changed Phase 6 sample")
    return bt.forecasts(train, test)


def rosters(year: str) -> dict:
    if year == "2024":
        _, plans = ex.plans()
        plans["ols"] = json.loads((f.OUT / "replay" / "ols_start.json").read_text())["plan"]
    else:
        plans = rh.read_plans(year)
    return {m: plans[m] for m in bt.MODELS}


def measure(panel: f.stage.Panel, row: object, plans: dict, info: dict) -> dict:
    d = row.signal
    with np.load(f.checked(p.PANEL / (d + ".npz"), info["digest"]), allow_pickle=False) as z:
        codes, gross = z["codes"], z["gross"]
    state, j, ids = t.features(panel, d, info["exit"], codes, set())
    if (
        state["entry"] != row.entry
        or info["exit"] != row.exit
        or abs(state["volatility"] * bt.SCALE - row.forecast) > 1e-12
    ):
        raise ValueError("Historical input mismatch " + d)
    w = slice(j + 1, j + 22)
    paths = bt.open_paths(panel.bars[ids, w], panel.cash[ids, w], panel.multiplier[ids, w], gross)
    risk, n = bt.realized(paths, 1)
    out = dict(actual=risk, universe=len(ids), labels=n)
    if row.scheduled:
        positions = {c: i for i, c in enumerate(codes)}
        for m in bt.MODELS:
            target = plans[m][d]
            if len(target) != 20 or len(set(target)) != 20:
                raise ValueError("Unexpected frozen basket")
            sub = paths[[positions[c] for c in target]]
            out[m], out[m + "_count"] = bt.realized(sub, 18)
    return out


def run(out: Path) -> dict:
    start = time.monotonic()
    f.checked(PLAN, PIN)
    pred = predictions()
    pred.to_csv(out / "forecast.csv", index=False, mode="x")
    raw = json.loads(f.checked(p.OUT / "study" / "audit.json", t.HISTORY).read_text())["inputs"]
    if sorted(raw) != pred.signal.tolist():
        raise ValueError("Changed label calendar")
    panel = p.h.sources()[0]
    observations = []
    for year in p.YEARS:
        if year == "2026":
            del panel
            panel = p.y.inputs()[0]
        plans = rosters(year)
        section = pred[pred.signal.str.startswith(year)]
        scheduled = set(section.loc[section.scheduled, "signal"])
        if any({d for d, c in plan.items() if c} != scheduled for plan in plans.values()):
            raise ValueError("Rebalance drift")
        for row in section.itertuples():
            observations.append(measure(panel, row, plans, raw[row.signal]))
        print(year, len(section), f.stage.usage(start), flush=True)
    frame = pd.concat([pred, pd.DataFrame(observations)], axis=1)
    summary, gate = bt.evaluate(frame)
    frame.to_csv(out / "volatility.csv", index=False, mode="x")
    summary.to_csv(out / "summary.csv", mode="x")
    gate.update(
        plan=PIN,
        phase6=TIMING,
        phase5=t.HISTORY,
        usage=f.stage.usage(start),
        sources={s.name: f.raw.fingerprint(s) for s in (Path(__file__), Path(bt.__file__), PATCH)},
        files={s.name: f.raw.fingerprint(s) for s in sorted(out.glob("*.csv"))},
    )
    rh.save(out / "audit.json", gate)
    return gate


def main() -> None:
    sys.addaudithook(f.stage._no_network)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    if any(
        os.environ.get(k) != "1"
        for k in (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
    ):
        raise RuntimeError("Single-thread math required")
    if OUT.exists():
        raise FileExistsError(OUT)
    with tempfile.TemporaryDirectory(dir=OUT.parent) as tmp:
        trial = Path(tmp)
        gate = run(trial)
        if OUT.exists():
            raise FileExistsError(OUT)
        trial.rename(OUT)
        print("Forecast gate:", gate["passed"], gate["checks"])


if __name__ == "__main__":
    main()
