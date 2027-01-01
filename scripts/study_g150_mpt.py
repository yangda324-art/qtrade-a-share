"""Phase 21A: no order replay. Publish risk estimates before opening any trial."""

from __future__ import annotations

import gc
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qtrade.strategies import research_g150_mpt as risk
from scripts import replay_verified_transfer as r
from scripts.replay_verified_transfer import checked, fingerprint, save

dev = r.study.old.prior
NAME = "ashare_g150_mpt_v1"
PLAN = dev.raw.ROOT / "research" / NAME / "PLAN.md"
PIN = "041746de0e361dbbae69da6ef5e65b08735b13d7c48097fb3f07963403bceb2d"
ORIGIN = "c7c3923070d087ea1e471e46116b557f4d6232dac219a8136a7266044490175e"
OUT = r.OUT.parent / NAME
RISK = OUT / "risk"
BOOKS = OUT / "replay"


def usage(start: float) -> dict:
    used = dev.guard(start)
    if used["peak_rss_mib"] > 2048:
        raise MemoryError(used)
    return used


def development() -> list:
    meta = json.loads(checked(dev.RANKS / "manifest.json", ORIGIN).read_text())
    col = meta["names"].index("G150")
    panel, _, _ = dev.inputs.load(secondary=True)
    notices = {
        (e["code"], e["ex_date"]): e["announcement_date"]
        for e in dev.inputs.distributions(secondary=True)[0]
    }
    rows = []
    for d, h in sorted(meta["files"].items()):
        if not "2020" <= d[:4] <= "2023":
            raise ValueError("Outside development")
        with np.load(checked(dev.RANKS / (d + ".npz"), h), allow_pickle=False) as f:
            codes, ranks = f["codes"], f["ranks"][:, col]
            if not ranks.all():
                raise ValueError("Missing G150 rank")
            names = codes[np.lexsort((codes, ranks))[:20]].tolist()
        raw, info = risk.returns(panel, d, names, notices)
        _, _, est = risk.estimate(raw)
        rows.append(dict(signal=d, **info, **est))
    if len(rows) != 190:
        raise ValueError("Incorrect development coverage")
    return rows


def build() -> None:
    r.old.limits()
    start = time.monotonic()
    checked(PLAN, PIN)
    if RISK.exists():
        raise FileExistsError(RISK)
    history = development()
    gc.collect()
    print("development", len(history), usage(start), flush=True)
    plans = {y: a["G150"] for y, a in r.plans().items()}
    targets, rows, entries, arrays = {}, [], [], {}
    for year, plan in plans.items():
        panel, events, _, _ = r.annual(year)
        notices = {k: e["notice"] for k, e in events.items()}
        targets[year] = {k: {} for k in risk.ARMS}
        for day, names in plan.items():
            if not names:
                continue
            raw, info = risk.returns(panel, day, names, notices)
            weights, cov, est = risk.estimate(raw)
            rows.append(dict(year=year, signal=day, **info, **est))
            arrays[day + "_returns"] = raw
            if cov is not None:
                arrays[day + "_cov"] = cov
            for arm, w in weights.items():
                targets[year][arm][day] = dict(zip(names, w.tolist(), strict=True))
            for i, c in enumerate(names):
                entries.append(
                    dict(signal=day, code=c, rank=i + 1, **{k: w[i] for k, w in weights.items()})
                )
        del panel, events
        gc.collect()
        print(year, usage(start), flush=True)
    if len(rows) != 30 or sum(row["fallback"] for row in rows) > 3:
        raise ValueError("Insufficient history")
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        dest = Path(tmp)
        for name, records in [("development", history), ("windows", rows), ("weights", entries)]:
            pd.DataFrame(records).to_csv(dest / (name + ".csv"), index=False)
        np.savez_compressed(dest / "windows.npz", **arrays)
        save(dest / "targets.json", dict(plans=plans, weights=targets))
        print(
            save(
                dest / "audit.json",
                dict(
                    plan=PIN,
                    source=r.PREDICTION,
                    development=ORIGIN,
                    code={p.name: fingerprint(p) for p in (Path(__file__), Path(risk.__file__))},
                    files={p.name: fingerprint(p) for p in dest.iterdir()},
                    usage=usage(start),
                ),
            )
        )
        dest.rename(RISK)


if __name__ == "__main__":
    build()
