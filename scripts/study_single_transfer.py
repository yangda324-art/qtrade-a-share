"""Seal all four Phase 16 base scores before opening later outcomes."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qtrade.backtest import single_transfer as metrics
from qtrade.strategies import research_fixed_models as fm
from qtrade.strategies.research_neutral_target import membership
from qtrade.strategies.research_size_forward import size_ranks
from scripts import build_base_forward_ranks as prior
from scripts import rolling_panel as p
from scripts import study_ashare_vol as vol

NAME = "ashare_single_transfer_v1"
OUT = prior.OUT.parent / NAME
PLAN = prior.raw.ROOT / "research" / NAME / "PLAN.md"
PIN = "e10b9de5cdecc88f105c2416d7b641ae1df7104a4add8b9ce6a3ace8389163e0"
MODEL = "46e87bfb15921c5ff72881ebbe4e5d41b03010801844a7d5ac58834bc0ff35d5"
CATALOG = "60a7fc0571befea5ce2b681083c69ae02ac489e1fdc88a34641be76b4434d7a1"
checked = p.f.checked
fingerprint = prior.raw.fingerprint
save = vol.rh.save


def inputs() -> tuple:
    checked(PLAN, PIN)
    record = json.loads(checked(prior.OUT / "frozen" / "models.json", MODEL).read_text())
    models = [m for m in record["models"] if m["kind"] == "base" and m["arm"] in "ABCD"]
    weights = np.array([m["coef"][0] for m in models])
    if (
        record["last_train_exit"] >= "2023"
        or [m["names"] for m in models] != [[k] for k in prior.BASES]
        or np.sign(weights).tolist() != [1, 1, -1, 1]
    ):
        raise ValueError("Wrong source models")
    names = pd.read_csv(checked(p.roll.base.src.RANKS / "catalog.csv", CATALOG)).factor.tolist()
    indices = [names.index(c) for c in prior.BASES[2:]]
    history = json.loads(checked(p.OUT / "study" / "audit.json", vol.t.HISTORY).read_text())
    audit = json.loads(checked(vol.t.OUT / "audit.json", vol.TIMING).read_text())
    clocks = []
    for year in metrics.PERIODS:
        name = year + "_signals.csv"
        clocks.append(
            pd.read_csv(
                checked(vol.t.OUT / name, audit["files"][name]),
                usecols=["signal", "entry", "exit", "cohort", "scheduled"],
            )
        )
    dates = pd.concat(clocks, ignore_index=True)
    metrics.validate_calendar(dates)
    if (
        history["plan"] != p.PIN
        or sorted(history["inputs"]) != dates.signal.tolist()
        or audit["plan"] != vol.t.PIN
        or dates.exit.max() != "2026-09-24"
    ):
        raise ValueError("Calendar mismatch")
    return dates, history["inputs"], indices, weights


def score_day(size: np.ndarray, volume_ranks: np.ndarray, weights: np.ndarray) -> np.ndarray:
    # Stored size columns are increasing standardized ranks. Re-rank after
    # the common VWAP filter and reverse only the two capitalization columns.
    ranks = np.column_stack([size_ranks(size), volume_ranks])
    n = (ranks > 0).sum(axis=0)
    if (
        not np.array_equal(n * (n + 1), ranks.sum(axis=0))
        or (n < 0.95 * len(size)).any()
        or np.any(ranks > 2 * n)
        or (np.ptp(ranks, axis=0) == 0).any()
    ):
        raise ValueError("Unexpected single-factor inputs")
    return fm.matrix(ranks) * weights


def seal(out: Path, start: float) -> None:
    dates, sources, ix, weights = inputs()
    builder = fingerprint(Path(p.__file__))
    stamps = {}
    for row in dates.itertuples(index=False):
        d = row.signal
        info = sources[d]
        if info["exit"] != row.exit or info["builder"] != builder or info["signal"] != d:
            raise ValueError("Unverified signal " + d)
        with np.load(checked(p.PANEL / (d + ".npz"), info["digest"]), allow_pickle=False) as z:
            codes = z["codes"]
            if len(codes) != info["count"] or len(codes) != len(set(codes)):
                raise ValueError("Bad roster")
            scores = score_day(z["size"], z["ranks"][:, ix], weights)
        heads = {
            k: codes[membership(codes, x)].tolist()
            for k, x in zip(prior.BASES, scores.T, strict=True)
        }
        path = out / (d + ".npz")
        with path.open("xb") as stream:
            np.savez(stream, codes=codes, scores=scores)
        stamps[d] = dict(heads=heads, source=info["digest"], sha=fingerprint(path))
        prior.guard(start)
    dates.to_csv(out / "clock.csv", mode="x", index=False)
    save(
        out / "lock.json",
        dict(
            plan=PIN,
            models=MODEL,
            factors=prior.BASES,
            weights=weights.tolist(),
            catalog=CATALOG,
            dates=fingerprint(out / "clock.csv"),
            signals=stamps,
            study=fingerprint(Path(__file__)),
            metrics=fingerprint(Path(metrics.__file__)),
            usage=prior.guard(start),
        ),
    )


def locked() -> tuple:
    folder = OUT / "sealed"
    doc = json.loads((folder / "lock.json").read_text())
    checked(PLAN, PIN)
    if (
        doc["plan"] != PIN
        or doc["models"] != MODEL
        or doc["factors"] != prior.BASES
        or doc["study"] != fingerprint(Path(__file__))
        or doc["metrics"] != fingerprint(Path(metrics.__file__))
    ):
        raise ValueError("Score protocol drift")
    dates = pd.read_csv(checked(folder / "clock.csv", doc["dates"]))
    metrics.validate_calendar(dates)
    if sorted(doc["signals"]) != dates.signal.tolist():
        raise ValueError("Incomplete seals")
    return dates, doc["signals"]


def evaluate(out: Path, start: float) -> None:
    dates, stamps = locked()
    history = []
    for row in dates.itertuples(index=False):
        d = row.signal
        info = stamps[d]
        with np.load(checked(OUT / "sealed" / (d + ".npz"), info["sha"]), allow_pickle=False) as z:
            codes, scores = z["codes"], z["scores"]
        heads = [membership(codes, col) for col in scores.T]
        if [codes[h].tolist() for h in heads] != [info["heads"][k] for k in prior.BASES]:
            raise ValueError("Changed top 20")
        with np.load(checked(p.PANEL / (d + ".npz"), info["source"]), allow_pickle=False) as z:
            if not np.array_equal(codes, z["codes"]):
                raise ValueError("Changed roster")
            y = z["gross"]
        for k, x, head in zip(prior.BASES, scores.T, heads, strict=True):
            history.append(dict(**row._asdict(), factor=k, **metrics.measure(x, head, y)))
        prior.guard(start)
    daily = pd.DataFrame(history)
    tables = []
    findings = {}
    for k in prior.BASES:
        summary, findings[k] = metrics.summarize(daily.loc[daily.factor == k])
        tables.append(summary.assign(factor=k))
        print(k, findings[k], flush=True)
    daily.to_csv(out / "daily.csv", mode="x", index=False)
    pd.concat(tables, ignore_index=True).to_csv(out / "summary.csv", mode="x", index=False)
    save(
        out / "audit.json",
        dict(
            plan=PIN,
            lock=fingerprint(OUT / "sealed" / "lock.json"),
            results=findings,
            files={f.name: fingerprint(f) for f in out.glob("*.csv")},
            usage=prior.guard(start),
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    jobs = {"sealed": seal, "prediction": evaluate}
    parser.add_argument("stage", choices=jobs)
    stage = parser.parse_args().stage
    prior.inputs.offline()
    start = time.monotonic()
    dest = OUT / stage
    OUT.mkdir(exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=OUT) as folder:
        out = Path(folder) / stage
        out.mkdir()
        jobs[stage](out, start)
        out.rename(dest)
    print(stage, prior.guard(start))


if __name__ == "__main__":
    main()
