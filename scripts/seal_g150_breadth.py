"""Freeze every signal and budget before viewing any new account."""

import gc
import json
import tempfile
import time
from pathlib import Path

import pandas as pd

from qtrade.strategies import research_g150_breadth as breadth
from scripts import attribute_g150_common as study
from scripts.attribute_g150_common import (
    EPISODE,
    OUT,
    PIN,
    PLAN,
    attribution,
    base,
    checked,
    fingerprint,
    r,
    save,
    usage,
)

EPISODE_SHA = "eab55c2f17496712810c649ebb3c94a66abb531003ef1a827fd4c28b6d8ce214"
SEALED = OUT / "signals"


def gate() -> None:
    checked(PLAN, PIN)
    proof = json.loads(checked(EPISODE / "audit.json", EPISODE_SHA).read_text())
    for mod in (attribution, study):
        p = Path(mod.__file__)
        checked(p, proof["code"][p.name])
    for name, h in proof["files"].items():
        checked(EPISODE / name, h)
    if not (
        proof["plan"] == PIN
        and proof["proceed"]
        and attribution.market_dominates(pd.read_csv(EPISODE / "summary.csv"))
    ):
        raise ValueError("Breadth rule not authorized by episode")


def seal() -> None:
    r.old.limits()
    start = time.monotonic()
    gate()
    if SEALED.exists():
        raise FileExistsError(SEALED)
    plans = base.inputs()["plans"]
    _, stamps = r.study.frozen()
    rows, targets = [], {}
    for year, plan in plans.items():
        p, events, _, _ = r.annual(year)
        notices = {k: e["notice"] for k, e in events.items()}
        targets[year] = dict(weights={}, caps={})
        for d, cs in plan.items():
            if not cs:
                continue
            codes, ids = study.universe(p, d, stamps[d])
            if cs != stamps[d]["heads"]["G150"] or len(set(cs)) != 20:
                raise ValueError("Roster mismatch")
            past = breadth.trailing(p, ids, d, notices)
            metrics = breadth.budget(past)
            targets[year]["weights"][d] = dict.fromkeys(cs, metrics["weight"])
            targets[year]["caps"][d] = metrics["cap"]
            j = p.dates.index(d)
            rows.append(dict(signal=d, start=p.dates[j - 20], execution=p.dates[j + 1], **metrics))
        del p, events
        gc.collect()
        print(year, usage(start), flush=True)
    if len(rows) != 30:
        raise ValueError("Unexpected number of signals")
    dates = pd.DataFrame(rows)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        root = Path(tmp)
        dates.to_csv(root / "breadth.csv", index=False)
        digest = save(
            root / "targets.json",
            dict(
                plan=PIN,
                episode=EPISODE_SHA,
                weights=targets,
                code={p.name: fingerprint(p) for p in (Path(__file__), Path(breadth.__file__))},
                csv=fingerprint(root / "breadth.csv"),
                scope=base.ESTIMATES,
                usage=usage(start),
            ),
        )
        root.rename(SEALED)
    print(dates.loc[dates.alert].to_string(index=False))
    print(digest)


if __name__ == "__main__":
    seal()
