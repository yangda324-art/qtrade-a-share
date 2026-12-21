"""Offline, single-candidate development study with two matched volume controls."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

from scripts.study_margin_dev import (
    CAL,
    CAP,
    ROOT,
    _write_new,
    archive,
    checked,
    fingerprint,
    history,
    limits,
    schedule,
    usage,
)
from scripts.study_size_review import PANEL

PLAN = "fd78ef262c3c53f4090ec54e28a137e119834c265d31c64485ea60777dfe032e"
PRIOR = ROOT / "data/research/ashare_volume_stability_v1"
PROTOCOL = "25861c76932f015fd0e5f9bd5dbc43f2b4c7b28086116694c72b05e9f192c0f6"
LABELS = "44826a605f2086904f70fd1987213eff36278b5d08120d6138d2f06823594236"
FILES = [
    "scripts/study_asymmetric_volume.py",
    "src/qtrade/strategies/research_asymmetric_volume.py",
    "src/qtrade/backtest/asymmetric_volume.py",
]


def run(out: Path) -> None:
    limits()
    started = time.monotonic()
    import pandas as pd

    from qtrade.backtest.asymmetric_volume import evaluate, summarize
    from qtrade.backtest.volume_stability import windows
    from qtrade.strategies.research_asymmetric_volume import formation

    if out.exists():
        raise FileExistsError(out)
    checked(ROOT / "research/ashare_asymmetric_volume_v1/PLAN.md", PLAN)
    old = json.loads(checked(PRIOR / "protocol.json", PROTOCOL))
    days, caps, _ = schedule()
    horizons = windows(days, caps)
    if (
        (old["calendar"], old["caps"], old["panel"]) != (CAL, CAP, PANEL)
        or old["cutoff"] != days[-1]
        or old["horizons"] != horizons
        or fingerprint(list(old["code"])) != old["code"]
    ):
        raise ValueError("Control panel protocol changed")
    controls = json.loads(
        gzip.decompress(checked(PRIOR / "formation.json.gz", old["formation_sha256"]))
    )
    tape, _, actions, *_ = history(days)
    locked = {}
    for t in horizons:
        j = days.index(t)
        prior = pd.DataFrame(**controls[t]["panel"])
        if prior.index.tolist() != sorted(caps[t]):
            raise ValueError("Stock selection changed")
        x = formation(days[j - 240 : j + 1], tape, actions, prior)
        target = x["score"].sort_index().nlargest(20).index.tolist()
        locked[t] = dict(panel=x.to_dict(orient="split"), target=target)

    del controls, tape
    out.mkdir(parents=True, exist_ok=False)
    pin = archive(out / "formation.json.gz", locked)
    _write_new(
        out / "protocol.json",
        dict(
            plan=PLAN,
            code=fingerprint(FILES),
            prior=PROTOCOL,
            labels=LABELS,
            cutoff=days[-1],
            historical_only=True,
            formation_sha256=pin,
        ),
    )
    print("Locked", len(locked), pin, flush=True)
    del locked
    sealed = json.loads(gzip.decompress(checked(out / "formation.json.gz", pin)))
    labels = json.loads(gzip.decompress(checked(PRIOR / "periods.json.gz", LABELS)))
    records = evaluate(sealed, labels, horizons)
    stats = summarize(records)
    stats.update(
        formation_sha256=pin,
        periods_sha256=archive(out / "periods.json.gz", records),
        replayed=False,
        usage=usage(started),
    )
    _write_new(out / "summary.json", stats)
    print(stats["passed"], stats["checks"], stats["usage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
