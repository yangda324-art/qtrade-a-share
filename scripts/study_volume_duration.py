"""Offline development-only test of consecutive abnormal volume after the first crossing."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

from scripts.study_margin_dev import (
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
from scripts.study_weak_direction import ARCHIVE, PRIOR

PLAN = "88962341e7f150e9e8e7c27189ed240aa68bc571de1a18d92ae7858d693702a1"
FILES = [
    "scripts/study_volume_duration.py",
    "src/qtrade/strategies/research_volume_duration.py",
    "src/qtrade/backtest/volume_duration.py",
    "src/qtrade/backtest/volume_stability.py",
]


def run(out: Path) -> None:
    limits()
    started = time.monotonic()
    import pandas as pd

    from qtrade.backtest.volume_duration import check_sample, evaluate, summarize
    from qtrade.backtest.volume_stability import windows
    from qtrade.strategies.research_volume_duration import formation

    if out.exists():
        raise FileExistsError(out)
    checked(ROOT / "research/ashare_volume_duration_v1/PLAN.md", PLAN)
    prior = ARCHIVE / "ashare_asymmetric_volume_v1"
    base = ARCHIVE / "ashare_volume_stability_v1"
    meta = json.loads(checked(prior / "protocol.json", PRIOR))
    original = json.loads(checked(base / "protocol.json", meta["prior"]))
    days, caps, _ = schedule()
    horizons = windows(days, caps)
    for protocol in (meta, original):
        if (
            not protocol["historical_only"]
            or protocol["cutoff"] != days[-1]
            or fingerprint(list(protocol["code"])) != protocol["code"]
        ):
            raise ValueError("Prior study changed")
    if horizons != original["horizons"]:
        raise ValueError("Development calendar changed")
    source = json.loads(
        gzip.decompress(checked(prior / "formation.json.gz", meta["formation_sha256"]))
    )
    tape, _, actions, *_ = history(days)
    locked = {}
    for t in horizons:
        j = days.index(t)
        panel = pd.DataFrame(**source[t]["panel"])
        if panel.index.tolist() != sorted(caps[t]):
            raise ValueError("Universe changed")
        locked[t] = formation(days[j - 240 : j + 1], tape, actions, panel)
    del source, tape
    check_sample(locked)
    out.mkdir(parents=True, exist_ok=False)
    pin = archive(out / "formation.json.gz", locked)
    _write_new(
        out / "protocol.json",
        dict(
            plan=PLAN,
            code=fingerprint(FILES),
            prior=PRIOR,
            historical_only=True,
            cutoff=days[-1],
            formation_sha256=pin,
            labels=meta["labels"],
        ),
    )
    print("Locked", len(locked), pin, flush=True)
    locked = json.loads(gzip.decompress(checked(out / "formation.json.gz", pin)))
    labels = json.loads(gzip.decompress(checked(base / "periods.json.gz", meta["labels"])))
    records = evaluate(locked, labels, horizons)
    summary = summarize(records)
    summary.update(
        formation_sha256=pin,
        periods_sha256=archive(out / "periods.json.gz", records),
        replayed=False,
        usage=usage(started),
    )
    _write_new(out / "summary.json", summary)
    print(summary["passed"], summary["checks"], summary["usage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
