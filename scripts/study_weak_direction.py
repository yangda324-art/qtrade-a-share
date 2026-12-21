"""Read sealed development features, lock direction groups, then open gross labels."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

from scripts.study_margin_dev import ROOT, _write_new, archive, checked, fingerprint, limits, usage

PLAN = "d6bfdd50abce2b92793032ef7ddfd8342f5c53483dbe06d4b78c474514fbab00"
PRIOR = "a4e8f2a020ee96ea0fb9ba080cbd460ce8927539742256203048cdf8fd0fb1f5"
ARCHIVE = ROOT / "data/research"
FILES = [
    "scripts/study_weak_direction.py",
    "src/qtrade/strategies/research_weak_direction.py",
    "src/qtrade/backtest/weak_direction.py",
    "src/qtrade/strategies/research_asymmetric_volume.py",
    "src/qtrade/strategies/research_volume_stability.py",
    "src/qtrade/strategies/research_volatility.py",
    "src/qtrade/backtest/turnover_alpha.py",
    "src/qtrade/backtest/volume_stability.py",
]


def run(out: Path) -> None:
    limits()
    started = time.monotonic()
    import pandas as pd

    from qtrade.backtest.weak_direction import check_sample, evaluate, summarize
    from qtrade.strategies.research_weak_direction import formation

    if out.exists():
        raise FileExistsError(out)
    checked(ROOT / "research/ashare_weak_direction_v1/PLAN.md", PLAN)
    prior = ARCHIVE / "ashare_asymmetric_volume_v1"
    base = ARCHIVE / "ashare_volume_stability_v1"
    meta = json.loads(checked(prior / "protocol.json", PRIOR))
    original = json.loads(checked(base / "protocol.json", meta["prior"]))
    for protocol in (meta, original):
        if not protocol["historical_only"] or protocol["cutoff"] != "2022-12-30":
            raise ValueError("Unexpected sample cutoff")
    source = json.loads(
        gzip.decompress(checked(prior / "formation.json.gz", meta["formation_sha256"]))
    )
    locked = {d: formation(pd.DataFrame(**v["panel"])) for d, v in source.items()}
    del source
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
            cutoff=meta["cutoff"],
            formation_sha256=pin,
            labels=meta["labels"],
        ),
    )
    print("Locked", len(locked), pin, flush=True)
    locked = json.loads(gzip.decompress(checked(out / "formation.json.gz", pin)))
    labels = json.loads(gzip.decompress(checked(base / "periods.json.gz", meta["labels"])))
    records = evaluate(locked, labels, original["horizons"])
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
