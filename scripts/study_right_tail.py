"""Offline audit of archived large-return events. No training or account replay."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

from scripts.study_batch_swing import ROOT, _write_new, archive, checked, fingerprint, limits, usage

PIN = "4c490efa6404066687399c2a56faa39e92ac7bb20e0379ad0c4cea9f51c76b23"
PRIOR = ROOT / "data/research/ashare_peak_volume_v1"
INPUTS = {
    "protocol.json": "c098364dadb7193672dcb8d93d087d69058e9644bcae72777ed642e0a9416de9",
    "training.json": "6286f9fc63986d5b9d5b0e30a529e830a6033c0ca9cd1a998841632335e3f627",
    "periods.json.gz": "d6b43706fdc77873e3bc78f99e5150bddccd13c1d02bcb2b8a096192f9a0a413",
    "forecasts.json": "312db31a6d8115c6d0ec38404ec8d904e34bd471ae233d27ac58c764397c7bf7",
}
SHARED = [
    "src/qtrade/strategies/research_peak_volume.py",
    "src/qtrade/backtest/volatility_alpha.py",
    "src/qtrade/backtest/turnover_alpha.py",
]


def run(out: Path) -> None:
    limits()
    started = time.monotonic()
    from qtrade.backtest.right_tail import EXCLUDED, diagnostics, evaluate
    from qtrade.strategies.research_peak_volume import COLS

    checked(ROOT / "research/ashare_right_tail_v1/PLAN.md", PIN)
    raw = {name: checked(PRIOR / name, digest) for name, digest in INPUTS.items()}
    old = json.loads(raw["protocol.json"])
    forecast = json.loads(raw["forecasts.json"])
    code = fingerprint(
        ["scripts/study_right_tail.py", "src/qtrade/backtest/right_tail.py", *SHARED]
    )
    if (
        old["cutoff"] != "2024-12-31"
        or old["historical_only"] is not True
        or old["feature_order"] != COLS
        or forecast["sha256"] != INPUTS["periods.json.gz"]
        or any(old["code"][file] != code[file] for file in SHARED)
    ):
        raise ValueError("Unexpected source study or implementation")
    records = json.loads(gzip.decompress(raw["periods.json.gz"]))
    case = records["2023"]["2023-11-23"]
    if (
        EXCLUDED not in case["interaction"]["target"]
        or case["future"][case["codes"].index(EXCLUDED)] < 1
    ):
        raise ValueError("Missing original outlier")
    events = evaluate(records, forecast["plans"], json.loads(raw["training.json"])["beta"])
    stats = diagnostics(events)
    out.mkdir(parents=True, exist_ok=False)
    _write_new(
        out / "protocol.json",
        dict(
            historical_only=True,
            blind=False,
            cutoff=old["cutoff"],
            plan=PIN,
            inputs=INPUTS,
            code=code,
            excluded=EXCLUDED,
        ),
    )
    digest = archive(out / "events.json.gz", events)
    stats.update(
        events_sha256=digest, usage=usage(started), classifier_fitted=False, accounts_replayed=False
    )
    _write_new(out / "summary.json", stats)
    print("Consider classifier:", stats["consider_classifier"], stats["tests"], stats["usage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
