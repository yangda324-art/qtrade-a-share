"""Offline 200-stock activity dispersion study; no trading or outside data."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np

from qtrade.backtest.market_concentration import evaluate, risk_label, sufficient, windows
from qtrade.data.research_smc_inputs import SOURCES, file_hash
from qtrade.data.research_smc_probe import sessions
from qtrade.strategies.research_market_concentration import formation
from scripts.study_margin_dev import (
    CAL,
    ROOT,
    _write_new,
    archive,
    checked,
    fingerprint,
    history,
    limits,
    usage,
)
from scripts.study_size_review import PANEL

PLAN = "3205f7a91babf3b847e9a494cff8b3bda814f0f33d363eb6fae6bde2f2d39ef3"
FILES = [
    "src/qtrade/strategies/research_market_concentration.py",
    "src/qtrade/backtest/market_concentration.py",
    "scripts/study_market_concentration.py",
] + [
    "scripts/study_margin_dev.py",
    "scripts/collect_size_transfer.py",
    "src/qtrade/data/research_smc_search_inputs.py",
]


def prepare(folder: Path, days: list[str], proof: dict) -> None:
    start = time.monotonic()
    if folder.exists():
        raise FileExistsError(folder)
    tape, _, _, _, market, original = history(days)
    names = sorted(set().union(*(tape[d] for d in days)))
    if len(names) != 200 or len(original) != 100 or not original.issubset(names):
        raise ValueError("Unexpected source cohorts")
    signals = {}
    for t in windows(days):
        j = days.index(t)
        signals[t] = formation(days[j - 24 : j + 1], tape, market, names, original)
    if not sufficient(signals):
        raise ValueError("Insufficient history")
    folder.mkdir(parents=True, exist_ok=False)
    pin = archive(folder / "signals.json.gz", signals)
    _write_new(folder / "protocol.json", dict(proof=proof, signals=pin, usage=usage(start)))
    print(len(signals), pin, usage(start))


def score(folder: Path, days: list[str], proof: dict) -> None:
    start = time.monotonic()
    protocol = json.loads((folder / "protocol.json").read_bytes())
    if protocol["proof"] != proof:
        raise ValueError("Frozen inputs or code changed")
    if (folder / "periods.json.gz").exists() or (folder / "summary.json").exists():
        raise FileExistsError(folder)
    signals = json.loads(gzip.decompress(checked(folder / "signals.json.gz", protocol["signals"])))
    schedule = windows(days)
    if sorted(signals) != list(schedule) or not sufficient(signals):
        raise ValueError("Wrong signal calendar")
    raw = json.loads(checked(ROOT / SOURCES["benchmarks"], proof["benchmark"]))
    records = [r for r in raw["series"]["sh000300"] if r["date"] <= days[-1]]
    if [r["date"] for r in records] != days:
        raise ValueError("Unexpected CSI 300 calendar")
    closes = {r["date"]: r["close"] for r in records}
    last = ""
    for t, dates in schedule.items():
        if not (last <= dates[0] and t < dates[0] < dates[-1] < "2023" and t[:4] == dates[-1][:4]):
            raise ValueError("Overlapping or unbounded target")
        prices = np.asarray([closes[d] for d in dates], dtype=float)
        signals[t].update(entry=dates[0], exit=dates[-1], **risk_label(prices))
        last = dates[-1]
    summary = evaluate(signals)
    summary.update(
        periods=archive(folder / "periods.json.gz", signals), usage=usage(start), replayed=False
    )
    _write_new(folder / "summary.json", summary)
    print(summary["passed"], summary["checks"], summary["usage"])


if __name__ == "__main__":
    limits()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "score"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checked(ROOT / "research/ashare_market_concentration_v1/PLAN.md", PLAN)
    calendar = sessions(json.loads(checked(ROOT / SOURCES["calendar"], CAL)))
    provenance = dict(
        code=fingerprint(FILES),
        plan=PLAN,
        calendar=CAL,
        panel=PANEL,
        benchmark=file_hash(ROOT / SOURCES["benchmarks"]),
    )
    (prepare if args.stage == "prepare" else score)(
        args.output, [d for d in calendar if d < "2023"], provenance
    )
