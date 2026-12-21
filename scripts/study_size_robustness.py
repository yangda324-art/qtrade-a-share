"""Two historical cost stress runs on frozen target lists; no strategy search."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from hashlib import sha256
from pathlib import Path

from scripts.run_size_portfolios import ROOT, _write_new, archive, checked, limits, load_data, usage

PLAN = ROOT / "research/size_robustness_v1/PLAN.md"
OLD = ROOT / "data/research/size_portfolios_v1"
PINS = {
    "protocol": "210a7b1d28e786482b7e9eff66e928763a63eeb2c0a2b92952fa6f869d7fdd4b",
    "summary": "3c2de2e596652686fc3130c6a3f50e3498e3c04bfcefd048495a5dd3356aabaa",
    "plan": "b8eed7d665988c65eae6e06c027aa75de0e400da77e9acb25b498a1d75133a29",
}
SCENARIO_FILES = {
    "src/qtrade/execution/historical_swing.py",
    "src/qtrade/backtest/swing_study.py",
    "src/qtrade/backtest/swing_runoff.py",
}


def run(out: Path) -> None:
    limits()
    start = time.monotonic()
    from qtrade.backtest.size_portfolios import FIRST, LAST, finish
    from qtrade.backtest.size_robustness import audit
    from qtrade.backtest.swing_runoff import replay_reserved

    checked(PLAN, PINS["plan"])
    old = json.loads(checked(OLD / "protocol.json", PINS["protocol"]))
    arms = json.loads(checked(OLD / "summary.json", PINS["summary"]))["arms"]
    files = [
        *old["code"],
        "scripts/study_size_robustness.py",
        "src/qtrade/backtest/size_robustness.py",
    ]
    hashes = {f: sha256((ROOT / f).read_bytes()).hexdigest() for f in files}
    if any(hashes[f] != h for f, h in old["code"].items() if f not in SCENARIO_FILES):
        raise ValueError("Inputs or strategy changed")
    tape, events, endings, _, _ = load_data()
    ex = {(e["code"], e["ex_date"]) for e in events}
    calendar = sorted(tape)
    days = calendar[calendar.index(FIRST) :]
    if len(days) != 727 or days[-1] != LAST:
        raise ValueError("Out of window")
    out.mkdir(parents=True, exist_ok=False)
    _write_new(out / "protocol.json", dict(pins=PINS, code=hashes, original=old["code"]))
    results = {}
    for k in ("small_total", "small_float"):
        source = arms[k]
        base = json.loads(gzip.decompress(checked(OLD / f"{k}.json.gz", source["ledger_sha256"])))
        if [m["date"] for m in base["marks"]] != days or len(base["schedule"]) != 73:
            raise ValueError("Different baseline dates")
        original = audit(base, source, tape, ex, 1)
        stats, ledger = replay_reserved(
            tape, events, endings, calendar, FIRST, LAST, base["schedule"], cost_multiplier=2
        )
        digest = archive(out / f"{k}_double.json.gz", ledger)
        if ledger["schedule"] != base["schedule"] or ledger["runoff"] != base["runoff"]:
            raise ValueError("Target or liquidation calendar changed")
        stress = finish(stats, ledger, days)
        diag = audit(ledger, stress, tape, ex, 2) if "invalid" not in stress else None
        results[k] = dict(
            original=original,
            base=source,
            stress=stress,
            stress_check=diag,
            fixed_fills_net=round(source["net"] - source["total_cost"], 2),
            ledger_sha256=digest,
        )
        print(k, stress.get("invalid", "settled"), len(ledger["marks"]))
    metrics = usage(start)
    _write_new(out / "summary.json", dict(arms=results, usage=metrics))
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
