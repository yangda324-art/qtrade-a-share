"""Phase 7: two offline replays with only a next-session entry remainder."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from hashlib import sha256
from pathlib import Path

from scripts.run_size_portfolios import ROOT, _write_new, archive, checked, limits, load_data, usage
from scripts.study_size_robustness import OLD
from scripts.study_size_robustness import PINS as BASE

PLAN = ROOT / "research/size_stagger_v1/PLAN.md"
PINS = {
    "plan": "ea8efe781396417ceb925a0adcd812be1eb62d5f2a63aabfb716c189ff4c7461",
    "prior": "4db0d85508152c1f2d362ee3d86f03ee47eb010e7688992d154f5544fec0c4f1",
    "base": BASE["summary"],
}
NAMES = ("small_total", "small_float")


def run(out: Path) -> None:
    limits()
    start = time.monotonic()
    from qtrade.backtest.size_portfolios import FIRST, LAST, finish
    from qtrade.backtest.size_robustness import audit as audit_original
    from qtrade.backtest.size_stagger import audit, checks
    from qtrade.backtest.swing_runoff import replay_reserved

    checked(PLAN, PINS["plan"])
    prior = json.loads(checked(OLD.parent / "size_robustness_v1/protocol.json", PINS["prior"]))
    files = [*prior["code"], "scripts/study_size_stagger.py", "src/qtrade/backtest/size_stagger.py"]
    hashes = {p: sha256((ROOT / p).read_bytes()).hexdigest() for p in files}
    changed = {p for p, h in prior["code"].items() if h != hashes[p]}
    if changed - {"src/qtrade/backtest/swing_study.py", "src/qtrade/backtest/swing_runoff.py"}:
        raise ValueError("Inputs, strategy or fees changed")
    arms = json.loads(checked(OLD / "summary.json", PINS["base"]))["arms"]
    tape, events, endings, _, equity = load_data()
    calendar = sorted(tape)
    days = calendar[calendar.index(FIRST) :]
    if len(days) != 727 or days[-1] != LAST or len(equity) != 100:
        raise ValueError("Wrong dates or universe")
    ex = {(e["code"], e["ex_date"]) for e in events}
    originals = {}
    results = {}
    for k in NAMES:
        base = arms[k]
        raw = checked(OLD / f"{k}.json.gz", base["ledger_sha256"])
        old = json.loads(gzip.decompress(raw))
        if [m["date"] for m in old["marks"]] != days or len(old["schedule"]) != 73:
            raise ValueError("Wrong original calendar")
        originals[k] = old
        original = audit_original(old, base, tape, ex, 1)["concentration"]
        results[k] = dict(base=base, original=original)

    out.mkdir(parents=True, exist_ok=False)
    _write_new(
        out / "protocol.json", dict(pins=PINS, code=hashes, names=NAMES, historical_only=True)
    )
    for k in NAMES:
        stats, ledger = replay_reserved(
            tape,
            events,
            endings,
            calendar,
            FIRST,
            LAST,
            originals[k]["schedule"],
            staggered_entry=True,
        )
        digest = archive(out / f"{k}.json.gz", ledger)
        _write_new(out / f"{k}.json", dict(stats=stats, ledger_sha256=digest))
        print(k, len(ledger["marks"]), stats.get("invalid", "settled"))

    for k, row in results.items():
        saved = json.loads((out / f"{k}.json").read_bytes())
        ledger = json.loads(gzip.decompress(checked(out / f"{k}.json.gz", saved["ledger_sha256"])))
        row.update(ledger_sha256=saved["ledger_sha256"], adopt=False)
        if any(ledger[key] != originals[k][key] for key in ("schedule", "runoff")):
            raise ValueError("Target list or exit policy changed")
        new = finish(saved["stats"], ledger, days)
        row["stagger"] = new
        if "invalid" in new:
            continue
        diag = audit(ledger, new, tape, ex)
        row["audit"] = diag
        row["checks"] = checks(
            row["base"], new, row["original"]["top"]["3"], diag["concentration"]["top"]["3"]
        )
        row["adopt"] = all(row["checks"].values())
        print(k, row["checks"], "adopt", row["adopt"])
    metrics = usage(start)
    _write_new(out / "summary.json", dict(arms=results, usage=metrics))
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
