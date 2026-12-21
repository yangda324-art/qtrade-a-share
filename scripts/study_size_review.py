"""Offline Phase 8: preflight, then four one-shot account replays."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from hashlib import sha256
from pathlib import Path

from scripts.collect_size_review import LIST_HASH, OUT, PHASE7, PLAN_HASH, histories
from scripts.run_size_portfolios import ROOT, _write_new, archive, checked, inputs, limits, usage

PANEL = "93650b34f708a8c83e1f70dde2216207f253df4c066bdc6e0ca255a5421a06ec"


def prepare() -> tuple:
    from qtrade.backtest.size_review import make_plans
    from qtrade.data.research_smc_search_inputs import load_prefix
    from qtrade.strategies.research_swing import HISTORY

    equity, meta = histories()
    source = json.loads(checked(ROOT / "data/research/ashare_swing_v3/protocol.json", PANEL))
    if source["periods"]["review"] != ["2024-01-02", "2024-12-31"]:
        raise ValueError("Wrong review period")
    frames, events, endings, calendar, market = load_prefix(ROOT, source, "review")
    if set(frames) != set(inputs()[0]):
        raise ValueError("Original 100-stock universe required")
    days = calendar[calendar.index("2024-01-02") :]
    tape = {d: {} for d in calendar[-len(days) - HISTORY :]}
    ex = {(e["code"], e["ex_date"]) for e in events}
    for code in sorted(frames):
        previous = None
        for row in frames[code].to_dict("records"):
            d = row["session_date"]
            if (
                previous is not None
                and (code, d) not in ex
                and abs(row["preclose"] - previous) > 0.011
            ):
                raise ValueError(f"Unexplained reference change {code} {d}")
            if d in tape:
                tape[d][code] = row
            previous = row["close"]
    symbols = sorted(frames)
    del frames
    plans, snapshots = make_plans(tape, calendar, events, endings, market, symbols, equity)
    files = [
        "scripts/collect_size_review.py",
        "scripts/study_size_review.py",
        "src/qtrade/data/research_size_review.py",
        "src/qtrade/backtest/size_review.py",
        "src/qtrade/data/research_smc_search_inputs.py",
    ]
    protocol = dict(
        phase7=PHASE7,
        plan=PLAN_HASH,
        required=LIST_HASH,
        panel=PANEL,
        code={p: sha256((ROOT / p).read_bytes()).hexdigest() for p in files},
        equity=meta,
        days=days,
        plans=plans,
    )
    return protocol, snapshots, tape, events, endings, calendar, ex


def run(out: Path, preflight: bool) -> None:
    limits()
    started = time.monotonic()
    from qtrade.backtest.size_review import NAMES, evaluate, reconcile
    from qtrade.backtest.swing_runoff import replay_reserved

    protocol, snapshots, tape, events, endings, calendar, ex = prepare()
    days = protocol["days"]
    count = sum(map(len, snapshots.values()))
    if count != 2068 or len(snapshots) != 23:
        raise ValueError("Unexpected size coverage")
    print(len(days), "sessions", len(snapshots), "signals", count, "eligible snapshots", flush=True)
    protocol["snapshot_sha256"] = sha256(json.dumps(snapshots, sort_keys=True).encode()).hexdigest()
    if preflight:
        out.mkdir(parents=True, exist_ok=False)
        archive(out / "size.json.gz", snapshots)
        _write_new(out / "protocol.json", protocol)
        print("frozen", usage(started))
        return
    if json.loads((out / "protocol.json").read_bytes()) != protocol:
        raise ValueError("Protocol drift since preflight")
    if json.loads(gzip.decompress((out / "size.json.gz").read_bytes())) != snapshots:
        raise ValueError("Snapshot drift since preflight")
    accounts = out / "accounts"
    accounts.mkdir(exist_ok=False)
    saved = {}
    for k in NAMES:
        for version in ("original", "stagger"):
            name = f"{k}_{version}"
            stats, ledger = replay_reserved(
                tape,
                events,
                endings,
                calendar,
                days[0],
                days[-1],
                protocol["plans"][k],
                staggered_entry=version == "stagger",
            )
            saved[name] = archive(accounts / f"{name}.json.gz", dict(stats=stats, ledger=ledger))
            print(name, len(ledger["marks"]), stats.get("invalid", "settled"), flush=True)
    _write_new(out / "digests.json", saved)

    results = {}
    for k in NAMES:
        pair = {}
        runoff = None
        for version in ("original", "stagger"):
            name = f"{k}_{version}"
            record = json.loads(gzip.decompress(checked(accounts / f"{name}.json.gz", saved[name])))
            ledger = record["ledger"]
            if ledger["schedule"] != protocol["plans"][k] or (
                runoff is not None and ledger["runoff"] != runoff
            ):
                raise ValueError("Calendar or targets changed")
            runoff = ledger["runoff"]
            pair[version] = reconcile(record["stats"], ledger, days, tape, ex, version == "stagger")
        results[k] = pair | dict(
            runoff=runoff, decision=evaluate(pair["original"], pair["stagger"])
        )
        print(k, results[k]["decision"])
    metrics = usage(started)
    _write_new(out / "summary.json", dict(arms=results, usage=metrics))
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "review")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--run", action="store_true")
    args = parser.parse_args()
    run(args.output, args.preflight)
