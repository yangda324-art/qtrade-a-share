"""Run the four frozen historical portfolios locally, with no downloads."""

from __future__ import annotations

import argparse
import csv
import json
import time
from hashlib import sha256
from pathlib import Path

from qtrade.data.research_amihud_size import share_events
from qtrade.data.research_size_portfolios import actions, delistings, market_prefix
from qtrade.data.research_smc_inputs import SOURCES
from qtrade.data.research_smc_search_inputs import EVENT_AUDIT
from scripts.collect_amihud_size import ROOT, batches, history, inputs, read_batch
from scripts.run_swing_study import _write_new, archive, checked, limits, usage

PLAN = ROOT / "research/size_portfolios_v1/PLAN.md"
SIZE = ROOT / "data/research/amihud_size_v1"
PINS = {
    "plan": "086111fe5d33fecbc3077d4ac8f239750292d9f68207affd0a773e2201bfa86d",
    "size_audit": "e31febd2ab6f7782631ac689bc114cccf573e3edb898637388a9a734f134f8c9",
    "size_train": "250214c188a5140b76dd49781e2a876dd2b72e6a71a4c7546e02b332258cce0f",
    "dated_actions_endings_index": "3a45169b6b9675a84c8eb1b70928b59871c2a30c9fff3ef634eba255c8e6a084",
}


def load_data() -> tuple:
    hashes, dates = inputs()
    raw_hashes = json.loads(checked(SIZE / "analysis/audit.json", PINS["size_audit"]))["raw_sha256"]
    equity = {}
    for i, codes in enumerate(batches(hashes)):
        key = f"shares/batch_{i:02}"
        data = read_batch(SIZE / key, codes, dates, True)
        if sha256(data).hexdigest() != raw_hashes[key]:
            raise ValueError("Changed equity history")
        equity.update(share_events(data, codes, dates))
    events = actions(ROOT / SOURCES["events"])
    endings = delistings(ROOT / EVENT_AUDIT)
    tape: dict[str, dict] = {}
    ex = {(e["code"], e["ex_date"]) for e in events}
    for c, h in hashes.items():
        previous = None
        for row in history(c, h):
            d = row["session_date"]
            if (
                previous is not None
                and (c, d) not in ex
                and abs(row["preclose"] - previous) > 0.011
            ):
                raise ValueError(f"Unexplained reference change {c} {d}")
            tape.setdefault(d, {})[c] = row
            previous = row["close"]
    market = market_prefix(ROOT / SOURCES["benchmarks"], sorted(tape))
    digest = sha256(json.dumps([events, endings, market], sort_keys=True, allow_nan=False).encode())
    if digest.hexdigest() != PINS["dated_actions_endings_index"] or set(equity) != set(hashes):
        raise ValueError("Calendar, actions or universe mismatch")
    return tape, events, endings, market, equity


def check_targets(schedules: dict) -> dict:
    training = json.loads(checked(SIZE / "analysis/train.json", PINS["size_train"]))["periods"]
    if len(training) != 48:
        raise ValueError("Unrecognized training panel")
    for p in training:
        d = p["date"]
        if len(schedules["baseline"][d]) != p["n"] or any(
            schedules[k][d] != p["stats"][k]["top"]
            for k in ("amihud", "small_total", "small_float")
        ):
            raise ValueError("Archived target mismatch: " + d)
    dates = sorted(schedules["baseline"])
    if len(dates) != 73 or dates[-2:] != ["2023-12-07", "2023-12-21"]:
        raise ValueError("Unexpected signal calendar")
    return {"targets_checked": len(training), "periods": len(dates) - 1, "exit": dates[-1]}


def run(out: Path | None) -> None:
    limits()
    start = time.monotonic()
    from qtrade.backtest.size_portfolios import FIRST, LAST, finish, plans
    from qtrade.backtest.swing_runoff import replay_reserved

    checked(PLAN, PINS["plan"])
    tape, events, endings, market, equity = load_data()
    schedules = plans(tape, events, endings, market, equity)
    preflight = check_targets(schedules)
    cal = sorted(tape)
    days = cal[cal.index(FIRST) :]
    print(preflight, len(days))
    if out is None:
        return
    files = [
        "scripts/run_size_portfolios.py",
        "scripts/collect_amihud_size.py",
        "src/qtrade/backtest/size_portfolios.py",
        "src/qtrade/backtest/swing_study.py",
        "src/qtrade/backtest/swing_runoff.py",
        "src/qtrade/strategies/research_size_portfolios.py",
        "src/qtrade/strategies/research_swing.py",
        "src/qtrade/data/research_size_portfolios.py",
        "src/qtrade/data/research_amihud_size.py",
        "src/qtrade/data/research_swing_prefix.py",
        "src/qtrade/execution/historical_account.py",
        "src/qtrade/execution/historical_swing.py",
        "src/qtrade/risk/research_rules.py",
    ]
    out.mkdir(parents=True, exist_ok=False)
    _write_new(
        out / "protocol.json",
        {
            "pins": PINS,
            "preflight": preflight,
            "code": {p: sha256((ROOT / p).read_bytes()).hexdigest() for p in files},
        },
    )
    results = {}
    with (out / "daily.csv").open("x", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["arm", "date", "net_assets", "cash", "market_value", "receivables", "tax_reserve"]
        )
        for k, schedule in schedules.items():
            result, ledger = replay_reserved(tape, events, endings, cal, FIRST, LAST, schedule)
            digest = archive(out / f"{k}.json.gz", ledger)
            stats = finish(result, ledger, days)
            results[k] = stats | {"ledger_sha256": digest}
            for m in ledger["marks"]:
                w.writerow(
                    [
                        k,
                        m["date"],
                        m["net_assets"],
                        m["cash"],
                        m["market_value"],
                        m["receivables"],
                        m["tax_reserve"],
                    ]
                )
            print(k, stats.get("invalid", "settled"), len(ledger["marks"]))
    metrics = usage(start)
    _write_new(out / "summary.json", {"arms": results, "usage": metrics})
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_mutually_exclusive_group(required=True)
    args.add_argument("--output", type=Path)
    args.add_argument("--preflight", action="store_true")
    run(parser.parse_args().output)
