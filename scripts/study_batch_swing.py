"""Freeze and verify historical opening allocation on the four earlier schedules."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from hashlib import sha256
from pathlib import Path

from scripts.run_size_portfolios import ROOT, _write_new, archive, checked, limits, usage

PREVIOUS = ROOT / "data/research/ashare_turnover_alpha_v1"
PLAN = ROOT / "research/ashare_residual_path_v1/PLAN.md"
PIN = "f0d0f3d37d5a538121ccd24f002a07124b9e35878ccce1a172288cee5d851d9d"
FORECAST = "0756b4e23e48a7350cd588aea9c7fe03c241d04ed8119e0ef9813da1099e4342"
PREV_SUMMARY = "cc0b417207e56ddffc3946a319da096b0abb873ee5ccb8b06ec9d6827cd5ca1b"
FILES = [
    "scripts/study_batch_swing.py",
    "scripts/study_turnover_alpha.py",
    "src/qtrade/execution/historical_batch.py",
    "src/qtrade/backtest/batch_swing.py",
    "src/qtrade/backtest/size_diversification.py",
    "src/qtrade/backtest/swing_study.py",
    "src/qtrade/execution/historical_swing.py",
    "src/qtrade/execution/historical_account.py",
    "src/qtrade/risk/research_rules.py",
    "src/qtrade/backtest/swing_runoff.py",
]


def fingerprint(files: list[str]) -> dict:
    return {f: sha256((ROOT / f).read_bytes()).hexdigest() for f in files}


def load_panel() -> tuple:
    import pyarrow as pa

    from scripts.study_size_diversification import DIR, PINS, prepare

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    meta, snapshots, tape, events, endings, calendar, _ = prepare()
    if (
        meta != json.loads(checked(DIR / "protocol.json", PINS["protocol.json"]))
        or snapshots
        != json.loads(
            gzip.decompress(checked(DIR / "snapshots.json.gz", PINS["snapshots.json.gz"]))
        )
        or calendar[-1] != "2024-12-31"
    ):
        raise ValueError("Changed historical inputs")
    return snapshots, tape, events, endings, calendar


def accounts(
    out: Path, plans: dict, tape: dict, events: list, endings: dict, calendar: list
) -> dict:
    from qtrade.backtest.batch_swing import batch_replay
    from scripts.audit_size_transfer import rights_check
    from scripts.study_turnover_alpha import settle_year

    rights_check(plans)
    ex = {(e["code"], e["ex_date"]) for e in events}
    results = {}
    for year in ("2023", "2024"):
        days = [d for d in calendar if d[:4] == year]
        prefix = calendar[: calendar.index(days[-1]) + 1]
        active = [e for e in events if e["record_date"] <= days[-1]]
        results[year] = {}
        for model, schedule in plans[year].items():
            key = f"{year}_{model}"
            _write_new(out / f"{key}.started.json", dict(account=key, reverse_check=True))
            forward, reverse = [
                batch_replay(tape, active, endings, prefix, days, targets)
                for targets in (schedule, {d: names[::-1] for d, names in schedule.items()})
            ]
            stats, ledger = forward
            # Only the user-supplied target list order is expected to differ.
            if stats != reverse[0] or ledger != reverse[1] | {"schedule": schedule}:
                raise ValueError(f"Order-dependent replay: {key}")
            obj = dict(stats=stats, ledger=ledger)
            digest = archive(out / f"{key}.json.gz", obj)
            result = settle_year(obj, days, tape, ex)
            result.update(ledger_sha256=digest, reverse_matched=True)
            results[year][model] = result
            print(key, result.get("invalid", "reconciled"), flush=True)
    return results


def run(out: Path) -> None:
    limits()
    started = time.monotonic()
    checked(PLAN, PIN)
    old = json.loads(checked(PREVIOUS / "summary.json", PREV_SUMMARY))
    plans = json.loads(checked(PREVIOUS / "forecasts.json", FORECAST))["plans"]
    out.mkdir(parents=True, exist_ok=False)
    _write_new(
        out / "protocol.json",
        dict(
            historical_only=True,
            plan=PIN,
            code=fingerprint(FILES),
            schedules_sha256=FORECAST,
            previous=PREV_SUMMARY,
        ),
    )
    for year, models in plans.items():
        for model, schedule in models.items():
            key = f"{year}_{model}"
            saved = checked(PREVIOUS / f"{key}.json.gz", old["sha256"][key])
            if json.loads(gzip.decompress(saved))["ledger"]["schedule"] != schedule:
                raise ValueError("Changed reference schedule")
    _, *data = load_panel()
    stats = accounts(out, plans, *data)
    passed = all(
        "invalid" not in s and s["reverse_matched"] for ms in stats.values() for s in ms.values()
    )
    summary = dict(accounts=stats, passed=passed, usage=usage(started))
    _write_new(out / "summary.json", summary)
    print("Order audit", passed, summary["usage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
