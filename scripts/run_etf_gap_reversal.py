"""Offline, sequential prediction gates for a fixed ETF overnight-gap reversal."""

from __future__ import annotations

import argparse
import time
from hashlib import sha256
from pathlib import Path

from scripts.run_etf_bos_exit_grid import REVIEW, TRAIN, VALIDATION, Window, load_inputs
from scripts.run_etf_bos_prediction import _sessions, _tape
from scripts.run_etf_bos_volume import ROOT, _write_new
from scripts.run_etf_intraday_momentum import INVENTORY, SOURCES
from scripts.run_etf_persistence import limits, usage

PLAN = ROOT / "research/etf_gap_reversal_v1/PLAN.md"
WINDOWS = (TRAIN, VALIDATION, REVIEW)


def run_stage(out: Path, entries: list[dict], dates: tuple[str, ...], window: Window) -> dict:
    from qtrade.backtest.etf_gap_reversal import evaluate, observation

    first, end = window.bounds(dates, 1)
    start = max(1, first)
    days = dates[start:end]
    panel: list[list[dict]] = [[] for _ in days]
    for entry in entries:
        sessions = _sessions(entry, dates[:end])
        for i in range(start, end):
            panel[i - start].append(observation(sessions[i - 1][-1], sessions[i][:6]))
    result = evaluate(panel, window.name)
    records = [{"day": day, "rows": row} for day, row in zip(days, panel, strict=True)]
    return {
        **result,
        "start": days[0],
        "end": days[-1],
        "tape": _tape(out, window.name, records),
    }


def sequential(out: Path, entries: list[dict], calendar: tuple[str, ...]) -> dict:
    stages = {}
    for window in WINDOWS:
        try:
            stage = run_stage(out, entries, calendar, window)
            stages[window.name] = stage
            _write_new(out / f"{window.name}.json", stage)
        except Exception as exc:
            _write_new(out / "failure.json", {"stage": window.name, "reason": str(exc)})
            raise
        if not stage["passed"]:
            break
    return stages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    limits()
    started = time.monotonic()
    entries, calendar, ref = load_inputs()
    symbols = [e["symbol"] for e in entries]
    if ref["inventory_sha256"] != INVENTORY or len(set(symbols)) != 35:
        raise ValueError("Expected the original 35 ETF inventory")
    sources = set(SOURCES) | {
        "scripts/run_etf_gap_reversal.py",
        "scripts/run_etf_persistence.py",
        "src/qtrade/backtest/etf_gap_reversal.py",
        "src/qtrade/data/research_etf_minutes.py",
        "src/qtrade/strategies/etf_gap_reversal.py",
    }
    protocol = {
        "schema": "etf_gap_reversal_v1",
        "historical_only": True,
        "blind": False,
        "plan": PLAN.read_text(encoding="utf-8"),
        "symbols": symbols,
        "calendar_sha256": ref["calendar_sha256"],
        "inventory_sha256": INVENTORY,
        "data_sha256": ref["symbols"],
        "source_sha256": {s: sha256((ROOT / s).read_bytes()).hexdigest() for s in sorted(sources)},
    }
    out.mkdir(parents=True, exist_ok=False)
    _write_new(out / "protocol.json", protocol)
    stages = sequential(out, entries, calendar)
    run = {
        **usage(started),
        "protocol_sha256": sha256((out / "protocol.json").read_bytes()).hexdigest(),
        "passed": len(stages) == len(WINDOWS) and all(s["passed"] for s in stages.values()),
    }
    _write_new(out / "summary.json", {**run, "stages": stages})
    print(run)


if __name__ == "__main__":
    main()
