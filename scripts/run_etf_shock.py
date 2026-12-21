"""Sequential, read-only historical ETF drawdown study."""

from __future__ import annotations

import argparse
import time
from hashlib import sha256
from pathlib import Path

from scripts.run_etf_bos_exit_grid import WINDOWS, Window, load_inputs
from scripts.run_etf_bos_prediction import _sessions, _tape
from scripts.run_etf_bos_volume import ROOT, _write_new
from scripts.run_etf_intraday_momentum import INVENTORY, SOURCES
from scripts.run_etf_persistence import limits, usage

PLAN = ROOT / "research/etf_shock_v1/PLAN.md"


def run_stage(out: Path, entries: list[dict], calendar: tuple[str, ...], window: Window) -> dict:
    from qtrade.backtest.etf_shock import evaluate, observations
    from qtrade.strategies.etf_intraday_momentum import LOOKBACK

    lo, end = window.bounds(calendar, 1)
    first = max(lo, LOOKBACK)
    warm = first - LOOKBACK
    rows = []
    for entry in entries:
        sessions = _sessions(entry, calendar[:end])[warm:]
        rows.extend(observations(entry["symbol"], calendar[warm:end], sessions))
    result = evaluate(rows, calendar[first:end], window.name)
    return {**result, "tape": _tape(out, window.name, rows)}


def sequential(out: Path, entries: list[dict], calendar: tuple[str, ...]) -> dict:
    stages = {}
    for window in WINDOWS:
        try:
            result = run_stage(out, entries, calendar, window)
            _write_new(out / f"{window.name}.json", result)
            stages[window.name] = result
        except Exception as exc:
            _write_new(out / "failure.json", {"stage": window.name, "reason": str(exc)})
            raise
        if not result["passed"]:
            break
    return stages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    limits()
    started = time.monotonic()
    entries, days, ref = load_inputs()
    if ref["inventory_sha256"] != INVENTORY or len({e["symbol"] for e in entries}) != 35:
        raise ValueError("Unexpected ETF inventory")
    sources = set(SOURCES) | {
        "scripts/run_etf_shock.py",
        "scripts/run_etf_persistence.py",
        "src/qtrade/backtest/etf_shock.py",
        "src/qtrade/backtest/etf_opening_edge.py",
        "src/qtrade/data/research_etf_minutes.py",
        "src/qtrade/strategies/etf_shock.py",
    }
    protocol = {
        "schema": "etf_shock_v1",
        "historical_only": True,
        "blind": False,
        "plan": PLAN.read_text(encoding="utf-8"),
        "calendar_sha256": ref["calendar_sha256"],
        "inventory_sha256": INVENTORY,
        "data_sha256": ref["symbols"],
        "source_sha256": {s: sha256((ROOT / s).read_bytes()).hexdigest() for s in sorted(sources)},
    }
    out.mkdir(parents=True, exist_ok=False)
    _write_new(out / "protocol.json", protocol)
    stages = sequential(out, entries, days)
    run = {
        **usage(started),
        "protocol_sha256": sha256((out / "protocol.json").read_bytes()).hexdigest(),
        "passed": len(stages) == len(WINDOWS) and all(s["passed"] for s in stages.values()),
    }
    _write_new(out / "summary.json", {**run, "stages": stages})
    print(run)


if __name__ == "__main__":
    main()
