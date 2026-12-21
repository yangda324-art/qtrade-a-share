"""Sequential prediction tests for the frozen, historical ETF half-day hypothesis."""

from __future__ import annotations

import argparse
import time
from hashlib import sha256
from pathlib import Path

from scripts.collect_etf_t0_cohort import audit_rows
from scripts.run_etf_bos_cohort import DATA
from scripts.run_etf_bos_exit_grid import WINDOWS, Window, load_inputs
from scripts.run_etf_bos_prediction import _tape
from scripts.run_etf_bos_volume import ROOT, _write_new
from scripts.run_etf_intraday_momentum import INVENTORY
from scripts.run_etf_persistence import limits, usage

PLAN = ROOT / "research/etf_half_day_v1/PLAN.md"


def run_stage(out: Path, entries: list[dict], calendar: tuple[str, ...], window: Window) -> dict:
    import numpy as np

    from qtrade.backtest.etf_half_day import evaluate, observation
    from qtrade.data.research_etf_flow import BAR_ENDS, build_session
    from qtrade.data.research_etf_prefix import read_sessions_prefix

    first, end = window.bounds(calendar, 1)
    days = calendar[first:end]
    panel = np.empty((len(days), len(entries), 2))
    n = len(BAR_ENDS)
    for j, entry in enumerate(entries):
        path = (ROOT / entry["file"]).resolve()
        if not path.is_relative_to(DATA) or path.name != entry["symbol"] + ".json.gz":
            raise ValueError("Invalid archive location")
        rows = read_sessions_prefix(path, entry, end)[first * n :]
        if not audit_rows(rows, entry["symbol"], days)["passes"]:
            raise ValueError(f"Grid or amount audit failed for {entry['symbol']}")
        for i, day in enumerate(days):
            panel[i, j] = observation(build_session(day, rows[i * n : (i + 1) * n]))
    result = evaluate(panel[..., 0], panel[..., 1], window.name)
    records = [
        {"day": day, "morning_bp": a[:, 0].tolist(), "afternoon_bp": a[:, 1].tolist()}
        for day, a in zip(days, panel, strict=True)
    ]
    return {**result, "start": days[0], "end": days[-1], "tape": _tape(out, window.name, records)}


def sequential(out: Path, entries: list[dict], calendar: tuple[str, ...]) -> dict:
    stages = {}
    for window in WINDOWS:
        try:
            stage = run_stage(out, entries, calendar, window)
            _write_new(out / f"{window.name}.json", stage)
        except Exception as exc:
            _write_new(out / "failure.json", {"stage": window.name, "reason": str(exc)})
            raise
        stages[window.name] = stage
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
    if len(set(symbols)) != 35 or ref["inventory_sha256"] != INVENTORY:
        raise ValueError("Unexpected ETF universe")
    sources = (
        "scripts/run_etf_half_day.py",
        "src/qtrade/backtest/etf_half_day.py",
        "src/qtrade/backtest/etf_gap_reversal.py",
        "src/qtrade/backtest/etf_momentum_stats.py",
        "src/qtrade/data/research_etf_prefix.py",
        "src/qtrade/data/research_etf_flow.py",
        "src/qtrade/strategies/etf_intraday_momentum.py",
    )
    protocol = {
        "schema": "etf_half_day_v1",
        "historical_only": True,
        "blind": False,
        "plan": PLAN.read_text(encoding="utf-8"),
        "symbols": symbols,
        "calendar_sha256": ref["calendar_sha256"],
        "data_sha256": ref["symbols"],
        "inventory_sha256": INVENTORY,
        "source_sha256": {s: sha256((ROOT / s).read_bytes()).hexdigest() for s in sources},
    }
    out.mkdir(parents=True, exist_ok=False)
    _write_new(out / "protocol.json", protocol)
    stages = sequential(out, entries, calendar)
    run = {
        **usage(started),
        "protocol_sha256": sha256((out / "protocol.json").read_bytes()).hexdigest(),
        "execution_eligible": len(stages) == len(WINDOWS)
        and all(s["passed"] for s in stages.values()),
    }
    _write_new(out / "summary.json", {**run, "stages": stages})
    print(run, {k: v["checks"] for k, v in stages.items()})


if __name__ == "__main__":
    main()
