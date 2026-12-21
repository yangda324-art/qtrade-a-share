"""Sequential offline screens for five-minute ETF lead-lag effects."""

from __future__ import annotations

import argparse
import time
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from scripts.run_etf_bos_exit_grid import TRAIN, WINDOWS, Window, load_inputs
from scripts.run_etf_bos_prediction import _sessions, _tape
from scripts.run_etf_bos_volume import ROOT, _write_new
from scripts.run_etf_intraday_momentum import INVENTORY, SOURCES
from scripts.run_etf_persistence import limits, usage

if TYPE_CHECKING:
    import numpy as np

PLAN = ROOT / "research/etf_lead_lag_v1/PLAN.md"


def theme_panel(
    entries: dict[str, dict], symbols: tuple[str, ...], days: tuple[str, ...]
) -> tuple[list[dict], dict[str, np.ndarray]]:
    import numpy as np

    from qtrade.backtest.etf_lead_lag import DIRECTIONS, examples
    from qtrade.strategies.etf_intraday_momentum import LOOKBACK
    from qtrade.strategies.etf_lead_lag import activity_groups

    bars = {s: _sessions(entries[s], days) for s in symbols}
    if any(b.volume <= 0 or b.amount <= 0 for data in bars.values() for day in data for b in day):
        raise ValueError("Non-traded bar in the study panel")
    amounts = {s: [sum(b.amount for b in d) for d in bars[s]] for s in symbols}
    roles = []
    observations = {key: [] for key in DIRECTIONS}
    for i in range(LOOKBACK, len(days)):
        high, low = activity_groups({s: a[i - LOOKBACK : i] for s, a in amounts.items()})
        roles.append({"day": days[i], "active": high, "quiet": low})
        current = {s: bars[s][i] for s in high + low}
        for key, src, dst in zip(DIRECTIONS, (high, low), (low, high), strict=True):
            observations[key].append(examples(current, src, dst))
    return roles, {k: np.asarray(rows) for k, rows in observations.items()}


def run_stage(
    out: Path,
    entries: dict[str, dict],
    calendar: tuple[str, ...],
    window: Window,
    frozen: dict | None,
) -> tuple[dict, dict]:
    from qtrade.backtest.etf_lead_lag import INITIAL, evaluate, forecast
    from qtrade.strategies.etf_intraday_momentum import LOOKBACK
    from qtrade.strategies.etf_peer_momentum import PEERS

    if (window == TRAIN) != (frozen is None):
        raise ValueError("Only the training window can update frequency tables")
    first, end = window.bounds(calendar, 1)
    start = max(first, LOOKBACK)
    score_from = start + (INITIAL if frozen is None else 0)
    days = calendar[score_from:end]
    tables, panels, records = {}, {}, {}
    for name, symbols in PEERS.items():
        roles, observations = theme_panel(entries, symbols, calendar[:end])
        panels[name], tables[name] = {}, {}
        records[name] = {"roles": roles[start - LOOKBACK :]}
        for key, data in observations.items():
            previous = None if frozen is None else frozen[name][key]
            pred, table = forecast(data[start - LOOKBACK :], previous)
            if len(pred) != len(days):
                raise ValueError("Prediction clock mismatch")
            panels[name][key], tables[name][key] = pred, table
            records[name][key] = pred.tolist()
    summary = evaluate(panels, window.name)
    tape = _tape(out, window.name, [records])
    return {
        **summary,
        "first": days[0],
        "last": days[-1],
        "days": len(days),
        "tape": tape,
    }, tables


def sequential(out: Path, entries: dict[str, dict], calendar: tuple[str, ...]) -> dict:
    stages = {}
    frozen = None
    for window in WINDOWS:
        try:
            result, counts = run_stage(out, entries, calendar, window, frozen)
            _write_new(out / f"{window.name}.json", result)
            stages[window.name] = result
            if not result["passed"]:
                break
            if window == TRAIN:
                frozen = counts
                _write_new(
                    out / "fit.json",
                    {
                        name: {k: table.tolist() for k, table in pair.items()}
                        for name, pair in frozen.items()
                    },
                )
        except Exception as exc:
            _write_new(out / "failure.json", {"stage": window.name, "reason": str(exc)})
            raise
    return stages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    limits()
    started = time.monotonic()
    from qtrade.backtest.etf_lead_lag import COLUMNS, DIRECTIONS
    from qtrade.strategies.etf_lead_lag import SLOTS
    from qtrade.strategies.etf_peer_momentum import PEERS

    entries, days, ref = load_inputs()
    symbols = [s for group in PEERS.values() for s in group]
    if ref["inventory_sha256"] != INVENTORY or len(set(symbols)) != 16 or len(symbols) != 16:
        raise ValueError("Expected the two archived themes")
    index = {e["symbol"]: e for e in entries if e["symbol"] in symbols}
    sources = set(SOURCES) | {
        "scripts/run_etf_lead_lag.py",
        "scripts/run_etf_persistence.py",
        "src/qtrade/backtest/etf_lead_lag.py",
        "src/qtrade/backtest/etf_opening_edge.py",
        "src/qtrade/data/research_etf_minutes.py",
        "src/qtrade/strategies/etf_lead_lag.py",
        "src/qtrade/strategies/etf_peer_momentum.py",
    }
    protocol = {
        "schema": "etf_lead_lag_v1",
        "historical_only": True,
        "blind": False,
        "plan": PLAN.read_text(encoding="utf-8"),
        "themes": PEERS,
        "slots": SLOTS,
        "directions": DIRECTIONS,
        "tape_columns": COLUMNS,
        "row_order": "slot then target in roles order",
        "calendar_sha256": ref["calendar_sha256"],
        "inventory_sha256": INVENTORY,
        "data_sha256": {s: index[s]["sha256"] for s in symbols},
        "source_sha256": {s: sha256((ROOT / s).read_bytes()).hexdigest() for s in sorted(sources)},
    }
    out.mkdir(parents=True, exist_ok=False)
    _write_new(out / "protocol.json", protocol)
    stages = sequential(out, index, days)
    run = {
        **usage(started),
        "protocol_sha256": sha256((out / "protocol.json").read_bytes()).hexdigest(),
        "passed": len(stages) == len(WINDOWS) and all(s["passed"] for s in stages.values()),
    }
    _write_new(out / "summary.json", {**run, "stages": stages})
    print(run)


if __name__ == "__main__":
    main()
