"""Sequential offline validation of the pinned ETF peer ranking study."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from dataclasses import asdict
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from scripts.collect_etf_t0_cohort import audit_rows
from scripts.run_etf_bos_cohort import DATA
from scripts.run_etf_bos_exit_grid import REVIEW, TRAIN, VALIDATION, Window, load_inputs
from scripts.run_etf_bos_prediction import _tape
from scripts.run_etf_bos_volume import ROOT, _write_new
from scripts.run_etf_class_neutral import PRIOR
from scripts.run_etf_persistence import checked, limits, usage

PLAN = ROOT / "research/etf_class_transfer_v1/PLAN.md"
NEUTRAL = ROOT / "data/research/etf_class_neutral_v1/protocol.json"
PIN = "9cdfabf307f3c00e5a12a1d5ee70149d466a420eaf0c5d9165f8d33e2f275e5e"


def freeze(entries: list[dict], calendar: tuple[str, ...], ref: dict) -> tuple:
    import numpy as np

    from qtrade.backtest.etf_class_transfer import ARMS, fit, predict
    from qtrade.strategies.etf_peer_momentum import PEERS
    from qtrade.strategies.etf_residual_learning import MAIN

    neutral = json.loads(checked(NEUTRAL, PIN))
    prior = json.loads(checked(PRIOR / "protocol.json", neutral["prior"]["protocol.json"]))
    for cfg in (neutral, prior):
        for path, token in cfg["source_sha256"].items():
            checked(ROOT / path, token)
    if (
        [e["symbol"] for e in entries] != neutral["symbols"]
        or [e["group"] for e in entries] != neutral["groups"]
        or neutral["symbols"] != prior["symbols"]
        or neutral["themes"] != {k: list(v) for k, v in PEERS.items()}
        or prior["days"] != list(calendar[: TRAIN.sessions])
        or prior["inventory_sha256"] != ref["inventory_sha256"]
        or prior["calendar_sha256"] != ref["calendar_sha256"]
        or prior["data_sha256"] != ref["symbols"]
    ):
        raise ValueError("Changed cohort, calendar, or history")

    def tape(key: str) -> list:
        spec = neutral["tapes"][key]
        return json.loads(gzip.decompress(checked(PRIOR / spec["file"], spec["sha256"])))

    panel = tape("panel")
    if [r["day"] for r in panel] != prior["days"][20:] or len(panel) != 96:
        raise ValueError("Unexpected training period")
    x = np.stack([[r[k] for r in panel] for k in MAIN], axis=-1).reshape(-1, len(MAIN))
    y = np.asarray([r["Y"] for r in panel]).ravel()
    # Reproduce the last day of the old expanding forecast before locking the new cutoff.
    last = tape("predictions")[-1]
    n = len(entries) * len(prior["signal_slots"])
    check = predict(x[:-n], fit(x[:-n], y[:-n]), x[-n:].reshape(5, 35, len(MAIN)))
    if last["day"] != "2026-06-30" or any(
        not np.allclose(check[k], last[k], rtol=0, atol=1e-9) for k in ARMS
    ):
        raise ValueError("Ridge replication failed")
    return x, fit(x, y)


def observations(entries: list[dict], calendar: tuple[str, ...], window: Window) -> dict:
    import numpy as np

    from qtrade.backtest.etf_clock import SLOTS, half_hours
    from qtrade.backtest.etf_clock_volatility import realized_bp
    from qtrade.backtest.etf_residual_learning import dataset
    from qtrade.data.research_etf_flow import BAR_ENDS, build_session
    from qtrade.data.research_etf_prefix import read_sessions_prefix
    from qtrade.strategies.etf_intraday_momentum import LOOKBACK

    first, end = window.bounds(calendar, 1)
    warm = first - LOOKBACK
    days = calendar[warm:end]
    moves = np.empty((len(days), SLOTS, len(entries)))
    volumes = np.empty_like(moves, dtype=np.int64)
    rv = np.empty_like(moves)
    n = len(BAR_ENDS)
    for j, entry in enumerate(entries):
        path = (ROOT / entry["file"]).resolve()
        if not path.is_relative_to(DATA) or path.name != entry["symbol"] + ".json.gz":
            raise ValueError("Invalid ETF archive location")
        rows = read_sessions_prefix(path, entry, end)[warm * n :]
        if not audit_rows(rows, entry["symbol"], days)["passes"]:
            raise ValueError(f"Failed archived grid: {entry['symbol']}")
        for i, day in enumerate(days):
            bars = build_session(day, rows[i * n : (i + 1) * n])
            moves[i, :, j], volumes[i, :, j] = half_hours(bars, day)
            rv[i, :, j] = [realized_bp(bars[k : k + 6]) for k in range(0, n, 6)]
    return dataset(moves, volumes, rv)


def run_stage(
    out: Path, entries: list[dict], calendar: tuple, frozen: tuple, cost: float, window: Window
) -> dict:
    import numpy as np

    from qtrade.backtest.etf_class_neutral import evaluate
    from qtrade.backtest.etf_class_transfer import decision, predict
    from qtrade.strategies.etf_residual_learning import MAIN

    lo, hi = window.bounds(calendar, 1)
    days = list(calendar[lo:hi])
    data = observations(entries, calendar, window)
    train, model = frozen
    features = np.stack([data[k] for k in MAIN], axis=-1)
    scores = predict(train, model, features)
    result = evaluate(
        scores, data["Y"], [e["symbol"] for e in entries], [e["group"] for e in entries], days
    )
    # Replace the prior training decision with the frozen transfer gates.
    result.pop("evidence")
    result["decision"] = decision(result, window.name, cost)
    records = [
        {"day": day, "Y": data["Y"][i].tolist(), **{k: v[i].tolist() for k, v in scores.items()}}
        for i, day in enumerate(days)
    ]
    result["tape"] = _tape(out, window.name, records)
    return result


def sequential(out: Path, entries: list[dict], calendar: tuple, frozen: tuple, cost: float) -> dict:
    stages = {}
    for window in (VALIDATION, REVIEW):
        try:
            result = run_stage(out, entries, calendar, frozen, cost, window)
            _write_new(out / f"{window.name}.json", result)
        except Exception as exc:
            _write_new(out / "failure.json", {"stage": window.name, "reason": str(exc)})
            raise
        stages[window.name] = result["decision"]
        if not result["decision"]["s_rank"]:
            break
    return stages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    limits()
    started = time.monotonic()
    entries, days, ref = load_inputs()
    frozen = freeze(entries, days, ref)
    costs = ref["costs"]
    cost = 20000 * (
        Decimal(costs["commission_per_side"])
        + Decimal(costs["slippage_and_spread_charge_per_side"])
    )
    if cost != 5 or costs["min_commission"] != "5.00":
        raise ValueError("Changed execution assumptions")
    sources = (
        "scripts/run_etf_class_transfer.py",
        "scripts/run_etf_class_neutral.py",
        "src/qtrade/backtest/etf_class_transfer.py",
        "src/qtrade/data/research_etf_prefix.py",
    )
    protocol = {
        "schema": "etf_class_transfer_v1",
        "historical_only": True,
        "blind": False,
        "prior_protocol_sha256": PIN,
        "plan": PLAN.read_text(encoding="utf-8"),
        "windows": [asdict(w) for w in (VALIDATION, REVIEW)],
        "symbols": [e["symbol"] for e in entries],
        "groups": [e["group"] for e in entries],
        "data_sha256": ref["symbols"],
        "model": frozen[1],
        "round_trip_bp": float(cost),
        "source_sha256": {s: sha256((ROOT / s).read_bytes()).hexdigest() for s in sources},
    }
    out.mkdir(parents=True, exist_ok=False)
    _write_new(out / "protocol.json", protocol)
    stages = sequential(out, entries, days, frozen, float(cost))
    rank = len(stages) == 2 and all(d["s_rank"] for d in stages.values())
    run = {
        **usage(started),
        "protocol_sha256": sha256((out / "protocol.json").read_bytes()).hexdigest(),
        "stages": stages,
        "s_stable": rank,
        "s_advantage": rank and all(d["s_beats_m1"] for d in stages.values()),
        "replay_eligible": rank and all(d["cost_room"] for d in stages.values()),
    }
    _write_new(out / "summary.json", run)
    print(run)


if __name__ == "__main__":
    main()
