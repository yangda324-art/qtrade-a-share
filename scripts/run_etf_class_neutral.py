"""Read only pinned first-half ETF predictions, labels and classifications."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from hashlib import sha256
from pathlib import Path

from scripts.run_etf_bos_volume import ROOT, _write_new
from scripts.run_etf_persistence import checked, limits, usage

PLAN = ROOT / "research/etf_class_neutral_v1/PLAN.md"
PRIOR = ROOT / "data/research/etf_residual_learning_v1"
PINNED = {
    "protocol.json": "5ca863670fdb6bba6c20a54f3fc3248aa2f3eb54d979d985dd356611799422a1",
    "summary.json": "3757c8ceb5ab0e127433967e91eba12afd058cf859177531dcee53b814a5bb3b",
    "../etf_residual_v1/protocol.json": "e81d65adea0a75e78e940628bdb5249178083f1a20a63f0a71203983f1aa9bc3",
}


def frozen() -> tuple[dict, dict, list, list]:
    from qtrade.strategies.etf_peer_momentum import PEERS

    docs = {key: json.loads(checked(PRIOR / key, digest)) for key, digest in PINNED.items()}
    plan, summary = docs["protocol.json"], docs["summary.json"]
    original = docs["../etf_residual_v1/protocol.json"]
    calendar = plan["days"]
    days = calendar[68:]
    if (
        plan["stage"] != "train"
        or not plan["historical_only"]
        or summary["protocol_sha256"] != PINNED["protocol.json"]
        or len(calendar) != 116
        or calendar != sorted(set(calendar))
        or (days[0], days[-1]) != ("2026-04-20", "2026-06-30")
        or plan["signal_slots"] != [0, 1, 2, 4, 5]
        or plan["signal_slots"] != original["signals"]
        or any(
            plan[k] != original[k]
            for k in ("symbols", "calendar_sha256", "inventory_sha256", "data_sha256")
        )
    ):
        raise ValueError("Incompatible ETF archives")

    def tape(name: str, expected: list[str]) -> list:
        ref = summary[name]
        raw = checked(PRIOR / ref["file"], ref["sha256"])
        rows = json.loads(gzip.decompress(raw))
        if [r["day"] for r in rows] != expected:
            raise ValueError(f"Date mismatch: {name}")
        return rows

    for i, record in enumerate(tape("fits", days)):
        if record["trained_through"] != calendar[67 + i] or record["train_rows"] != (48 + i) * 175:
            raise ValueError("Training cutoff mismatch")
    panel = tape("panel", calendar[20:])[48:]
    predictions = tape("predictions", days)
    protocol = {
        "schema": "etf_class_neutral_v1",
        "plan": PLAN.read_text(encoding="utf-8"),
        "historical_only": True,
        "blind": False,
        "prior": PINNED,
        "tapes": {key: summary[key] for key in ("panel", "predictions", "fits")},
        "days": days,
        "signal_slots": plan["signal_slots"],
        "symbols": plan["symbols"],
        "groups": original["groups"],
        "themes": PEERS,
    }
    return protocol, summary["train"]["metrics"], panel, predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    limits()
    started = time.monotonic()
    import numpy as np

    from qtrade.backtest.etf_class_neutral import evaluate

    protocol, reference, panel, predictions = frozen()
    sources = (
        "scripts/run_etf_class_neutral.py",
        "scripts/run_etf_persistence.py",
        "scripts/run_etf_bos_volume.py",
        "src/qtrade/backtest/etf_class_neutral.py",
        "src/qtrade/backtest/etf_clock.py",
        "src/qtrade/backtest/etf_momentum_stats.py",
        "src/qtrade/backtest/etf_opening_edge.py",
        "src/qtrade/strategies/etf_peer_momentum.py",
        "src/qtrade/strategies/etf_residual.py",
    )
    protocol["source_sha256"] = {s: sha256((ROOT / s).read_bytes()).hexdigest() for s in sources}
    out.mkdir(parents=True, exist_ok=False)
    _write_new(out / "protocol.json", protocol)
    try:
        scores = {key: np.array([r[key] for r in predictions]) for key in ("m1_ridge", "m2_ridge")}
        scores["fixed_s"] = np.array([r["S"] for r in panel])
        y = np.array([r["Y"] for r in panel])
        study = evaluate(scores, y, protocol["symbols"], protocol["groups"], protocol["days"])
        for model in scores:
            for stat in ("ic", "spread_bp"):
                actual = study["results"]["pool"][model][stat]["value"]
                if not np.isclose(actual, reference[model][stat]["value"], rtol=0, atol=1e-10):
                    raise ValueError(f"Full-pool check failed: {model}/{stat}")
    except Exception as exc:
        _write_new(out / "failure.json", {"reason": str(exc)})
        raise
    run = {
        "protocol_sha256": sha256((out / "protocol.json").read_bytes()).hexdigest(),
        **usage(started),
    }
    _write_new(out / "summary.json", {**run, **study})
    print({**run, **study["evidence"]})


if __name__ == "__main__":
    main()
