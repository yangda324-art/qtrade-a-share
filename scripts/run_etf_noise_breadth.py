"""Read only the pinned half-day ETF training archive, print results to stdout."""

from __future__ import annotations

import gzip
import json
import time
from hashlib import sha256

from scripts.run_etf_half_day_attribution import CLASSIFICATION, PRIOR, PROTOCOL, SCORES
from scripts.run_etf_persistence import ROOT, checked, limits, usage


def main() -> None:
    limits()
    started = time.monotonic()
    import numpy as np

    from qtrade.backtest.etf_noise_breadth import INITIAL, LOOKBACK, evaluate

    protocol = json.loads(checked(PRIOR / "protocol.json", PROTOCOL))
    scores = json.loads(checked(PRIOR / "train.json", SCORES))
    classes = json.loads(checked(PRIOR.parent / "etf_residual_v1/protocol.json", CLASSIFICATION))
    if any(
        protocol[k] != classes[k]
        for k in ("symbols", "data_sha256", "inventory_sha256", "calendar_sha256")
    ):
        raise ValueError("Mismatched universe or ordering")
    rows = json.loads(gzip.decompress(checked(PRIOR / "train.json.gz", scores["tape"]["sha256"])))
    days = [row["day"] for row in rows]
    am = np.array([row["morning_bp"] for row in rows])
    pm = np.array([row["afternoon_bp"] for row in rows])
    if (
        days != sorted(set(days))
        or am.shape != (116, 35)
        or (days[0], days[-1]) != ("2026-01-05", "2026-06-30")
    ):
        raise ValueError("Unexpected training period")
    plan = ROOT / "research/etf_noise_breadth_v1/PLAN.md"
    result = {
        "plan_sha256": sha256(plan.read_bytes()).hexdigest(),
        "first_forecast": days[LOOKBACK + INITIAL],
        "last_forecast": days[-1],
        **evaluate(am, pm, classes["groups"]),
        **usage(started),
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
