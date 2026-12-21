"""Describe the original training spread, without selecting or trading a signal."""

from __future__ import annotations

import gzip
import json
import time
from typing import TYPE_CHECKING

from scripts.run_etf_bos_volume import ROOT
from scripts.run_etf_persistence import checked, limits, usage

if TYPE_CHECKING:
    import numpy as np

PRIOR = ROOT / "data/research/etf_half_day_v1"
PROTOCOL = "f06bbc4e63229474a7409ad3641cdbaf5ee36559c7e74beb3a755cef84f67489"
SCORES = "49c02b0c9a76151f55731d67bcba59f5855df01e55dfa4a0fc919b036d3609b8"
CLASSIFICATION = "e81d65adea0a75e78e940628bdb5249178083f1a20a63f0a71203983f1aa9bc3"


def decompose(morning: np.ndarray, afternoon: np.ndarray, groups: list[str]) -> dict:
    import numpy as np

    from qtrade.backtest.etf_momentum_stats import _interval, blocks

    if (
        morning.ndim != 2
        or morning.shape != afternoon.shape
        or morning.shape[1] != len(groups)
        or not groups
        or len(morning) < 2
        or not np.isfinite(morning).all()
        or not np.isfinite(afternoon).all()
        or not (morning > 0).any()
        or not (morning < 0).any()
    ):
        raise ValueError("Expected a finite panel with both signal directions")

    # Counterfactual random assignments preserve each date's number of signals.
    # Include morning flats in the benchmark, never as bullish/bearish calls.
    pool = afternoon.mean(axis=1, keepdims=True)
    by_class = np.empty_like(afternoon, dtype=float)
    for group in sorted(set(groups)):
        idx = np.asarray(groups) == group
        by_class[:, idx] = afternoon[:, idx].mean(axis=1, keepdims=True)

    draws = blocks(len(morning))

    def conditional(mask: np.ndarray, values: np.ndarray) -> np.ndarray:
        counted = mask.sum(axis=1)
        summed = (mask * values).sum(axis=1)
        with np.errstate(invalid="ignore"):
            replicates = summed[draws].sum(axis=1) / counted[draws].sum(axis=1)
        return np.r_[summed.sum() / counted.sum(), replicates]

    result = {}
    for name, values in (
        ("observed", afternoon),
        ("date", pool),
        ("class_minus_date", by_class - pool),
        ("within_class", afternoon - by_class),
    ):
        up = conditional(morning > 0, values)
        down = conditional(morning < 0, values)
        result[name] = {
            key: _interval(x[0], x[1:])
            for key, x in (("bull", up), ("bear", down), ("spread", up - down))
        }
    return result


def main() -> None:
    limits()
    started = time.monotonic()
    import numpy as np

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
        raise ValueError("Expected the original training period")
    result = decompose(am, pm, classes["groups"])
    for name, estimate in result["observed"].items():
        target = scores[name + "_bp"]
        for key in ("value", "ci95"):
            np.testing.assert_allclose(estimate[key], target[key], rtol=0, atol=1e-10)
    print(json.dumps({"training_bp": result, **usage(started)}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
