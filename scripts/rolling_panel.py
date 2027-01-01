"""Offline Phase 5 panel. Archive the ranks separately from the forward labels."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from scripts import score_fixed_holdout as h
from scripts import score_fixed_ytd as y

f = h.f
roll = f.dev.roll
NAME = "ashare_rolling_models_v1"
PLAN = f.raw.ROOT / "research" / NAME / "PLAN.md"
PIN = "b3935ed1529ed181a9a6a833773bdfe32af26d973b7de1b9dffa6a14d53db2a2"
OUT = h.OUT.parent / NAME
PANEL = OUT / "panel"
YEARS = {"2024": 484, "2025": 726, "2026": 969}


def outcomes(p: f.stage.Panel, j: int, ids: np.ndarray) -> np.ndarray:
    """Phase 1 gross labels for the later years, with unchanged maturity checks."""
    entry, end = j + 1, j + 21
    if end >= len(p.dates) or p.dates[end][:4] != p.dates[j][:4]:
        raise ValueError("Immature label")
    bars = p.bars[ids, entry : end + 1]
    start, stop = bars[:, 0, 0], bars[:, -1, 0]
    valid = (bars[:, 0, 7] == 1) & (bars[:, -1, 7] == 1) & np.isfinite(bars[:, :, 7]).all(axis=1)
    valid &= np.isfinite(start) & (start > 0) & np.isfinite(stop) & (stop > 0)
    valid &= ~p.anomalies[ids, entry + 1 : end + 1].any(axis=1)
    valid &= np.array([p.endings.get(p.codes[k], "9999") > p.dates[end] for k in ids])
    qty, cash = np.ones(len(ids)), np.zeros(len(ids))
    for i in range(entry + 1, end + 1):
        cash += qty * p.cash[ids, i]
        qty *= p.multiplier[ids, i]
    gross = np.full(len(ids), np.nan)
    gross[valid] = (stop[valid] * qty[valid] + cash[valid]) / start[valid] - 1
    if not np.isfinite(gross[valid]).all():
        raise ValueError("Invalid return")
    return gross


def section(p: f.stage.Panel, listed: np.ndarray, day: str, names: list) -> tuple:
    j = p.dates.index(day)
    x, _ = f.stage.features(p, j)
    ids = np.searchsorted(p.codes, x.code)
    sl = slice(j - 240, j + 1)
    bars = p.bars[ids, sl]
    vwap = bars[:, 1:, 6] / bars[:, 1:, 5]
    valid = ~((vwap < bars[:, 1:, 2] - 0.011) | (vwap > bars[:, 1:, 1] + 0.011)).any(axis=1)
    ids = ids[valid]
    codes = x.code.to_numpy(dtype=str)[valid]
    cap = np.array(
        [
            float(f.bd.known_size(p.equity[c], day, p.bars[i, j, 3])["total"])
            for i, c in zip(ids, codes, strict=True)
        ]
    )
    frame = f.bd.factors(
        codes.tolist(),
        bars[valid],
        p.cash[ids, sl],
        p.multiplier[ids, sl],
        cap,
        listed[ids, j - 20 : j + 1].T,
    )
    if (
        not np.array_equal(frame.index, codes)
        or set(frame.columns) != set(names)
        or not np.array_equal(np.array(p.codes)[ids], codes)
    ):
        raise ValueError("Bad factor axes")
    ranks = (2 * frame[names].rank()).fillna(0).to_numpy(np.uint16)
    return codes, ranks, x.loc[valid, ["total", "float"]].to_numpy(float), ids


def build(p: f.stage.Panel, coef: pd.DataFrame, year: str, names: list, started: float) -> None:
    local = [d for d in p.dates if d.startswith(year)]
    end = y.supp.END if year == "2026" else "2025-12-01"
    listed = np.array([f.bd.listed_history(p.dates, p.equity[c], end) for c in p.codes])
    cols = [names.index(c) for c in coef.columns]
    for i in range((-YEARS[year]) % 5, len(local) - 21, 5):
        d = local[i]
        if d > end:
            raise ValueError("Equity coverage short")
        path = PANEL / (d + ".npz")
        stamp = path.with_suffix(".json")
        if stamp.exists():
            info = json.loads(stamp.read_text())
            if info["plan"] != PIN or info["builder"] != f.raw.fingerprint(Path(__file__)):
                raise ValueError("Changed protocol")
            f.checked(path, info["digest"])
            continue
        codes, ranks, size, ids = section(p, listed, d, names)
        reference = (f.OUT if year == "2024" else h.OUT / year) / path.name
        if reference.exists():
            with np.load(reference, allow_pickle=False) as ref:
                scores = f.dev.fm.matrix(ranks[:, cols]) @ coef.to_numpy().T
                if not np.array_equal(codes, ref["codes"]) or not np.allclose(
                    scores, ref["scores"], rtol=0, atol=1e-11
                ):
                    raise ValueError("Forecast mismatch: " + d)
        j = p.dates.index(d)
        gross = outcomes(p, j, ids)
        if year == "2024":
            ref_y = f.bd.pq.read_table(
                f.PANEL / "validation_outcomes.parquet",
                columns=["code", "gross_return"],
                filters=[("signal", "=", d)],
                use_threads=False,
            ).to_pandas()
            if not np.allclose(
                ref_y.set_index("code").loc[codes, "gross_return"],
                gross,
                equal_nan=True,
                rtol=0,
                atol=1e-12,
            ):
                raise ValueError("Outcome mismatch")
        with path.open("xb") as stream:
            np.savez(stream, codes=codes, ranks=ranks, size=size, gross=gross)
        h.save(
            stamp,
            dict(
                signal=d,
                exit=local[i + 21],
                count=len(ids),
                reference=reference.exists(),
                plan=PIN,
                builder=f.raw.fingerprint(Path(__file__)),
                digest=f.raw.fingerprint(path),
            ),
        )
        print(d, len(ids), f.stage.usage(started), flush=True)


def main() -> None:
    sys.addaudithook(f.stage._no_network)
    pa.set_cpu_count(1)
    f.checked(PLAN, PIN)
    start = time.monotonic()
    PANEL.mkdir(exist_ok=True, parents=True)
    names = roll.base.inputs()[2].factor.tolist()
    p, _, _, coef = h.sources()
    for year in ("2024", "2025"):
        build(p, coef, year, names, start)
    del p
    p, _, coef, _, _ = y.inputs()
    build(p, coef, "2026", names, start)


if __name__ == "__main__":
    main()
