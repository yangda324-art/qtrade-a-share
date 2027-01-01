"""Frozen 136-factor forecasts on the existing dynamic Shanghai/Shenzhen universe."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import score_fixed_validation as f
from scripts.explore_fixed_validation import save

NAME = "ashare_fixed_holdout_v1"
PLAN = f.raw.ROOT / "research" / NAME / "PLAN.md"
PIN = "479451fd2b3e1a0c382f0ce00f566af023545e8ca05286de0c45ae0c538e31f2"
OUT = f.OUT.parent / NAME


def annual_clock(n: int, preceding: int) -> list[int]:
    """Return the target indices and a final empty signal, preserving the 5-day grid."""
    first = (-preceding) % 5
    dates = list(range(first, n - 6, 20))
    if len(dates) < 2:
        raise ValueError("No full interval plus five liquidation retry sessions")
    return dates


def sources() -> tuple:
    f.checked(PLAN, PIN)
    manifest, clock, coef = f.protocol()
    for key, stamp in manifest["market_sources"].items():
        f.checked(f.raw.OUT / key, stamp)
    meta = json.loads((f.raw.OUT / "prices.json").read_text())
    if meta["pin"] != f.raw.PIN or meta["dates"][-1] != "2025-12-31":
        raise ValueError("Unknown tape")
    path = f.checked(f.raw.OUT / "prices.npy", meta["sha256"])
    names = meta["names"]
    dates = meta["dates"]
    offset = next(i for i, d in enumerate(dates) if d.startswith("2023"))
    bars = np.load(path, mmap_mode="r", allow_pickle=False)[:, offset:]
    days = dates[offset:]
    if bars.shape != (len(names), 727, 9) or names != sorted(set(names)):
        raise ValueError("Tape shape drift")
    book = f.stage.market.equity(names)
    events, cash, mult, bad = f.stage.market.actions(names, days, bars)
    panel = f.stage.Panel(names, days, bars, book, cash, mult, bad, f.raw.endings())
    return panel, events, clock, coef


def forecast(panel: f.stage.Panel, listed: np.ndarray, day: str, coef: pd.DataFrame) -> tuple:
    j = panel.dates.index(day)
    x, info = f.stage.features(panel, j)
    lookup = {c: i for i, c in enumerate(panel.codes)}
    ids = np.asarray([lookup[c] for c in x.code])
    sl = slice(j - 240, j + 1)
    bars = panel.bars[ids, sl]
    vwap = bars[:, 1:, 6] / bars[:, 1:, 5]
    valid = ~((vwap < bars[:, 1:, 2] - 0.011) | (vwap > bars[:, 1:, 1] + 0.011)).any(axis=1)
    ids = ids[valid]
    names = x.code.to_numpy(dtype=str)[valid]
    cap = np.array(
        [
            float(f.bd.known_size(panel.equity[c], day, panel.bars[i, j, 3])["total"])
            for i, c in zip(ids, names, strict=True)
        ]
    )
    frame = f.bd.factors(
        names.tolist(),
        panel.bars[ids, sl],
        panel.cash[ids, sl],
        panel.multiplier[ids, sl],
        cap,
        listed[ids, j - 20 : j + 1].T,
    )
    ranks = (2 * frame[coef.columns].rank()).fillna(0).to_numpy(dtype=np.uint16)
    keep = ranks.any(axis=1)
    scores = f.dev.fm.matrix(ranks[keep]) @ coef.to_numpy().T
    if not np.isfinite(scores).all() or len(scores) < 20 or not np.array_equal(names, frame.index):
        raise ValueError("Invalid daily ranking")
    return names[keep], scores, dict(info, scored=len(scores), vwap_excluded=int((~valid).sum()))


def verify_anchor(
    panel: f.stage.Panel, listed: np.ndarray, coef: pd.DataFrame, clock: pd.DataFrame
) -> None:
    from scripts.study_fixed_validation import locked

    locked(f.OUT, clock)
    d = clock.signal.iloc[-1]
    names, scores, _ = forecast(panel, listed, d, coef)
    with np.load(f.OUT / (d + ".npz"), allow_pickle=False) as ref:
        if not np.array_equal(names, ref["codes"]) or not np.allclose(
            scores, ref["scores"], atol=1e-12, rtol=0
        ):
            raise ValueError("Did not reproduce archived 2024 forecasts")
    print("Forecast check", d, len(names), "OK", flush=True)


def generate(
    panel: f.stage.Panel,
    coef: pd.DataFrame,
    year: str,
    preceding: int,
    last_equity: str,
    clock: pd.DataFrame | None = None,
) -> None:
    start = time.monotonic()
    days = [d for d in panel.dates if d.startswith(year)]
    grid = annual_clock(len(days), preceding)
    if days[grid[-2]] > last_equity:
        raise ValueError("Equity coverage ends before final selection")
    listed = np.array(
        [f.bd.listed_history(panel.dates, panel.equity[c], last_equity) for c in panel.codes]
    )
    if clock is not None:
        verify_anchor(panel, listed, coef, clock)
    plans = {m: {} for m in f.MODELS}
    audit = dict(
        plan=PIN,
        script=f.raw.fingerprint(Path(__file__)),
        year=year,
        sessions=len(days),
        start=days[0],
        end=days[-1],
        signals={},
        plans=plans,
    )
    dest = OUT / year
    dest.mkdir(parents=True, exist_ok=False)
    for k, i in enumerate(grid[:-1], 1):
        day = days[i]
        codes, scores, info = forecast(panel, listed, day, coef)
        path = dest / (day + ".npz")
        with path.open("xb") as stream:
            np.savez(stream, codes=codes, scores=scores)
        for name, col in zip(f.MODELS, scores.T, strict=True):
            plans[name][day] = codes[np.lexsort((codes, -col))[:20]].tolist()
        audit["signals"][day] = dict(info, sha256=f.raw.fingerprint(path))
        print(k, day, len(codes), f.stage.usage(start), flush=True)
    for plan in plans.values():
        plan[days[grid[-1]]] = []
    audit["usage"] = f.stage.usage(start)
    print("Plan digest", save(dest / "plans.json", audit))


if __name__ == "__main__":
    sys.addaudithook(f.stage._no_network)
    panel, _, clock, coef = sources()
    generate(panel, coef, "2025", 242 * 3, "2025-12-01", clock)
