"""Offline Phase 6: historical market stress, no security-model refit or execution."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from qtrade.backtest import ashare_timing as bt
from qtrade.strategies import research_ashare_timing as signal
from scripts import rolling_panel as p

NAME = "ashare_timing_v1"
PLAN = p.f.raw.ROOT / "research" / NAME / "PLAN.md"
PIN = "1aca72d9ee22b3548a19ea24bb65a9caf002ec7c69ede5e00d410480ec1125a6"
HISTORY = "403528475a21ece261227ae7f48002a9dea46cdf3b0ace70844583ad363cbbab"
BASE = "1f3f51e04de9228986ea6000889043543d4429815dcc82ecf1e46932250b82cd"
OUT = p.OUT.parent / NAME
YEARS = {"2022": 0, "2023": 242, **p.YEARS}


def features(
    panel: p.f.stage.Panel, day: str, end: str, codes: np.ndarray, scheduled: set
) -> tuple:
    """Look up the original signal roster, never conditioning on future label availability."""
    j = panel.dates.index(day)
    ids = np.searchsorted(panel.codes, codes)
    if (
        len(ids) < 1000
        or not np.array_equal(np.array(panel.codes)[ids], codes)
        or len(np.unique(ids)) != len(ids)
        or j < 25
        or panel.dates[j + 21] != end
    ):
        raise ValueError("Changed timing sample: " + day)
    year = day[:4]
    offset = YEARS[year] + j - next(i for i, d in enumerate(panel.dates) if d.startswith(year))
    if offset % 5:
        raise ValueError("Unexpected signal clock")
    window = slice(j - 24, j + 1)
    if panel.anomalies[ids, window].any() or not (panel.bars[ids, window, 7] == 1).all():
        raise ValueError("Unverified formation window")
    state = signal.market_state(
        panel.bars[ids, j - 25 : j + 1, 3],
        panel.cash[ids, window],
        panel.multiplier[ids, window],
        panel.bars[ids, window, 6],
    )
    return (
        dict(
            signal=day,
            entry=panel.dates[j + 1],
            exit=end,
            cohort=(offset // 5) % 4,
            scheduled=day in scheduled,
            universe=len(ids),
            **state,
        ),
        j,
        ids,
    )


def development() -> pd.DataFrame:
    manifest = json.loads(p.f.checked(p.f.PANEL / "manifest.json", BASE).read_text())
    if manifest["archive"] != p.f.raw.PIN:
        raise ValueError("Changed market archive")
    windows = p.f.checked(p.f.PANEL / "windows.csv", manifest["outputs"]["windows.csv"])
    clock = pd.read_csv(windows).query("split=='train'")
    rankfile = p.f.bd.RANKS / "audit.json"
    ranks = json.loads(p.f.checked(rankfile, p.f.dev.INPUTS[rankfile]).read_text())
    if sorted(ranks["files"]) != clock.signal.tolist() or len(clock) != 93:
        raise ValueError("Modified training schedule")
    panel, _ = p.f.stage.load()
    rows = []
    for item in clock.itertuples():
        names, values = p.roll.base.read_ranks(item.signal, ranks)
        rows.append(features(panel, item.signal, item.exit, names[values.any(axis=1)], set())[0])
    return pd.DataFrame(rows)


def evaluation(
    panel: p.f.stage.Panel, year: str, audit: dict, train: pd.DataFrame, out: Path
) -> tuple:
    days = [d for d in panel.dates if d.startswith(year)]
    dates = [days[i] for i in range((-YEARS[year]) % 5, len(days) - 21, 5)]
    plan = {days[i] for i in p.h.annual_clock(len(days), YEARS[year])[:-1]}
    frozen = json.loads((p.OUT / "replay" / year / "lock.json").read_text())
    if plan != {d for d, names in frozen["schedules"]["fixed_ridge"].items() if names}:
        raise ValueError("Rebalance calendar drift")
    if sorted(d for d in audit if d.startswith(year)) != dates:
        raise ValueError("Panel does not cover all dates")
    rows = []
    lookup = {}
    for d in dates:
        info = audit[d]
        path = p.f.checked(p.PANEL / (d + ".npz"), info["digest"])
        with np.load(path, allow_pickle=False) as file:
            names = file["codes"]
        row, j, ids = features(panel, d, info["exit"], names, plan)
        lookup[d] = (path, j, ids)
        rows.append(row)
    scores, threshold = signal.stress_score(train, pd.DataFrame(rows))
    # Commit the year's alerts first, then access the label columns.
    scores.to_csv(out / (year + "_signals.csv"), index=False, mode="x")
    observations = []
    for d in dates:
        path, j, ids = lookup[d]
        with np.load(path, allow_pickle=False) as file:
            gross = file["gross"]
        horizon = slice(j + 1, j + 22)
        observations.append(
            bt.market_outcome(
                panel.bars[ids, horizon],
                panel.cash[ids, horizon],
                panel.multiplier[ids, horizon],
                gross,
            )
        )
    return pd.concat([scores, pd.DataFrame(observations)], axis=1), threshold


def run(out: Path) -> dict:
    p.f.checked(PLAN, PIN)
    start = time.monotonic()
    ledger = json.loads(p.f.checked(p.OUT / "study" / "audit.json", HISTORY).read_text())
    if ledger["plan"] != p.PIN:
        raise ValueError("Different Phase 5 inputs")
    train = development()
    train.to_csv(out / "development.csv", index=False, mode="x")
    print("Development:", len(train), train.exit.max(), p.f.stage.usage(start), flush=True)
    panel, *_ = p.h.sources()
    years = []
    limits = set()
    for year in p.YEARS:
        if year == "2026":
            del panel
            panel, *_ = p.y.inputs()
        frame, threshold = evaluation(panel, year, ledger["inputs"], train, out)
        limits.add(threshold)
        years.append(frame)
        print(year, len(frame), p.f.stage.usage(start), flush=True)
    if len(limits) != 1:
        raise ValueError("Risk threshold changed")
    frame = pd.concat(years, ignore_index=True)
    summary, result = bt.evaluate(frame)
    frame.to_csv(out / "observations.csv", index=False, mode="x")
    summary.to_csv(out / "summary.csv", mode="x")
    result.update(
        plan=PIN,
        phase5=HISTORY,
        base=BASE,
        threshold=threshold,
        trained_through=train.exit.max(),
        usage=p.f.stage.usage(start),
        sources={
            file.name: p.f.raw.fingerprint(file)
            for file in (Path(__file__), Path(signal.__file__), Path(bt.__file__))
        },
        files={file.name: p.f.raw.fingerprint(file) for file in sorted(out.glob("*.csv"))},
    )
    p.h.save(out / "audit.json", result)
    return result


def main() -> None:
    sys.addaudithook(p.f.stage._no_network)
    if any(
        os.environ.get(k) != "1"
        for k in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "BLIS_NUM_THREADS",
        )
    ):
        raise ValueError("Require single-thread numeric libraries")
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    if OUT.exists():
        raise FileExistsError(OUT)
    with tempfile.TemporaryDirectory(dir=OUT.parent) as tmp:
        trial = Path(tmp)
        result = run(trial)
        if OUT.exists():
            raise FileExistsError(OUT)
        trial.rename(OUT)
        print("Timing gate:", result["passed"], result["checks"])


if __name__ == "__main__":
    main()
