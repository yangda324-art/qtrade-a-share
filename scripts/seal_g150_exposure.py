"""Freeze point-in-time G150 portfolios without looking at holding-period returns."""

from __future__ import annotations

import gc
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qtrade.data.research_amihud_size import known_size
from qtrade.strategies import research_g150_exposure as rule
from scripts.attribute_g150_common import base, checked, fingerprint, prev, r, save, usage

NAME = "ashare_g150_exposure_v1"
OUT = base.BOOKS.parent.parent / NAME
PLAN = base.PLAN.parent.parent / NAME / "PLAN.md"
PIN = "2b3447c06df78435b0a72283e7e615781ab4e7a24cc4429e3dce9869353df81a"
SEALED = OUT / "signals"


def snapshot(panel, signal: str, codes: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    j = panel.dates.index(signal)
    ids = np.searchsorted(panel.codes, codes)
    np.testing.assert_array_equal(np.asarray(panel.codes)[ids], codes)
    window = panel.bars[ids, j - 19 : j + 1]
    if (
        j < 19
        or panel.anomalies[ids, j - 19 : j + 1].any()
        or (window[:, :, 7] != 1).any()
        or not np.isfinite(window[:, :, 6]).all()
        or (window[:, :, 6] <= 0).any()
    ):
        raise ValueError("Bad historical turnover: " + signal)
    values = [
        known_size(panel.equity[c], signal, p) for c, p in zip(codes, window[:, -1, 3], strict=True)
    ]
    bad = [
        str(c)
        for c, v in zip(codes, values, strict=True)
        if v["status"] != "ok" or v["notice"] >= signal or v["effective"] > signal
    ]
    if bad:
        raise ValueError(f"Missing as-of capital {signal}: {bad[:3]} ({len(bad)})")
    return rule.ranked(
        codes, scores, np.array([float(x["total"]) for x in values]), window[:, :, 6].mean(axis=1)
    )


def seal() -> None:
    r.old.limits()
    start = time.monotonic()
    checked(PLAN, PIN)
    if SEALED.exists():
        raise FileExistsError(SEALED)
    original = base.inputs()
    _, stamps = r.study.frozen()
    plans, roster, stats, tails = {}, [], [], []
    OUT.mkdir(exist_ok=True)
    for year, calendar in original["plans"].items():
        p = r.annual(year)[0]
        plans[year] = {a: {} for a in rule.ARMS}
        for d, expected in calendar.items():
            if not expected:
                for a in rule.ARMS:
                    plans[year][a][d] = []
                continue
            with np.load(
                checked(r.OUT / "scores" / (d + ".npz"), stamps[d]["sha"]), allow_pickle=False
            ) as src:
                frame = snapshot(p, d, src["codes"], src["scores"][:, r.FACTORS.index("G150")])
            tails.append(frame[["tiny", "thin"]].rename_axis("code").reset_index().assign(signal=d))
            for a in rule.ARMS:
                target = rule.select(frame, a)
                if a == "equal" and target != expected:
                    raise ValueError("Original G150 ranking changed " + d)
                plans[year][a][d] = target
                positions = frame.loc[target]
                roster.append(
                    positions[["priority", "cap_pct", "amount_pct", "tiny", "thin"]]
                    .rename_axis("code")
                    .reset_index()
                    .assign(signal=d, arm=a)
                )
                stats.append(
                    dict(
                        year=year,
                        signal=d,
                        arm=a,
                        eligible=len(frame),
                        tiny=int(positions.tiny.sum()),
                        thin=int(positions.thin.sum()),
                        both=int((positions.thin & positions.tiny).sum()),
                        replaced=len(set(expected) - set(target)),
                        last_rank=int(positions.priority.max()),
                    )
                )
        del p
        gc.collect()
        print(year, usage(start), flush=True)
    summary = pd.DataFrame(stats)
    if len(summary) != 90 or summary.signal.nunique() != 30:
        raise ValueError("Incomplete calendar")
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        root = Path(tmp)
        summary.to_csv(root / "counts.csv", index=False)
        pd.concat(roster).to_csv(root / "roster.csv", index=False)
        pd.concat(tails).to_csv(
            root / "flags.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
        )
        digest = save(
            root / "targets.json",
            dict(
                plan=PIN,
                origin=base.ESTIMATES,
                baseline=prev.AUDIT,
                plans=plans,
                code={p.name: fingerprint(p) for p in (Path(__file__), Path(rule.__file__))},
                files={p.name: fingerprint(p) for p in root.iterdir()},
                usage=usage(start),
            ),
        )
        root.rename(SEALED)
    print(summary.groupby("arm")[["tiny", "thin", "both", "replaced", "last_rank"]].mean())
    print(digest)


if __name__ == "__main__":
    seal()
