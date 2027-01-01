"""Paired, date-balanced forecast evaluation on the frozen Phase 18 universe."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import study_g150_interaction as study
from scripts.study_g150_interaction import (
    OUT,
    PIN,
    SIGNALS,
    checked,
    fingerprint,
    model,
    r,
    save,
    transfer,
    usage,
)

LOCK = "1c4e40a674a2a12c2dac19122c302f1ffaab6d91021814e92d676d99737a1a59"
TRAINER = "a3c15d32aa48ca85c3822a4225cfd182f2ba7e30c7ee12f07d577dbc9aa8e5fe"
PRED = OUT / "prediction"


def inputs() -> dict:
    lock = json.loads(checked(SIGNALS / "lock.json", LOCK).read_text())
    if lock["source"] != r.PREDICTION or lock["plan"] != PIN:
        raise ValueError("Different prediction study")
    study.load_model(lock["training"], producer=TRAINER)
    return lock


def interval(frame: pd.DataFrame, block: int) -> list[float]:
    # Same dates and same draws for both arms, never crossing annual boundaries.
    rng = np.random.default_rng(2401)
    means = np.zeros(10000)
    for _, part in frame.groupby(frame.index.str[:4]):
        n = len(part)
        if n < block:
            raise ValueError("Insufficient dates")
        start = rng.integers(n, size=(len(means), (n + block - 1) // block))
        pick = ((start[:, :, None] + np.arange(block)) % n).reshape(len(means), -1)[:, :n]
        means += part.delta.to_numpy()[pick].sum(axis=1)
    return np.quantile(means / len(frame), [0.025, 0.975]).tolist()


def outcome(w, stamp: dict, codes: np.ndarray, panel) -> np.ndarray:
    with np.load(
        checked(transfer.p.PANEL / (w.signal + ".npz"), stamp["source"]), allow_pickle=False
    ) as f:
        old, y = f["codes"], f["gross"]
    if w.signal.startswith("2026"):
        np.testing.assert_array_equal(codes, old)
        return y
    j = panel.dates.index(w.signal)
    if [panel.dates[j + 1], panel.dates[j + 21]] != [w.entry, w.exit]:
        raise ValueError("Horizon mismatch")
    ids = np.searchsorted(panel.codes, codes)
    np.testing.assert_array_equal(np.array(panel.codes)[ids], codes)
    result = transfer.p.outcomes(panel, j, ids)
    pos = np.searchsorted(codes, old)
    np.testing.assert_array_equal(codes[pos], old)
    known = np.isfinite(y)
    np.testing.assert_allclose(result[pos][known], y[known], rtol=0, atol=1e-12)
    return result


def evaluate() -> None:
    r.old.limits()
    start = time.monotonic()
    if PRED.exists():
        raise FileExistsError(PRED)
    data = inputs()
    dates, stamps = transfer.frozen()
    panel, _ = transfer.panel_view()
    rows, quadrants, overlap = [], [], []
    for w in dates.itertuples(index=False):
        d = w.signal
        with np.load(
            checked(SIGNALS / (d + ".npz"), data["signals"][d]["sha"]), allow_pickle=False
        ) as f:
            codes, scores, ratio, price = f["codes"], f["scores"], f["relative"], f["price"]
        y = outcome(w, stamps[d], codes, panel)
        heads = {}
        for a, x in zip(model.ARMS, scores.T, strict=True):
            head = transfer.membership(codes, x)
            heads[a] = set(head)
            if w.scheduled and codes[head].tolist() != data["plans"][d[:4]][a][d]:
                raise ValueError("Changed selection")
            rows.append(dict(**w._asdict(), factor=a, **transfer.metrics.measure(x, head, y)))
        overlap.append(
            dict(
                signal=d,
                scheduled=w.scheduled,
                compared=len(y),
                baseline=len(heads["G150"] & heads["cross"]),
                additive=len(heads["main"] & heads["cross"]),
                level=len(heads["G150"] & heads["level"]),
                level_rho=np.corrcoef(scores[:, 0], scores[:, 1])[0, 1],
                residual_rho=np.corrcoef(scores[:, 2], scores[:, 3])[0, 1],
            )
        )
        for volume, mask in [("lower", ratio < 1 - 1e-12), ("higher", ratio > 1 + 1e-12)]:
            for direction, move in [("up", price > 1e-12), ("down", price < -1e-12)]:
                sub = mask & move
                known = sub & np.isfinite(y)
                quadrants.append(
                    dict(
                        signal=d,
                        volume=volume,
                        direction=direction,
                        n=int(sub.sum()),
                        known=int(known.sum()),
                        excess=float(y[known].mean() - np.nanmean(y)) if known.any() else np.nan,
                    )
                )
    frame = pd.DataFrame(rows)
    # Compare the entire original IC path, not just a rounded headline.
    audit = json.loads(checked(r.OUT / "prediction/audit.json", r.PREDICTION).read_text())
    source = pd.read_csv(checked(r.OUT / "prediction/daily.csv", audit["files"]["daily.csv"]))
    same = source[source.factor == "G150"].set_index("signal")
    here = frame[frame.factor == "G150"].set_index("signal")
    np.testing.assert_array_equal(same.index, here.index)
    for col in ["n", "known", "ic", "top5", "top20", "spread", "observed"]:
        np.testing.assert_allclose(same[col], here[col], atol=1e-12, rtol=0)
    stats = []
    for a, s in frame.groupby("factor", sort=False):
        for period, part in [("all", s), *s.groupby(s.signal.str[:4])]:
            trades = part[part.scheduled]
            stats.append(
                dict(
                    factor=a,
                    period=period,
                    signals=len(part),
                    rotations=len(trades),
                    ic=part.ic.mean(),
                    icir=part.ic.mean() / part.ic.std(),
                    positive=(part.ic > 0).mean(),
                    min_observed=trades.observed.min(),
                    top20=trades.top20.mean(),
                    cover20=trades.observed.sum() / (20 * len(trades)),
                    **part[["top5", "spread", "g1", "g2", "g3", "g4", "g5"]].mean().to_dict(),
                )
            )
    ic = frame.pivot(index="signal", columns="factor", values="ic")
    comparisons = {}
    for other in ("main", "G150"):
        diff = (ic.cross - ic[other]).to_frame("delta")
        bounds = interval(diff, 4)
        annual = diff.groupby(diff.index.str[:4]).delta.mean()
        comparisons[other] = dict(
            ic_gain=diff.delta.mean(),
            annual=annual.to_dict(),
            ci4=bounds,
            ci8=interval(diff, 8),
            stable=bool(bounds[0] > 0 and (annual > 0).sum() >= 2 and diff.delta.mean() > 0),
        )
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        folder = Path(tmp)
        for name, df in [
            ("daily", frame),
            ("summary", pd.DataFrame(stats)),
            ("quadrants", pd.DataFrame(quadrants)),
            ("overlap", pd.DataFrame(overlap)),
        ]:
            df.to_csv(folder / (name + ".csv"), index=False)
        digest = save(
            folder / "audit.json",
            dict(
                source=LOCK,
                comparisons=comparisons,
                usage=usage(start),
                script=fingerprint(Path(__file__)),
                files={p.name: fingerprint(p) for p in folder.iterdir()},
            ),
        )
        folder.rename(PRED)
    print(comparisons, digest)


if __name__ == "__main__":
    evaluate()
