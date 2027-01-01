"""Attribute missing return labels without changing Phase 17 scores or gates."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import study_single_transfer as study


def reasons(panel, j: int, ids: np.ndarray) -> np.ndarray:
    """Give one reason per missing name, in priority order."""
    end = j + 21
    b = panel.bars[ids, j + 1 : end + 1]
    opened = (b[:, :, 7] == 1) & np.isfinite(b[:, :, 0]) & (b[:, :, 0] > 0)
    return np.select(
        [
            np.array([panel.endings.get(panel.codes[i], "9999") <= panel.dates[end] for i in ids]),
            ~opened[:, 0],
            ~opened[:, -1],
            ~np.isfinite(b[:, :, 7]).all(axis=1),
            panel.anomalies[ids, j + 2 : end + 1].any(axis=1),
        ],
        ["ended", "entry", "exit", "gap", "action"],
        default="ok",
    )


def main() -> None:
    study.prior.inputs.offline()
    start = time.monotonic()
    folder = study.OUT / "prediction"
    dest = study.OUT / "coverage"
    if dest.exists():
        raise FileExistsError(dest)
    audit = json.loads((folder / "audit.json").read_text())
    study.checked(study.OUT / "sealed" / "lock.json", audit["lock"])
    daily = pd.read_csv(study.checked(folder / "daily.csv", audit["files"]["daily.csv"])).set_index(
        ["signal", "factor"]
    )
    dates, stamps = study.locked()
    records = []
    panel = study.p.h.sources()[0]
    for row in dates.itertuples(index=False):
        d = row.signal
        if d == dates.loc[dates.signal.str.startswith("2026"), "signal"].iloc[0]:
            del panel
            panel = study.p.y.inputs()[0]
        j = panel.dates.index(d)
        if row.entry != panel.dates[j + 1] or row.exit != panel.dates[j + 21]:
            raise ValueError("Invalid trade horizon")
        with np.load(
            study.checked(study.OUT / "sealed" / (d + ".npz"), stamps[d]["sha"]), allow_pickle=False
        ) as f:
            codes, scores = f["codes"], f["scores"]
        ids = np.searchsorted(panel.codes, codes)
        if not np.array_equal(np.array(panel.codes)[ids], codes):
            raise ValueError("Misaligned ticker")
        with np.load(
            study.checked(study.p.PANEL / (d + ".npz"), stamps[d]["source"]), allow_pickle=False
        ) as f:
            gross = f["gross"]
        why = reasons(panel, j, ids)
        np.testing.assert_array_equal(why == "ok", np.isfinite(gross))
        for factor, x in zip(study.prior.BASES, scores.T, strict=True):
            stats = daily.loc[d, factor]
            valid = why == "ok"
            corr = pd.Series(x[valid]).rank().corr(pd.Series(gross[valid]).rank())
            head = np.isin(codes, stamps[d]["heads"][factor])
            top = study.fm.bucket(x, 0, 0.05)
            np.testing.assert_allclose(
                [corr, top[valid].sum(), head[valid].sum()],
                [stats.ic, stats.cover5, stats.observed],
                rtol=0,
                atol=1e-12,
            )
            for i in np.flatnonzero((~valid) & ((top > 0) | (head & row.scheduled))):
                records.append(
                    dict(
                        signal=d,
                        factor=factor,
                        code=codes[i],
                        reason=why[i],
                        weight=top[i],
                        scheduled=bool(row.scheduled),
                        portfolio=bool(row.scheduled and head[i]),
                        failed=bool(stats.cover5 < 0.98 - 1e-12),
                    )
                )
        study.prior.guard(start)
    with tempfile.TemporaryDirectory(dir=study.OUT) as tmp:
        out = Path(tmp)
        table = pd.DataFrame(records)
        table.to_csv(out / "missing.csv", index=False, mode="x")
        study.save(
            out / "receipt.json",
            dict(
                study=study.fingerprint(folder / "audit.json"),
                script=study.fingerprint(Path(__file__)),
                missing=study.fingerprint(out / "missing.csv"),
                usage=study.prior.guard(start),
            ),
        )
        out.rename(dest)
    print(table.loc[table.failed].groupby(["factor", "reason"]).size())
    print(study.prior.guard(start))


if __name__ == "__main__":
    main()
