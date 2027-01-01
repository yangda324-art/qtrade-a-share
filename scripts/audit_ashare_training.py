"""Read back the panel one cross-section at a time. Never load any post-2024 return."""

from __future__ import annotations

import json
import sys
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from qtrade.data.research_training_panel import CUTOFF, HORIZON, STEP, VALIDATION
from qtrade.strategies.research_regularization import COLUMNS
from scripts.build_ashare_training import BASE, market, raw
from scripts.run_etf_bos_volume import _no_network


def audit() -> dict:
    root = BASE / "panel"
    manifest = json.loads((root / "manifest.json").read_bytes())
    for base, items in ((root, manifest["outputs"]), (raw.ROOT, manifest["inputs"])):
        if any(raw.fingerprint(base / k) != digest for k, digest in items.items()):
            raise ValueError("Changed source or dataset")
    if (
        market.sources() != manifest["market_sources"]
        or raw.fingerprint(raw.ARCHIVE) != manifest["archive"]
    ):
        raise ValueError("Historical input drift")
    dates = json.loads((root / "calendar.json").read_bytes())["sessions"]
    df = pd.read_csv(root / "windows.csv")
    first = next(i for i, d in enumerate(dates) if d.startswith("2022"))
    if (
        dates != sorted(set(dates))
        or dates[-1] > CUTOFF
        or df.offset.tolist() != list(range(first, len(dates) - HORIZON - 1, STEP))
    ):
        raise ValueError("Calendar drift")
    train = df[df.split == "train"]
    val = df[df.split == "validation"]
    bridge = df[df.split == "bridge"]
    if (
        train.exit.max() >= VALIDATION
        or val.signal.min() < VALIDATION
        or not ((bridge.signal < VALIDATION) & (bridge.exit >= VALIDATION)).all()
        or len(bridge) != HORIZON // STEP
    ):
        raise ValueError("Boundary leakage")
    for f in json.loads((root / "folds.json").read_bytes())["folds"]:
        t, v = set(f["train"]), set(f["validation"])
        if (
            not t | v <= set(train.signal)
            or t & v
            or train.loc[train.signal.isin(t), "exit"].max() >= min(v)
            or t & set(f["purged"])
        ):
            raise ValueError("Fold leakage")

    codes, observed, missing = set(), set(), Counter()
    split_stats = {}
    for split, part in df.groupby("split"):
        a, b = [
            pq.ParquetFile(root / f"{split}_{kind}.parquet") for kind in ("features", "outcomes")
        ]
        if a.num_row_groups != len(part) or b.num_row_groups != len(part):
            raise ValueError("Date partition mismatch")
        seen, usable = set(), set()
        for k, row in enumerate(part.itertuples()):
            x, y = [
                file.read_row_group(k, use_threads=False).to_pandas(use_threads=False)
                for file in (a, b)
            ]
            sig = row.offset
            if (
                row.signal != dates[sig]
                or row.entry != dates[sig + 1]
                or row.exit != dates[sig + 21]
                or row.cohort != row.Index % 4
                or not x.code.is_unique
                or len(x) != row.rows
                or not x[["signal", "code"]].equals(y[["signal", "code"]])
                or not (x.signal == row.signal).all()
                or not (y.entry == row.entry).all()
                or not (y.exit == row.exit).all()
                or list(x.columns) != ["code", *COLUMNS, "signal"]
            ):
                raise ValueError("Incorrect X/Y keys, dates or features")
            ar = x[list(COLUMNS)].to_numpy()
            if (
                not np.isfinite(ar).all()
                or not np.allclose(ar.mean(axis=0), 0, atol=1e-10)
                or not np.allclose(ar.std(axis=0), 1, atol=1e-10, rtol=0)
            ):
                raise ValueError("Feature scaling drift")
            ok = y.reason == ""
            if (
                ok.sum() != row.valid
                or not np.isfinite(y.gross_return[ok]).all()
                or not y.gross_return[~ok].isna().all()
            ):
                raise ValueError("Incorrect target mask")
            missing.update(y.reason[~ok])
            seen.update(x.code)
            usable.update(y.code[ok])
        codes.update(seen)
        observed.update(usable)
        split_stats[split] = [
            len(part),
            len(seen),
            len(usable),
            int(part.rows.sum()),
            int(part.valid.sum()),
        ]
    if df.rows.sum() != manifest["rows"] or df.valid.sum() != manifest["labeled"]:
        raise ValueError("Manifest mismatch")
    return dict(
        split_stats=split_stats,
        issuers=len(codes),
        labeled_issuers=len(observed),
        missing=dict(missing),
        verified_returns=int(df.checked.sum()),
        disk_bytes=sum(p.stat().st_size for p in root.iterdir()),
    )


if __name__ == "__main__":
    sys.addaudithook(_no_network)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    print(json.dumps(audit(), indent=2))
