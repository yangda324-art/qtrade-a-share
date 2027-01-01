"""Phase 16: rebuild only the selected rank panel, without consulting outcomes."""

from __future__ import annotations

import gc
import json
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from qtrade.data.research_cost_basis import listed_history
from qtrade.strategies.research_size_forward import size_ranks
from scripts import build_development_ranks as source
from scripts import build_early_training as early
from scripts.build_early_training import inputs, raw, stage

NAME = "ashare_base_forward_v1"
OUT = early.BASE.parent / NAME
RANKS = OUT / "ranks"
PANEL = early.BASE / "panel"
REPS = OUT.parent / "ashare_factor_atlas_v1/core_representatives.csv"
PLAN = raw.ROOT / "research" / NAME / "PLAN.md"
BASES = ["SmallTotal", "SmallFloat", "G150", "ILLIQ_20D"]
PINS = {
    PLAN: "5f1574100b086697945c264c66f5744f417c8a0b077ea8cce3e3b0eebe2fe139",
    REPS: "7dd23d3e69cd75cdedfc4e649c1b77b3fbca46ac5cb4d696a399b49f1e4bcb92",
    PANEL / "manifest.json": "3b43da9f10b2b3bd8947ce776220a537b2fb39ed6f8c7c1c980c47da04ea6bf7",
}


def settings() -> tuple:
    if any(raw.fingerprint(f) != h for f, h in PINS.items()):
        raise ValueError("Plan, representatives or training panel changed")
    manifest = json.loads((PANEL / "manifest.json").read_text())
    for f, h in manifest["outputs"].items():
        if raw.fingerprint(PANEL / f) != h:
            raise ValueError("Training panel digest: " + f)
    names = pd.read_csv(REPS).representative.tolist() + BASES
    clock = pd.read_csv(PANEL / "windows.csv")
    if (
        len(names) != 167
        or len(set(names)) != 167
        or len(clock) != 190
        or clock.exit.max() > inputs.END
    ):
        raise ValueError("Scope changed")
    return names, clock


def guard(start: float) -> dict:
    used = stage.usage(start)
    if used["peak_rss_mib"] > 2800:
        raise MemoryError(used)
    return used


def section(
    panel, positions: dict, listed: np.ndarray, frame: pd.DataFrame, w, names: list
) -> tuple:
    j = w.offset
    if (
        panel.dates[j] != w.signal
        or not frame.signal.eq(w.signal).all()
        or len(frame) != w.rows
        or not frame.code.is_unique
        or (frame.notice >= w.signal).any()
        or (frame.effective > w.signal).any()
    ):
        raise ValueError("Roster or shares not as of signal")
    idx = np.array([positions[c] for c in frame.code])
    if panel.anomalies[idx, j - 239 : j + 1].any() or not np.allclose(
        listed[idx, j], frame.listed, rtol=0, atol=0
    ):
        raise ValueError("Inconsistent corporate actions or listed shares")
    span = slice(j - 240, j + 1)
    b = panel.bars[idx, span]
    vwap = b[:, 1:, 6] / b[:, 1:, 5]
    good = ~((vwap < b[:, 1:, 2] - 0.011) | (vwap > b[:, 1:, 1] + 0.011)).any(axis=1)
    if not good.all():
        idx, b, frame = idx[good], b[good], frame.loc[good]
    caps = frame[["total_cap", "float_cap"]].to_numpy()
    if not np.allclose(
        b[:, -1, 3, None] * frame[["shares", "listed"]].to_numpy(), caps, rtol=1e-12
    ):
        raise ValueError("Point-in-time price or share mismatch")
    with np.errstate(invalid="ignore", divide="ignore"):
        # Preserve the project's shared factor kernels; no unselected columns are cached.
        x = source.factors(
            frame.code.tolist(),
            b,
            panel.cash[idx, span],
            panel.multiplier[idx, span],
            caps[:, 0],
            listed[idx, j - 20 : j + 1].T,
        ).loc[:, names[:-4] + BASES[2:]]
    if x.index.tolist() != frame.code.tolist() or len(x) > 32767:
        raise ValueError("Factor identity mismatch")
    r = (2 * x.rank()).fillna(0).to_numpy(np.uint16)
    return np.column_stack([r[:, :-2], size_ranks(caps), r[:, -2:]]), np.flatnonzero(good)


def main() -> None:
    inputs.offline()
    start = time.monotonic()
    names, clock = settings()
    RANKS.mkdir(parents=True, exist_ok=True)
    if (RANKS / "manifest.json").exists():
        raise FileExistsError(RANKS)
    panel, _, _ = inputs.load(secondary=True)
    positions = {c: i for i, c in enumerate(panel.codes)}
    listed = np.array(
        [listed_history(panel.dates, panel.equity[c], clock.signal.max()) for c in panel.codes]
    )
    sizes = pq.ParquetFile(PANEL / "train_sizes.parquet")
    files = {}
    excluded = {}
    for n, w in enumerate(clock.itertuples()):
        path = RANKS / (w.signal + ".npz")
        receipt = path.with_suffix(".json")
        if not path.exists():
            frame = sizes.read_row_group(n, use_threads=False).to_pandas(use_threads=False)
            ranks, ids = section(panel, positions, listed, frame, w, names)
            with path.open("xb") as f:
                np.savez(f, ranks=ranks, rows=ids, codes=frame.code.to_numpy(dtype=str)[ids])
            stage._write_new(
                receipt, dict(plan=PINS[PLAN], sha=raw.fingerprint(path), rows=len(ids))
            )
            del frame, ranks, ids
            gc.collect()
        stamp = json.loads(receipt.read_text())
        if stamp["plan"] != PINS[PLAN] or stamp["sha"] != raw.fingerprint(path):
            raise ValueError("Rank checkpoint changed")
        files[w.signal] = stamp["sha"]
        if w.rows != stamp["rows"]:
            excluded[w.signal] = w.rows - stamp["rows"]
        used = guard(start)
        if n % 10 == 0:
            print(n + 1, w.signal, used, flush=True)
    stage._write_new(
        RANKS / "manifest.json",
        dict(
            names=names,
            files=files,
            excluded=excluded,
            usage=used,
            sources={str(f): h for f, h in PINS.items()},
        ),
    )
    print("Ranks complete", len(files), sum(excluded.values()), used)


if __name__ == "__main__":
    main()
