"""Publish an independent 2020-23 base panel, only after offline input acceptance."""

from __future__ import annotations

import gc
import json
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from qtrade.data.research_amihud_size import known_size
from qtrade.data.research_training_panel import HORIZON, STEP, Panel, labels, rolling_folds
from scripts import build_ashare_training as stage
from scripts import prepare_early_inputs as inputs
from scripts import prepare_elastic_market as raw

BASE = inputs.BASE
AUDIT = BASE / "verified"


def clock(dates: list[str]) -> pd.DataFrame:
    if dates != sorted(set(dates)) or dates[-1] > inputs.END:
        raise ValueError("Non-chronological or late data")
    counts = np.zeros(len(dates), dtype=int)
    for i in inputs.signals(dates):
        counts[i + 1 : i + 1 + HORIZON] += 1
    rows = []
    for n, i in enumerate(inputs.signals(dates)):
        weight = float(np.mean(1 / counts[i + 1 : i + 1 + HORIZON]))
        rows.append(
            dict(
                signal=dates[i],
                entry=dates[i + 1],
                exit=dates[i + 1 + HORIZON],
                split="train",
                offset=i,
                cohort=n % (HORIZON // STEP),
                uniqueness=weight,
                refit_uniqueness=weight,
            )
        )
    frame = pd.DataFrame(rows)
    for _, g in frame.groupby("cohort"):
        if (g.entry.to_numpy()[1:] < g.exit.to_numpy()[:-1]).any():
            raise ValueError("Overlapping cohort")
    return frame


def sizes(panel: Panel, j: int, ids: list[int]) -> pd.DataFrame:
    day = panel.dates[j]
    rows = []
    for i in ids:
        code = panel.codes[i]
        price = panel.bars[i, j, 3]
        e = known_size(panel.equity[code], day, price)
        if e["status"] != "ok" or e["notice"] >= day or e["effective"] > day:
            raise ValueError("Non-causal share record")
        rows.append(
            dict(
                signal=day,
                code=code,
                close=price,
                notice=e["notice"],
                effective=e["effective"],
                shares=int(e["shares"]),
                listed=int(e["listed"]),
                total_cap=float(e["total"]),
                float_cap=float(e["float"]),
            )
        )
    result = pd.DataFrame(rows)
    for col in ("total", "float"):
        result["small_" + col] = -result[col + "_cap"].rank(method="average")
    return result


def accepted() -> tuple[Panel, pd.DataFrame]:
    saved = json.loads((AUDIT / "summary.json").read_text())
    if saved["passed"] is not True:
        raise ValueError("Input gate failed")
    for name, sha in saved["sources"].items():
        if raw.fingerprint(BASE / name) != sha:
            raise ValueError("Source changed since audit: " + name)
    panel, info, detail = inputs.load(secondary=True)
    if any(saved[k] != json.loads(json.dumps(v)) for k, v in info.items()):
        raise ValueError("Audit changed")
    if detail.to_csv(index=False) != (AUDIT / "events.csv").read_text():
        raise ValueError("Unverified corporate actions")
    coverage = inputs.inputs(panel)
    if inputs.gate(coverage) != saved["years"] or not all(
        v["accepted"] for v in saved["years"].values()
    ):
        raise ValueError("Eligibility check failed")
    return panel, coverage


def build(out: Path) -> dict:
    start = time.monotonic()
    panel, coverage = accepted()
    calendar = clock(panel.dates)
    if not calendar.signal.equals(coverage.signal):
        raise ValueError("Signal clock mismatch")
    stage._write_new(out / "calendar.json", dict(sessions=panel.dates))
    stage._write_new(out / "folds.json", dict(folds=rolling_folds(calendar)))
    lookup = {c: i for i, c in enumerate(panel.codes)}
    writers = {}
    stats = []
    with ExitStack() as stack:
        for n, w in enumerate(calendar.itertuples()):
            x, flags = stage.features(panel, w.offset)
            if len(x) + flags["undefined_feature"] != coverage.eligible.iat[n]:
                raise ValueError("Pool reconciliation failed")
            ids = [lookup[c] for c in x.code]
            size = sizes(panel, w.offset, ids)
            y = labels(panel, w.offset, ids)
            if (
                not x.code.equals(y.code)
                or not x.code.equals(size.code)
                or not (y.gross_return.isna() == y.reason.ne("")).all()
            ):
                raise ValueError("Alignment or missing label failure")
            count = stage.verify_returns(panel, w.offset, ids, y)
            for key, frame in (("features", x), ("sizes", size), ("outcomes", y)):
                table = pa.Table.from_pandas(frame, preserve_index=False, nthreads=1)
                if key not in writers:
                    writer = pq.ParquetWriter(
                        out / f"train_{key}.parquet", table.schema, compression="zstd"
                    )
                    writers[key] = stack.enter_context(writer)
                writers[key].write_table(table)
            stats.append(
                dict(
                    **flags,
                    rows=len(x),
                    valid=int(y.gross_return.notna().sum()),
                    checked=count,
                    rights=int(y.has_rights.sum()),
                    halts=int(y.path_halt.sum()),
                )
            )
            del frame, table, x, y, size
            # Drop cyclic references to NumPy views before the next large cross section.
            if n % 3 == 0:
                gc.collect()
                pa.default_memory_pool().release_unused()
            used = stage.usage(start)
            if used["peak_rss_mib"] > 2800:
                raise MemoryError(f"RSS guard on {w.signal}: {used}")
            if n % 30 == 0:
                print(n + 1, w.signal, stats[-1]["rows"], used, flush=True)
    windows = pd.concat([calendar, pd.DataFrame(stats)], axis=1)
    windows.to_csv(out / "windows.csv", index=False, mode="x")
    annual = windows.groupby(windows.signal.str[:4])[["rows", "valid", "checked"]].sum()
    if (annual.valid / annual.rows < 0.95).any() or (annual.rows <= 0).any():
        raise ValueError("Insufficient labels")
    resources = stage.usage(start)
    if resources["peak_rss_mib"] > 2800:
        raise MemoryError("RSS guard")
    return dict(
        years=annual.to_dict("index"),
        resources=resources,
        features=list(stage.COLUMNS),
        first=calendar.signal.min(),
        last=calendar.signal.max(),
        last_exit=calendar.exit.max(),
        windows=len(calendar),
        inputs={
            str(p.relative_to(raw.ROOT)): raw.fingerprint(p)
            for p in [
                AUDIT / "summary.json",
                AUDIT / "events.csv",
                AUDIT / "coverage.csv",
                raw.ROOT / "research" / BASE.name / "PLAN.md",
                Path(__file__).resolve(),
                Path(stage.__file__),
                Path(inputs.__file__),
                Path(inputs.eh.__file__),
                raw.ROOT / "src/qtrade/data/research_training_panel.py",
            ]
        },
        outputs={p.name: raw.fingerprint(p) for p in sorted(out.iterdir())},
    )


def main() -> None:
    inputs.offline()
    dest = BASE / "panel"
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=BASE) as tmp:
        stage_dir = Path(tmp)
        result = build(stage_dir)
        stage._write_new(stage_dir / "manifest.json", result)
        if dest.exists():
            raise FileExistsError(dest)
        stage_dir.rename(dest)
        print(result["years"], result["resources"], flush=True)


if __name__ == "__main__":
    main()
