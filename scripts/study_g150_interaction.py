"""Build the fixed Phase 24 ridge pair, then seal forecasts before opening outcomes."""

from __future__ import annotations

import gc
import json
import tarfile
import tempfile
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from qtrade.data.research_amihud_size import known_size
from qtrade.data.research_industry import IndustryHistory
from qtrade.strategies import research_g150_interaction as model
from scripts import study_base_forward as development
from scripts.study_g150_mpt import ORIGIN, checked, dev, fingerprint, r, save, usage

NAME = "ashare_g150_interaction_v1"
PLAN = dev.raw.ROOT / "research" / NAME / "PLAN.md"
PIN = "d5a2ec120b7a067ac3e4f9f8204dba8f4afd3babbb3ab3a04230ce60f0609504"
OUT = r.OUT.parent / NAME
TRAIN = OUT / "training.json"
SIGNALS = OUT / "signals"
transfer = r.study


def history() -> IndustryHistory:
    # The earlier industry helper deliberately truncates the same archive to 2021-12.
    with (
        tarfile.open(checked(dev.raw.ARCHIVE, dev.raw.PIN), "r:") as tar,
        tar.extractfile("raw/industry_snapshots/industry_monthly.parquet") as f,
    ):
        df = (
            pq.ParquetFile(pa.BufferReader(f.read()))
            .read(
                columns=[
                    "snapshot_date",
                    "code",
                    "industry",
                    "industryClassification",
                    "updateDate",
                ],
                use_threads=False,
            )
            .to_pandas(use_threads=False)
        )
    return IndustryHistory(df[df.snapshot_date >= "2019-12-01"])


def section(panel, positions: dict, d: str, codes: np.ndarray, hist: IndustryHistory) -> tuple:
    j = panel.dates.index(d)
    ids = np.array([positions[c] for c in codes])
    if j < 20 or panel.anomalies[ids, j - 20 : j + 1].any():
        raise ValueError("Unverified history on " + d)
    bars = panel.bars[ids, j - 20 : j + 1]
    cap = np.array(
        [
            float(known_size(panel.equity[c], d, price)["total"])
            for c, price in zip(codes, bars[:, -1, 3], strict=True)
        ]
    )
    _, info = hist.select(d, codes, "__all__")
    sector = hist.snapshots[info["snapshot"]].reindex(codes).fillna("").replace("", "unknown")
    x, relative, price = model.features(
        bars, panel.cash[ids, j], panel.multiplier[ids, j], cap, sector.to_numpy()
    )
    return x, relative, price, dict(snapshot=info["snapshot"], missing=info["unknown"], n=len(ids))


def scripts() -> dict:
    return {p.name: fingerprint(p) for p in (Path(__file__), Path(model.__file__))}


def train() -> None:
    r.old.limits()
    start = time.monotonic()
    checked(PLAN, PIN)
    if TRAIN.exists():
        raise FileExistsError(TRAIN)
    names, clock = dev.settings()
    meta = json.loads(checked(dev.RANKS / "manifest.json", ORIGIN).read_text())
    if names != meta["names"] or clock.exit.max() >= "2024" or clock.signal.min() < "2020":
        raise ValueError("Training scope changed")
    hist = history()
    panel = dev.inputs.load(secondary=True)[0]
    positions = {c: k for k, c in enumerate(panel.codes)}
    labels = pq.ParquetFile(dev.PANEL / "train_outcomes.parquet")
    moments, info = [], {}
    for i, w in enumerate(clock.itertuples(index=False)):
        codes, ranks, rows = development.read_day(w.signal, meta["files"][w.signal])
        x, _, _, info[w.signal] = section(panel, positions, w.signal, codes, hist)
        np.testing.assert_allclose(
            x[:, 0], model.standard(-ranks[:, names.index("G150")].astype(float)), atol=1e-10
        )
        y = development.outcomes(labels, i, w, codes, rows)
        info[w.signal]["known"] = int(np.isfinite(y).sum())
        moments.append(transfer.metrics.fm.gram(x, y))
        if i % 45 == 0:
            print(w.signal, usage(start), flush=True)
    result = model.fit(np.stack(moments))
    OUT.mkdir(exist_ok=True)
    print(result)
    print(
        save(
            TRAIN,
            dict(
                plan=PIN,
                code=scripts(),
                archive=ORIGIN,
                dates=info,
                last_exit=clock.exit.max(),
                columns=model.FEATURES,
                penalty=model.PENALTY,
                model=result,
                usage=usage(start),
            ),
        )
    )


def load_model(digest: str, *, producer: str | None = None) -> dict:
    """New forecasts require the current trainer. Archived reads pin the original producer."""
    checked(PLAN, PIN)
    data = json.loads(checked(TRAIN, digest).read_text())
    expected = scripts()
    if producer is not None:
        expected[Path(__file__).name] = producer
    if data["plan"] != PIN or data["code"] != expected or data["last_exit"] >= "2024":
        raise ValueError("Training receipt mismatch")
    return data["model"]


def seal(digest: str) -> None:
    r.old.limits()
    start = time.monotonic()
    weights = load_model(digest)
    if SIGNALS.exists():
        raise FileExistsError(SIGNALS)
    hist = history()
    dates, stamps = transfer.frozen()
    transfer.metrics.validate_calendar(dates)
    orig = {y: p["G150"] for y, p in r.plans().items()}
    plans, receipts = {}, {}
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        root = Path(tmp)
        for y, calendar in orig.items():
            panel = r.annual(y)[0]
            positions = {c: k for k, c in enumerate(panel.codes)}
            plans[y] = {a: {} for a in model.ARMS}
            for w in dates[dates.signal.str.startswith(y)].itertuples(index=False):
                d = w.signal
                with np.load(
                    checked(r.OUT / "scores" / (d + ".npz"), stamps[d]["sha"]), allow_pickle=False
                ) as z:
                    codes, score = z["codes"], z["scores"][:, 0]
                x, relative, price, info = section(panel, positions, d, codes, hist)
                scores = model.predict(x, weights)
                np.testing.assert_allclose(x[:, 0], model.standard(score), atol=1e-10)
                if w.scheduled:
                    for a, col in zip(model.ARMS, scores.T, strict=True):
                        cs = codes[transfer.membership(codes, col)].tolist()
                        if len(set(cs)) != 20 or (a == "G150" and cs != calendar[d]):
                            raise ValueError("Wrong G150 or incomplete selection")
                        plans[y][a][d] = cs
                file = root / (d + ".npz")
                np.savez(file, codes=codes, scores=scores, relative=relative, price=price)
                receipts[d] = dict(sha=fingerprint(file), **info)
            for a in model.ARMS:
                plans[y][a][max(calendar)] = []
            if plans[y]["G150"] != calendar:
                raise ValueError("Original calendar changed")
            del panel
            gc.collect()
            print(y, usage(start), flush=True)
        key = save(
            root / "lock.json",
            dict(
                plan=PIN,
                source=r.PREDICTION,
                training=digest,
                signals=receipts,
                plans=plans,
                usage=usage(start),
            ),
        )
        root.rename(SIGNALS)
    print(key)
