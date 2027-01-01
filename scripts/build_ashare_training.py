"""Build the 5-session Shanghai/Shenzhen panel offline. No estimates, fits or trades."""

from __future__ import annotations

import json
import os
import sys
import tarfile
import tempfile
import time
from collections import Counter
from contextlib import ExitStack
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from qtrade.data.research_panel_actions import LAST, START, supplement
from qtrade.data.research_training_panel import (
    CUTOFF,
    LOOKBACK,
    Panel,
    candidates,
    labels,
    rights,
    rolling_folds,
    windows,
)
from qtrade.strategies.research_regularization import COLUMNS
from scripts import prepare_elastic_market as raw
from scripts import screen_elastic_market as market
from scripts import study_baseline_diagnosis as old
from scripts.run_etf_bos_volume import _no_network, _write_new
from scripts.run_etf_persistence import usage

NAME = "ashare_training_panel_v1"
BASE = raw.OUT.parent / NAME
PLAN = raw.ROOT / "research" / NAME / "PLAN.md"


def _bounded(file: pq.ParquetFile) -> pa.Table:
    table = file.read(columns=["date", "code", "adjustflag", *raw.BARS], use_threads=False)
    dates = table["date"]
    return table.filter(pc.and_(pc.greater_equal(dates, START), pc.less_equal(dates, CUTOFF)))


def load_prices() -> tuple[list[str], list[str], np.ndarray]:
    if raw.fingerprint(raw.ARCHIVE) != raw.PIN:
        raise ValueError("Unknown raw archive")
    with tarfile.open(raw.ARCHIVE, "r:") as archive:
        paths = {}
        for member in archive:
            m = raw.MEMBER.fullmatch(member.name)
            if not m:
                continue
            code = ("sh." if m[1] == "SSE" else "sz.") + m[2]
            if not raw.STOCK.fullmatch(code):
                continue
            if not member.isfile() or member.size > 2 * 1024**2 or code in paths:
                raise ValueError("Unexpected archive member")
            paths[code] = member

        def reader(c: str) -> pq.ParquetFile:
            return pq.ParquetFile(pa.BufferReader(archive.extractfile(paths[c]).read()))

        dates = _bounded(reader("sh.600000"))["date"].to_pylist()
        if _bounded(reader("sz.000001"))["date"].to_pylist() != dates or Counter(
            d[:4] for d in dates
        ) != {
            "2021": 243,
            "2022": 242,
            "2023": 242,
            "2024": 242,
        }:
            raise ValueError("Calendar mismatch")
        session = {d: i for i, d in enumerate(dates)}
        names = []
        p = np.full((len(paths), len(dates), len(raw.BARS)), np.nan)
        for code in sorted(paths):
            table = _bounded(reader(code))
            ds = table["date"].to_pylist()
            if not ds:
                continue
            if ds != sorted(set(ds)):
                raise ValueError("Duplicate or unordered date in " + code)
            if set(table["adjustflag"].unique().to_pylist()) != {"3"} or set(
                table["code"].unique().to_pylist()
            ) != {code}:
                raise ValueError("Invalid unadjusted tape " + code)
            ids = [session[d] for d in ds]
            for j, key in enumerate(raw.BARS):
                values = table[key]
                values = pc.if_else(pc.equal(values, ""), None, values)
                p[len(names), ids, j] = pc.cast(values, pa.float64()).to_numpy()
            names.append(code)
    return names, dates, p[: len(names)]


def event_rows() -> tuple[list[dict], dict]:
    extra = json.loads(old.checked(old.EXTRA / "cohort.json", old.LOCK))["collection_order"]
    reference = old.actions(old.ROOT / old.SOURCES["events"]) + old._extra_events(extra)
    warm = supplement(BASE / "supplement")

    def term(r: dict, k: str) -> Decimal:
        return Decimal(str(r[k] or 0)) / 10

    rows = []
    for r in warm + market.m.reports(raw.OUT, "actions"):
        ex = r["EX_DIVIDEND_DATE"][:10]
        if not START <= ex <= CUTOFF:
            continue

        rows.append(
            dict(
                code=market.issuer(r),
                ex_date=ex,
                record_date=r["EQUITY_RECORD_DATE"][:10],
                announcement_date=r["NOTICE_DATE"][:10],
                cash_per_share_before_tax=term(r, "PRETAX_BONUS_RMB"),
                share_multiplier=1 + term(r, "BONUS_RATIO") + term(r, "IT_RATIO"),
            )
        )
    by_key = {(r["code"], r["ex_date"]): r for r in rows if r["ex_date"] <= LAST}
    verified, fallback = 0, []
    for e in reference:
        if not START <= e["ex_date"] <= LAST:
            continue
        r = by_key.get((e["code"], e["ex_date"]))
        if r is None:
            rows.append(e)
            fallback.append(e["event_id"])
        elif e["record_date"] != r["record_date"] or any(
            abs(float(e[k]) - float(r[k])) > 1e-6
            for k in ("cash_per_share_before_tax", "share_multiplier")
        ):
            raise ValueError("Mismatched historical distribution " + e["event_id"])
        else:
            verified += 1
    if verified + len(fallback) != 133:
        raise ValueError("Changed warmup control")
    return rows, dict(supplement=len(warm), matched=verified, local_only=fallback)


def load() -> tuple[Panel, dict]:
    names, dates, bars = load_prices()
    raw_events, evidence = event_rows()
    cash, multiplier, bad, stats = rights(names, dates, bars, raw_events)
    for key in evidence["local_only"]:
        c, d = key.split(":")
        if bad[names.index(c), dates.index(d)]:
            raise ValueError("Unverified local exception: " + key)
    book = market.equity(names)
    for code, records in book.items():
        book[code] = [r for r in records if r["effective"] <= CUTOFF and r["notice"] < CUTOFF]
    ends = {c: d for c, d in raw.endings().items() if d <= CUTOFF}
    active = np.isfinite(bars[:, dates.index("2022-01-04") :, 7])
    info = dict(
        archive=raw.PIN,
        raw_issuers=int(active.any(axis=1).sum()),
        raw_rows=int(active.sum()),
        calendar=dict(Counter(d[:4] for d in dates)),
        events=evidence | stats,
        endings=len(ends),
        size_events=sum(map(len, book.values())),
    )
    return Panel(names, dates, bars, book, cash, multiplier, bad, ends), info


def features(panel: Panel, i: int) -> tuple[pd.DataFrame, dict]:
    ids, cap, info = candidates(panel, i)
    if len(ids) < 20:
        raise ValueError("Insufficient coverage")
    s = slice(i - LOOKBACK, i + 1)
    x = market.matrix(
        list(cap),
        cap,
        panel.dates[i],
        panel.bars[ids, s],
        panel.cash[ids, s],
        panel.multiplier[ids, s],
    )
    if (
        tuple(x.columns) != COLUMNS
        or not x.index.is_unique
        or not np.allclose(x.mean(), 0, atol=1e-10)
        or not np.allclose(x.std(ddof=0), 1, atol=1e-10)
    ):
        raise ValueError("Invalid cross section")
    info["undefined_feature"] = len(ids) - len(x)
    excluded = sum(n for key, n in info.items() if key != "on_tape")
    if excluded + len(x) != info["on_tape"]:
        raise ValueError("Lost candidates")
    return x.rename_axis("code").reset_index().assign(signal=panel.dates[i]), info


def verify_returns(panel: Panel, i: int, ids: list[int], y: pd.DataFrame) -> int:
    """Recompute all labeled corporate actions and a deterministic sample of plain rows."""
    samples = y.gross_return.notna() & (y.has_rights | (y.index % 101 == 0))
    for k in np.flatnonzero(samples):
        c = ids[k]
        quantity, cash = Decimal(1), Decimal(0)
        for day in range(i + 2, i + 22):
            if panel.cash[c, day] or panel.multiplier[c, day] != 1:
                cash += quantity * Decimal(str(panel.cash[c, day]))
                quantity *= Decimal(str(panel.multiplier[c, day]))
        cost = Decimal(str(panel.bars[c, i + 1, 0]))
        value = quantity * Decimal(str(panel.bars[c, i + 21, 0])) + cash
        if abs(float(value / cost - 1) - y.gross_return.iat[k]) > 1e-10:
            raise ValueError("Label arithmetic mismatch")
    return int(samples.sum())


def build(out: Path) -> dict:
    start = time.monotonic()
    panel, provenance = load()
    print("Inputs", provenance, usage(start), flush=True)
    clock = windows(panel.dates)
    if Counter(clock.split) != {"train": 93, "bridge": 4, "validation": 44}:
        raise ValueError("Unexpected sample boundaries")
    _write_new(out / "folds.json", dict(folds=rolling_folds(clock)))
    _write_new(out / "calendar.json", dict(sessions=panel.dates))
    lookup = {c: i for i, c in enumerate(panel.codes)}
    stats = []
    writers = {}
    with ExitStack() as ctx:
        for j, w in enumerate(clock.itertuples()):
            x, counts = features(panel, w.offset)
            ids = [lookup[c] for c in x.code]
            y = labels(panel, w.offset, ids)
            if not x.code.equals(y.code) or not (y.gross_return.isna() == y.reason.ne("")).all():
                raise ValueError("X/Y identity mismatch")
            verified = verify_returns(panel, w.offset, ids, y)
            for name, frame in [("features", x), ("outcomes", y)]:
                path = out / f"{w.split}_{name}.parquet"
                t = pa.Table.from_pandas(frame, preserve_index=False)
                if path not in writers:
                    writers[path] = ctx.enter_context(
                        pq.ParquetWriter(path, t.schema, compression="zstd")
                    )
                writers[path].write_table(t)
            stats.append(
                counts
                | dict(
                    rows=len(x),
                    valid=int(y.gross_return.notna().sum()),
                    checked=verified,
                    halted=int(y.path_halt.sum()),
                    rights=int(y.has_rights.sum()),
                    entry_flags=int((y.entry_flag != "").sum()),
                    exit_flags=int((y.exit_flag != "").sum()),
                )
            )
            if j % 20 == 0:
                print(j + 1, w.signal, len(x), usage(start), flush=True)
                if usage(start)["peak_rss_mib"] > 2800:
                    raise MemoryError("Panel build exceeded memory budget")
    detail = pd.concat([clock, pd.DataFrame(stats)], axis=1)
    detail.to_csv(out / "windows.csv", index=False)
    return provenance | dict(
        features=list(COLUMNS),
        resources=usage(start),
        rows=int(detail.rows.sum()),
        labeled=int(detail.valid.sum()),
    )


def main() -> None:
    if len(sys.argv) != 1:
        raise ValueError("No study overrides")
    sys.addaudithook(_no_network)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    if any(
        os.environ.get(k) != "1"
        for k in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "BLIS_NUM_THREADS",
        )
    ):
        raise ValueError("Set thread budgets to 1")
    dest = BASE / "panel"
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=BASE) as tmp:
        stage = Path(tmp)
        meta = build(stage)
        meta["market_sources"] = market.sources()
        meta["outputs"] = {p.name: raw.fingerprint(p) for p in sorted(stage.iterdir())}
        meta["inputs"] = {
            str(p.relative_to(raw.ROOT)): raw.fingerprint(p)
            for p in [
                PLAN,
                Path(__file__).resolve(),
                raw.ROOT / "src/qtrade/data/research_training_panel.py",
                raw.ROOT / "src/qtrade/data/research_panel_actions.py",
                Path(market.__file__),
                *sorted((BASE / "supplement").glob("*.gz")),
            ]
        }
        _write_new(stage / "manifest.json", meta)
        print("Complete", meta["rows"], meta["labeled"], meta["resources"], flush=True)
        if dest.exists():
            raise FileExistsError(dest)
        stage.rename(dest)


if __name__ == "__main__":
    main()
