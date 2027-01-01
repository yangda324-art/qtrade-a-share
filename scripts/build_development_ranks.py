"""Rebuild the 677 atlas columns on Phase 1 development rosters, without labels."""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from qtrade.data.research_amihud_size import known_size
from qtrade.data.research_cost_basis import listed_history
from qtrade.data.research_training_panel import rights
from qtrade.strategies import research_broker_factors as broker
from qtrade.strategies import research_public_alphas as public
from qtrade.strategies.research_factor_atlas import ALIASES, CONSTANTS, indicators
from qtrade.strategies.research_factor_library import alpha158
from scripts import build_ashare_training as stage
from scripts import build_factor_atlas as atlas
from scripts import prepare_elastic_market as raw

NAME = "ashare_factor_selection_v1"
PLAN = raw.ROOT / "research" / NAME / "PLAN.md"
PIN = "7df5cdc53e6e763c5d8b4fe71b9c224e5b8a6be9dad0ae1f991310292169f1d3"
PANEL = stage.BASE / "panel"
OUT = stage.BASE.parent / NAME
RANKS = OUT / "ranks"
LAST = "2023-11-28"


def history(codes: list[str]) -> tuple:
    """Bound the mixed raw archive before numeric conversion; no post-signal bars."""
    if raw.fingerprint(raw.ARCHIVE) != raw.PIN:
        raise ValueError("Unknown archive")
    with tarfile.open(raw.ARCHIVE, "r:") as archive:
        files = {}
        for entry in archive:
            m = raw.MEMBER.fullmatch(entry.name)
            if m:
                key = ("sh." if m[1] == "SSE" else "sz.") + m[2]
                if key in files or not entry.isfile() or entry.size > 2 * 1024**2:
                    raise ValueError("Unexpected archive member")
                files[key] = entry

        def read(code: str) -> pa.Table:
            src = pa.BufferReader(archive.extractfile(files[code]).read())
            frame = pq.ParquetFile(src).read(
                columns=["date", "code", "adjustflag", *raw.BARS], use_threads=False
            )
            d = frame["date"]
            return frame.filter(pc.and_(pc.greater_equal(d, stage.START), pc.less_equal(d, LAST)))

        days = read("sh.600000")["date"].to_pylist()
        if days != read("sz.000001")["date"].to_pylist() or len(days) != 704:
            raise ValueError("Unexpected calendar")
        ix = {d: j for j, d in enumerate(days)}
        bars = np.full((len(codes), len(days), len(raw.BARS)), np.nan)
        for i, c in enumerate(codes):
            table = read(c)
            dates = table["date"].to_pylist()
            if (
                dates != sorted(set(dates))
                or table["code"].unique().to_pylist() != [c]
                or table["adjustflag"].unique().to_pylist() != ["3"]
            ):
                raise ValueError("Invalid tape: " + c)
            ids = [ix[d] for d in dates]
            for j, field in enumerate(raw.BARS):
                col = table[field]
                bars[i, ids, j] = pc.cast(
                    pc.if_else(pc.equal(col, ""), None, col), pa.float64()
                ).to_numpy()
    cash, mult, bad, _ = rights(codes, days, bars, stage.event_rows()[0])
    book = stage.market.equity(codes)
    for c in codes:
        book[c] = [r for r in book[c] if r["notice"] < LAST and r["effective"] <= LAST]
    shares = np.array([listed_history(days, book[c], LAST) for c in codes])
    return days, bars, cash, mult, bad, book, shares


def factors(
    codes: list,
    bars: np.ndarray,
    cash: np.ndarray,
    mult: np.ndarray,
    cap: np.ndarray,
    listed: np.ndarray,
) -> pd.DataFrame:
    """Same linked OHLC, split-only volume and current cross-section as the atlas."""
    raw_bars = bars[:, 1:].transpose(1, 0, 2)
    o, h, lo, c, _, v, a = [np.ascontiguousarray(x) for x in raw_bars[:, :, :7].transpose(2, 0, 1)]
    m = mult[:, 1:].T
    ret = (c * m + cash[:, 1:].T) / bars[:, :-1, 3].T - 1
    p = a / v
    if (
        not np.isfinite(ret).all()
        or (ret <= -1).any()
        or (v <= 0).any()
        or (raw_bars[:, :, 7] != 1).any()
        or (p < lo - 0.011).any()
        or (p > h + 0.011).any()
    ):
        raise ValueError("Invalid tape or VWAP")
    turnover = v[-21:] / listed
    turnover[(turnover > 1) | (turnover <= 0)] = np.nan
    aux = broker.components(raw_bars[-24:, :, :4], ret[-24:])
    shadows = broker.signed_scores(
        pd.DataFrame(aux, index=codes, columns=broker.FACTORS[:3]).assign(total=cap)
    )
    linked = (1 + ret).cumprod(axis=0)
    scale = linked / linked[-1] * c[-1] / c
    o, h, lo, c, p = ((x * scale).round(10) for x in (o, h, lo, c, p))
    v = (v * m[::-1].cumprod(axis=0)[::-1] / m).round(10)
    short = np.stack([x[-61:] for x in (o, h, lo, c, v, p)], axis=2)
    fields = alpha158(short[:, :, :4], v[-61:], a[-1] / v[-1])
    fields.update(
        Amount_Mean_20D=a[-20:].mean(axis=0),
        ILLIQ_20D=(np.abs(ret[-20:]) / a[-20:]).mean(axis=0) * 1e8,
        Volatility_60D=ret[-60:].std(axis=0, ddof=1),
        Price_Chg20D=np.prod(1 + ret[-20:], axis=0) - 1,
        Price_Chg120D=np.prod(1 + ret[-120:], axis=0) - 1,
    )
    args = o, h, lo, c, v, p, ret, a
    fields.update({f"W{k:03}": x for k, x in public._world(*args, cap).items()})
    fields.update({f"G{k:03}": x for k, x in public._guotai(*args).items()})
    fields.update(public._brokers(o, c, h, lo, turnover, cap, codes))
    extra = indicators(short[-60:])
    for alias, key in ALIASES.items():
        if not np.allclose(extra.pop(alias), fields[key], atol=1e-10, rtol=1e-8):
            raise ValueError("Changed alias " + alias)
    for key in CONSTANTS:
        if not np.allclose(extra.pop(key), 1):
            raise ValueError("Changed constant " + key)
    fields.update(extra)
    return pd.DataFrame(fields, index=codes).join(shadows).replace([np.inf, -np.inf], np.nan)


def build(out: Path, prefix: str | None = None) -> None:
    started = time.monotonic()
    atlas.checked(PLAN, PIN)
    roster = (
        pq.ParquetFile(PANEL / "train_features.parquet")
        .read(columns=["signal", "code"], use_threads=False)
        .to_pandas()
    )
    codes = sorted(roster.code.unique())
    if (len(codes), len(roster), roster.signal.max()) != (4771, 374316, LAST):
        raise ValueError("Unexpected development input")
    days, bars, cash, mult, bad, book, shares = history(codes)
    positions = {c: i for i, c in enumerate(codes)}
    if sorted(roster.signal.unique()) != days[243::5]:
        raise ValueError("Signal grid mismatch")
    out.mkdir(parents=True, exist_ok=bool(prefix))
    existing = sorted(out.glob("*.npz"))
    if prefix and (
        sha256("".join(raw.fingerprint(p) for p in existing).encode()).hexdigest() != prefix
        or [p.stem for p in existing] != days[243::5][: len(existing)]
    ):
        raise ValueError("Incomplete or changed prefix")
    sources = atlas.catalog()
    stamps = {}
    excluded = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        vwap = bars[:, :, 6] / bars[:, :, 5]
        invalid = (vwap < bars[:, :, 2] - 0.011) | (vwap > bars[:, :, 1] + 0.011)
    for n, (d, frame) in enumerate(roster.groupby("signal"), 1):
        j = days.index(d)
        names = frame.code.tolist()
        ids = [positions[c] for c in names]
        s = slice(j - 240, j + 1)
        if bad[ids, j - 239 : j + 1].any() or not frame.code.is_unique:
            raise ValueError("Reset or duplicate on " + d)
        mask = invalid[ids, j - 239 : j + 1]
        if mask.any():
            excluded[d] = [
                (names[row], days[j - 239 + h]) for row, h in zip(*np.where(mask), strict=True)
            ]
        if n <= len(existing):
            if mask.any():
                raise ValueError("Invalid completed window")
            with np.load(existing[n - 1], allow_pickle=False) as f:
                if not np.array_equal(names, f["codes"]) or f["ranks"].shape != (len(names), 677):
                    raise ValueError("Wrong prefix roster")
            stamps[d] = raw.fingerprint(existing[n - 1])
            continue
        ids = np.asarray(ids)[~mask.any(axis=1)]
        clean = [codes[i] for i in ids]
        cap = np.array(
            [
                float(known_size(book[c], d, bars[i, j, 3])["total"])
                for c, i in zip(clean, ids, strict=True)
            ]
        )
        x = factors(
            clean, bars[ids, s], cash[ids, s], mult[ids, s], cap, shares[ids, j - 20 : j + 1].T
        )
        x = x.reindex(names)
        if n == len(existing) + 1:
            if not set(sources).issubset(x.columns):
                raise ValueError("Missing public columns")
            manifest = atlas.manifest(list(x), sources)
            if existing:
                if list(x) != pd.read_csv(out / "catalog.csv").factor.tolist():
                    raise ValueError("Wrong prefix schema")
            else:
                manifest.to_csv(out / "catalog.csv", index_label="factor", mode="x")
        if not x.columns.equals(manifest.index) or len(x) > 32767:
            raise ValueError("Changed roster")
        ranks = (2 * x.rank()).fillna(0).to_numpy(dtype=np.uint16)
        path = out / (d + ".npz")
        with path.open("xb") as f:
            np.savez(f, codes=np.array(names), ranks=ranks)
        stamps[d] = raw.fingerprint(path)
        if n == 1 or n % 5 == 0:
            print(n, d, stage.usage(started), flush=True)
    audit = dict(
        archive=raw.PIN,
        plan=PIN,
        files=stamps,
        usage=stage.usage(started),
        excluded=excluded,
        prefix=prefix,
    )
    with (out / "audit.json").open("x") as f:
        json.dump(audit, f, indent=2)
    print(audit["usage"])


if __name__ == "__main__":
    sys.addaudithook(stage._no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-digest")
    build(RANKS, parser.parse_args().resume_digest)
