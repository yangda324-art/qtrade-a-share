"""Bounded, read-only conversion from the public BaoStock snapshot. Never extract TAR paths."""

from __future__ import annotations

import json
import re
import sys
import tarfile
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from qtrade.data.research_elastic_market import read
from scripts.audit_elastic_transfer import settings
from scripts.holdout_workspace import ROOT
from scripts.prepare_elastic_history import days
from scripts.study_core_screen import _write_new, usage

OUT = ROOT / "data/research/ashare_elastic_market_v1"
ARCHIVE = OUT / "a-share-raw-v0.tar"
PIN = "9e5d9d7386f695f5b255b4d44adb435aec410c5df4276f8db44be111deed0d35"
URL = "https://github.com/noblechang/a-share-data/releases/download/FREE_DATA_v0/a-share-raw-v0.tar"
BARS = ("open", "high", "low", "close", "preclose", "volume", "amount", "tradestatus", "isST")
MEMBER = re.compile(r"^raw/bars_daily/CN_(SSE|SZSE)_([0-9]{6})\.parquet$")
STOCK = re.compile(r"^(?:sh\.(?:600|601|603|605|688)|sz\.(?:000|001|002|003|300|301))\d{3}$")


def fingerprint(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024**2):
            h.update(chunk)
    return h.hexdigest()


def calendar() -> list[str]:
    dates = days() + settings()[2][240:]
    if len(dates) != 967 or dates != sorted(set(dates)):
        raise ValueError("Unexpected calendar")
    return dates


def endings() -> dict:
    result = {}
    for market in ["sh", "sz"]:
        for row in read(OUT / (market + "_ends.json.gz"))["records"]:
            c = market + "." + row[0]
            if STOCK.fullmatch(c) and "2022-01-06" <= row[3] <= "2025-12-31":
                if c in result and result[c] != row[3]:
                    raise ValueError("Duplicated ticker in delisting file")
                result[c] = row[3]
    return result


def convert() -> None:
    start = time.monotonic()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    if ARCHIVE.stat().st_size != 927546368 or fingerprint(ARCHIVE) != PIN:
        raise ValueError("Release integrity")
    dates = calendar()
    key = {d: i for i, d in enumerate(dates)}
    names = []
    excluded = []
    with tarfile.open(ARCHIVE, mode="r:") as t:
        for f in t:
            if m := MEMBER.fullmatch(f.name):
                code = ("sh." if m[1] == "SSE" else "sz.") + m[2]
                if not f.isfile() or f.size > 2 * 1024**2:
                    raise ValueError("Unexpected member")
                if STOCK.fullmatch(code):
                    names.append(code)
                else:
                    excluded.append(code)
        if len(names) != len(set(names)) or not 4800 <= len(names) <= 6000:
            raise ValueError("File universe")
        print("Members", len(names), excluded[:10], flush=True)
        names.sort()
        rows = {c: i for i, c in enumerate(names)}
        target = OUT / "prices.npy"
        if target.exists():
            raise FileExistsError("Dataset already built")
        prices = np.lib.format.open_memmap(
            target, mode="w+", dtype=np.float64, shape=(len(names), len(dates), len(BARS))
        )
        prices[:] = np.nan
        count = 0
        for f in t.getmembers():
            if not (m := MEMBER.fullmatch(f.name)):
                continue
            c = ("sh." if m[1] == "SSE" else "sz.") + m[2]
            if c not in rows:
                continue
            pf = pq.ParquetFile(pa.BufferReader(t.extractfile(f).read()))
            if pf.metadata.num_rows > 5500:
                raise ValueError("Rows per symbol")
            block = pf.read(columns=["date", "code", "adjustflag", *BARS], use_threads=False)
            block = block.filter(
                pc.and_(
                    pc.greater_equal(block["date"], dates[0]),
                    pc.less_equal(block["date"], dates[-1]),
                )
            )
            if not len(block):
                continue
            ds = block["date"].to_pylist()
            if (
                set(block["code"].unique().to_pylist()) != {c}
                or set(block["adjustflag"].unique().to_pylist()) != {"3"}
                or ds != sorted(set(ds))
            ):
                raise ValueError(f"Schema drift: {c}")
            idx = [key[d] for d in ds]
            for j, k in enumerate(BARS):
                col = block[k]
                col = pc.if_else(pc.equal(col, ""), None, col)
                prices[rows[c], idx, j] = pc.cast(col, pa.float64()).to_numpy()
            count += len(idx)
        prices.flush()
    info = dict(
        names=names,
        dates=dates,
        pin=PIN,
        url=URL,
        sha256=fingerprint(target),
        rows=count,
        excluded=excluded,
    )
    _write_new(OUT / "prices.json", info)
    print("Rows", count, usage(start))


def data() -> tuple:
    obj = json.loads((OUT / "prices.json").read_bytes())
    if (
        obj["dates"] != calendar()
        or obj["pin"] != PIN
        or fingerprint(OUT / "prices.npy") != obj["sha256"]
    ):
        raise ValueError("Price archive drift")
    return (
        obj["names"],
        obj["dates"],
        np.load(OUT / "prices.npy", mmap_mode="r", allow_pickle=False),
    )


if __name__ == "__main__" and sys.argv[1:] == ["convert"]:
    convert()
