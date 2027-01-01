"""One-way 2024 scoring: no outcomes, fitting, model selection or network."""

from __future__ import annotations

import gzip
import json
import re
import sys
import time
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scripts import build_development_ranks as bd
from scripts import study_fixed_models as dev
from scripts.build_development_ranks import PANEL, raw, stage

NAME = "ashare_fixed_validation_v1"
OUT = dev.OUT.parent / NAME
PLAN = raw.ROOT / "research" / NAME / "PLAN.md"
PIN = "52d592f03add689b4bdeb225a3045925e0cc9f5898e590d3298168926493166a"
MODELS = list(dev.fm.MODELS)
END = "2024-12-31"


def checked(path: Path, expected: str) -> Path:
    if raw.fingerprint(path) != expected:
        raise ValueError("Changed input: " + str(path))
    return path


def protocol() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    checked(PLAN, PIN)
    audit = checked(
        dev.OUT / "audit.json", "dfb182a7970ce27049496f0add48e8612ed524e1f196a35faf1b2a102af95dfc"
    )
    meta = json.loads(audit.read_text())
    for key, stamp in meta["files"].items():
        checked(raw.ROOT / key, stamp)
    checked(dev.roll.FIXED, dev.roll.REFERENCE)
    fixed = pd.read_csv(dev.roll.FIXED).set_index("factor").direction.sort_index()
    weights = pd.read_csv(
        checked(dev.OUT / "weights.csv", meta["outputs"]["weights.csv"]),
        float_precision="round_trip",
    )
    fits = weights[weights.period == "refit"].set_index("model").loc[MODELS]
    coef = fits[fixed.index]
    if (
        len(fixed) != 136
        or list(weights.columns[7:]) != list(fixed.index)
        or not np.array_equal(fits[["a", "b"]], [[0, 0], [0, 0], [0, 0.4], [0.02, 0.4]])
        or not np.array_equal((coef != 0).sum(axis=1), [136, 136, 136, 24])
        or not np.allclose(coef.loc["equal"], fixed / 136)
    ):
        raise ValueError("Frozen model mismatch")
    manifest = json.loads(
        checked(
            PANEL / "manifest.json",
            "1f3f51e04de9228986ea6000889043543d4429815dcc82ecf1e46932250b82cd",
        ).read_text()
    )
    files = manifest["outputs"]
    clock = pd.read_csv(checked(PANEL / "windows.csv", files["windows.csv"]))
    clock = clock.loc[clock.split == "validation"].reset_index(drop=True)
    if (
        len(clock) != 44
        or clock.signal.min() != "2024-01-03"
        or clock.exit.max() != "2024-12-25"
        or not (clock.offset.diff().dropna() == 5).all()
    ):
        raise ValueError("Unexpected validation calendar")
    return manifest, clock, coef


def read_slice(path: Path, index: dict, codes: list[str], dates: list[str]) -> tuple:
    """Seek each ticker separately, without a memmap or read-ahead past the last session."""
    start = index["dates"].index(dates[0])
    n = len(dates)
    if dates != index["dates"][start : start + n] or max(dates) > END or min(dates) < "2023":
        raise ValueError("Unapproved price interval")
    ids = {c: i for i, c in enumerate(index["names"])}
    digest = sha256()
    with path.open("rb", buffering=0) as f:
        if np.lib.format.read_magic(f) != (1, 0):
            raise ValueError("Unknown tape header")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        if shape != (len(ids), len(index["dates"]), 9) or fortran or dtype != np.float64:
            raise ValueError("Unexpected tape layout")
        offset = f.tell()
        step = shape[2] * dtype.itemsize
        bars = np.empty((len(codes), n, 9))
        for i, c in enumerate(codes):
            f.seek(offset + (ids[c] * shape[1] + start) * step)
            data = f.read(n * step)
            digest.update(c.encode())
            digest.update(data)
            bars[i] = np.frombuffer(data, dtype=dtype).reshape(n, 9)
    return bars, digest.hexdigest()


def dated_rows(sources: dict, kind: str, field: str):
    """Pinned reverse-date pages. Project only eligible records from the boundary page."""
    marker = re.compile(rb'"' + field.encode() + rb'": "(\d{4}-\d\d-\d\d)')
    for key in sorted((k for k in sources if k.startswith(kind + "/")), reverse=True):
        path = checked(raw.OUT / key, sources[key])
        with gzip.open(path, "rb") as f:
            blob = f.read()
        dates = marker.findall(blob)
        if not dates or dates != sorted(dates, reverse=True):
            raise ValueError("Bad corporate archive ordering")
        if dates[0] > END.encode():
            # Only the suffix through END is deserialized. Never open newer pages.
            keep = sum(d <= END.encode() for d in dates)
            if keep:
                first = list(marker.finditer(blob))[-keep].start()
                start = blob.rindex(b'{"SECUCODE":', 0, first)
                rows, _ = json.JSONDecoder().raw_decode("[" + blob[start:].decode())
                if len(rows) != keep:
                    raise ValueError("Bad date projection")
                yield from rows
            return
        yield from json.loads(blob)["response"]["result"]["data"]


def corporate(sources: dict, codes: list[str], days: list[str]) -> tuple:
    book = {c: [] for c in codes}

    def add(r: dict) -> None:
        c = stage.market.issuer(r)
        d, a = r["END_DATE"][:10], r["NOTICE_DATE"][:10]
        effective = max(d, (r["LISTING_DATE"] or d)[:10])
        if c in book and a < days[-1] and effective <= days[-1]:
            book[c].append(
                dict(
                    change=d,
                    notice=a,
                    effective=effective,
                    shares=r["TOTAL_SHARES"],
                    listed=r["LISTED_A_SHARES"],
                )
            )

    for r in dated_rows(sources, "equity", "END_DATE"):
        add(r)
    for key in sorted(k for k in sources if k.startswith("before_")):
        for r in stage.market.m.read(checked(raw.OUT / key, sources[key]))["response"]["result"][
            "data"
        ]:
            add(r)
    events = []

    def term(r: dict, k: str) -> Decimal:
        return Decimal(str(r[k] or 0)) / 10

    for r in dated_rows(sources, "actions", "EX_DIVIDEND_DATE"):
        ex = r["EX_DIVIDEND_DATE"][:10]
        c = stage.market.issuer(r)
        if c in book and days[0] < ex <= days[-1]:
            events.append(
                dict(
                    code=c,
                    ex_date=ex,
                    record_date=r["EQUITY_RECORD_DATE"][:10],
                    announcement_date=r["NOTICE_DATE"][:10],
                    cash_per_share_before_tax=term(r, "PRETAX_BONUS_RMB"),
                    share_multiplier=1 + term(r, "BONUS_RATIO") + term(r, "IT_RATIO"),
                )
            )
    return book, events


def history(manifest: dict, codes: list[str]) -> tuple:
    sources = manifest["market_sources"]
    index = json.loads(checked(raw.OUT / "prices.json", sources["prices.json"]).read_text())
    calendar = checked(PANEL / "calendar.json", manifest["outputs"]["calendar.json"])
    dates = [d for d in json.loads(calendar.read_text())["sessions"] if "2023" <= d <= END]
    if len(dates) != 484 or index["pin"] != raw.PIN:
        raise ValueError("Wrong calendar or price archive")
    bars, digest = read_slice(raw.OUT / "prices.npy", index, codes, dates)
    book, events = corporate(sources, codes, dates)
    return dates, bars, digest, book, events


def score(out: Path) -> None:
    start = time.monotonic()
    manifest, clock, coef = protocol()
    path = "validation_features.parquet"
    checks = ["Price_Chg20D", "Price_Chg120D", "Volatility_60D"]
    x = (
        pq.ParquetFile(checked(PANEL / path, manifest["outputs"][path]))
        .read(columns=["code", "signal", *checks], use_threads=False)
        .to_pandas()
    )
    if sorted(x.signal.unique()) != clock.signal.tolist():
        raise ValueError("Wrong signal dates")
    codes = sorted(x.code.unique())
    days, bars, digest, book, events = history(manifest, codes)
    pos = {c: i for i, c in enumerate(codes)}
    cash, mult, bad, _ = bd.rights(codes, days, bars, events)
    shares = np.array([bd.listed_history(days, book[c], END) for c in codes])
    with np.errstate(invalid="ignore", divide="ignore"):
        vwap = bars[:, :, 6] / bars[:, :, 5]
        invalid = (vwap < bars[:, :, 2] - 0.011) | (vwap > bars[:, :, 1] + 0.011)
    stamps, excluded = {}, {}
    out.mkdir(parents=True, exist_ok=False)
    for n, (d, frame) in enumerate(x.groupby("signal"), 1):
        j = days.index(d)
        ids = np.array([pos[c] for c in frame.code])
        if j < 240 or bad[ids, j - 239 : j + 1].any() or not frame.code.is_unique:
            raise ValueError("Unverified history on " + d)
        mask = invalid[ids, j - 239 : j + 1].any(axis=1)
        ids = ids[~mask]
        clean = [codes[i] for i in ids]
        cap = np.array(
            [
                float(bd.known_size(book[c], d, bars[i, j, 3])["total"])
                for c, i in zip(clean, ids, strict=True)
            ]
        )
        window = slice(j - 240, j + 1)
        factors = bd.factors(
            clean,
            bars[ids, window],
            cash[ids, window],
            mult[ids, window],
            cap,
            shares[ids, j - 20 : j + 1].T,
        )
        reference = frame.set_index("code").loc[clean, checks]
        overlap = factors[checks].rank().corrwith(reference.rank())
        if not (overlap > 0.99999).all():
            raise ValueError(f"Inconsistent prior features: {overlap}")
        ranks = (2 * factors[coef.columns].rank()).fillna(0).to_numpy(dtype=np.uint16)
        keep = ranks.any(axis=1)
        scores = dev.fm.matrix(ranks[keep]) @ coef.to_numpy().T
        names = np.array(clean)[keep]
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite score")
        excluded[d] = sorted(set(frame.code) - set(names))
        dest = out / (d + ".npz")
        with dest.open("xb") as f:
            np.savez(f, codes=names, ranks=ranks[keep], scores=scores)
        stamps[d] = raw.fingerprint(dest)
        if n == 1 or n % 5 == 0:
            print(n, d, stage.usage(start), flush=True)
    audit = dict(
        plan=PIN,
        script=raw.fingerprint(Path(__file__)),
        tape=digest,
        dates=stamps,
        models=MODELS,
        excluded=excluded,
        usage=stage.usage(start),
    )
    with (out / "predictions.json").open("x") as f:
        json.dump(audit, f, indent=2)
    print(audit["usage"])


if __name__ == "__main__":
    sys.addaudithook(stage._no_network)
    score(OUT)
