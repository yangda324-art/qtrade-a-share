"""Market-wide historical ranking with the frozen 18-input, 11-active Elastic Net."""

from __future__ import annotations

import gzip
import json
import sys
import tarfile
import time
from collections import Counter
from decimal import Decimal as D

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from qtrade.data import research_elastic_market as m
from qtrade.data.research_amihud_size import known_size
from qtrade.strategies.research_broker_factors import components as shadows
from qtrade.strategies.research_w036 import components
from qtrade.strategies.research_w036_e import design, price_terms
from scripts import study_elastic_history as h
from scripts.holdout_workspace import checked
from scripts.prepare_elastic_market import ARCHIVE, BARS, OUT, data, endings, fingerprint
from scripts.study_core_screen import _write_new, styles, usage

YEARS = ("2023", "2024", "2025")
PRIOR = OUT.parent / "ashare_elastic_combined_v1"


def prices() -> tuple:
    names, dates, p = data()
    # Preserve a single issuer ID. The exchange code changed at the 2025-02-17 open.
    j = dates.index("2025-02-17")
    with tarfile.open(ARCHIVE, "r:") as t:
        f = t.getmember("raw/bars_daily/CN_SZSE_302132.parquet")
        df = pq.read_table(pa.BufferReader(t.extractfile(f).read()), use_threads=False).to_pandas(
            ignore_metadata=True
        )
    frame = df.set_index("date").loc[dates]
    if set(frame.code) != {"sz.302132"} or set(frame.adjustflag) != {"3"}:
        raise ValueError("Bad continuation")
    x = frame[list(BARS)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    i = names.index("sz.300114")
    if not np.allclose(p[i, :j, :7], x[:j, :7], atol=1e-5, rtol=0, equal_nan=True):
        raise ValueError("Ticker link disagreement")
    # A private memory map protects the immutable source file.
    p = np.load(OUT / "prices.npy", mmap_mode="c", allow_pickle=False)
    p[i, j:] = x[j:]
    return names, dates, p


def issuer(r: dict) -> str:
    return r["SECUCODE"][-2:].lower() + "." + r["SECURITY_CODE"]


def equity(names: list) -> dict:
    book = {c: [] for c in names}
    records = m.reports(OUT, "equity")
    for f in sorted(OUT.glob("before_*.json.gz")):
        records.extend(m.read(f)["response"]["result"]["data"])
    for r in records:
        c = issuer(r)
        if c not in book:
            continue
        d = r["END_DATE"][:10]
        a = r["NOTICE_DATE"][:10]
        book[c].append(
            dict(
                change=d,
                notice=a,
                effective=max(d, (r["LISTING_DATE"] or d)[:10]),
                shares=r["TOTAL_SHARES"],
                listed=r["LISTED_A_SHARES"],
            )
        )
    return book


def actions(names: list, dates: list, p: np.ndarray) -> tuple:
    index = {c: i for i, c in enumerate(names)}
    days = {d: i for i, d in enumerate(dates)}
    events = {}
    for r in m.reports(OUT, "actions"):
        c = issuer(r)
        ex = r["EX_DIVIDEND_DATE"][:10]
        if c not in index or ex <= dates[0]:
            continue
        record, notice = r["EQUITY_RECORD_DATE"][:10], r["NOTICE_DATE"][:10]
        e = events.setdefault(
            (c, ex), dict(record=record, notice=notice, cash=D(0), bonus=D(0), cap=D(0), rows=0)
        )
        if (record, notice) != (e["record"], e["notice"]):
            raise ValueError("Multiple distribution schedules")
        for k, f in zip(
            ["cash", "bonus", "cap"], ["PRETAX_BONUS_RMB", "BONUS_RATIO", "IT_RATIO"], strict=True
        ):
            e[k] += D(str(r[f] or 0)) / 10
        e["rows"] += 1
    # Abnormal raw ex-references are masked only after the event becomes observable.
    dv = np.zeros(p.shape[:2])
    mult = np.ones(p.shape[:2])
    bad = np.zeros(p.shape[:2], dtype=bool)
    for (c, d), e in events.items():
        i, j = index[c], days[d]
        if not (
            e["notice"] <= e["record"] == dates[j - 1] and min(e["cash"], e["bonus"], e["cap"]) >= 0
        ):
            bad[i, j] = True
        dv[i, j] = float(e["cash"])
        mult[i, j] = float(1 + e["bonus"] + e["cap"])
    delta = np.abs((p[:, :-1, 3] - dv[:, 1:]) / mult[:, 1:] - p[:, 1:, 4])
    bad[:, 1:] |= delta > 0.011
    return events, dv, mult, bad


def matrix(
    codes: list, cap: dict, day: str, q: np.ndarray, cash: np.ndarray, mult: np.ndarray
) -> pd.DataFrame:
    """Array layout: security x 241 days x fields. Preserve the reference rank populations."""
    raw = q[:, 1:, :7].transpose(1, 0, 2)
    m = mult[:, 1:].T
    ret = (raw[:, :, 3] * m + cash[:, 1:].T) / q[:, :-1, 3].T - 1
    aux = shadows(raw[-24:, :, :4], ret[-24:])
    keep = np.isfinite(aux).all(axis=1)
    raw = raw[:, keep, :]
    m = m[:, keep]
    # Preserve the reference array's summation order, including exact ties in price gaps.
    ret = np.ascontiguousarray(ret[:, keep])
    idx = pd.Index(codes)[keep]
    o, c, v, a = [raw[:, :, k] for k in [0, 3, 5, 6]]
    linked = (1 + ret).cumprod(axis=0)
    scale = linked / linked[-1] * c[-1] / c
    o, c, p = ((z * scale).round(10) for z in (o, c, a / v))
    v = (v * m[::-1].cumprod(axis=0)[::-1] / m).round(10)
    # The original factor table supplies just these four columns to styles().
    fields = pd.DataFrame(
        dict(
            Price_Chg20D=np.prod(1 + ret[-20:], axis=0) - 1,
            Price_Chg120D=np.prod(1 + ret[-120:], axis=0) - 1,
            Volatility_60D=ret[-60:].std(axis=0, ddof=1),
            Amount_Mean_20D=np.ascontiguousarray(a[-20:]).mean(axis=0),
        ),
        index=idx,
    )
    parts = components(o, c, v, p, ret, a)
    parts.index = idx
    parts = parts.dropna()
    ix = parts.index
    prices = price_terms(
        pd.Series(o[-1], index=idx).loc[ix],
        pd.Series(c[-1], index=idx).loc[ix],
        pd.Series(np.ascontiguousarray(c[-200:]).mean(axis=0), index=idx).loc[ix],
    )
    frame = design(prices, styles(fields.loc[ix], cap, day), parts)[list(h.base.COLUMNS)]
    if not np.isfinite(frame.to_numpy()).all() or not frame.index.is_unique:
        raise ValueError("Non-finite scores")
    return frame


def row(c: str, d: str, x: np.ndarray) -> dict:
    return dict(
        vendor_code=c,
        session_date=d,
        **{k: float(v) for k, v in zip(BARS[:7], x[:7], strict=True)},
        adjustflag="3",
        vendor_trade_status=str(int(x[7])),
        vendor_is_st=str(int(x[8])),
        observed_activity_blocked=bool(x[7] != 1 or x[5] <= 0 or x[6] <= 0),
    )


def reference(
    past: list,
    codes: list,
    cap: dict,
    q: np.ndarray,
    dv: np.ndarray,
    mult: np.ndarray,
    w: pd.Series,
) -> float:
    tape = {d: {c: row(c, d, q[i, j]) for i, c in enumerate(codes)} for j, d in enumerate(past)}
    active = {
        (codes[i], past[j]): dict(
            announcement_date=past[j - 1],
            share_multiplier=mult[i, j],
            cash_per_share_before_tax=dv[i, j],
        )
        for i, j in zip(*np.where((dv != 0) | (mult != 1)), strict=True)
        if j
    }
    ref, _ = h.base.prior._matrix(past, {c: cap[c] for c in codes}, tape, active)
    ref = ref[list(h.base.COLUMNS)]
    fast = matrix(codes, cap, past[-1], q, dv, mult)
    pd.testing.assert_frame_equal(ref, fast, atol=1e-10, rtol=0)
    if h.base.top(ref @ w) != h.base.top(fast @ w):
        raise ValueError("Reference portfolio changed")
    return float(np.max(np.abs((ref @ w) - (fast @ w))))


def signal(i: int, universe: tuple, w: pd.Series, test: bool = False) -> tuple:
    names, dates, p, book, dv, mult, bad, ends = universe
    d = dates[i]
    s = slice(i - 240, i + 1)
    if i < 240:
        raise ValueError("Missing warmup")
    valid = (
        np.isfinite(p[:, i - 240, 3])
        & (p[:, i, 8] == 0)
        & np.all(p[:, i - 239 : i + 1, 7] == 1, axis=1)
    )
    active = np.where(valid)[0]
    flags = Counter()
    ids = []
    cap = {}
    for j in active:
        c = names[j]
        if c in ends and ends[c] <= d:
            flags["ended"] += 1
            continue
        if bad[j, i - 239 : i + 1].any():
            flags["unresolved_adjustment"] += 1
            continue
        valuation = known_size(book[c], d, float(p[j, i, 3]))
        if valuation["status"] != "ok":
            flags[valuation["status"]] += 1
            continue
        ids.append(j)
        cap[c] = valuation
    codes = list(cap)
    q, pay, factor = p[ids, s, :], dv[ids, s], mult[ids, s]
    if not np.isfinite(q[:, 1:]).all() or (q[:, 1:, :7] <= 0).any():
        raise ValueError(f"Unreliable market day {d}")
    diff = None
    if test:
        pick = np.linspace(0, len(ids) - 1, 160, dtype=int)
        diff = reference(
            dates[s], [codes[j] for j in pick], cap, q[pick], pay[pick], factor[pick], w
        )
    fast = matrix(codes, cap, d, q, pay, factor)
    score = fast @ w
    flags["undefined_features"] = len(cap) - len(score)
    return score, dict(
        date=d,
        on_tape=int(np.isfinite(p[:, i, 7]).sum()),
        after_activity=int(valid.sum()),
        excluded=dict(flags),
        scored=len(score),
        reference_diff=diff,
    )


def inputs() -> tuple:
    n, d, p = prices()
    book = equity(n)
    events, dv, mult, bad = actions(n, d, p)
    return (n, d, p, book, dv, mult, bad, endings()), events


def clock(y: str, dates: list) -> list:
    reg = json.loads((PRIOR / y / "registration.json").read_bytes())
    plan = json.loads(gzip.decompress(checked(PRIOR / y / "signals.json.gz", reg["signals"])))[
        "plan"
    ]
    tick = list(plan)
    start = dates.index(tick[0])
    if tick != dates[start : start + 221 : 10] or len(tick) != 23 or any(d[:4] != y for d in tick):
        raise ValueError("Annual ranking dates changed")
    return tick


def sources() -> dict:
    files = [
        *OUT.glob("actions/*.json.gz"),
        *OUT.glob("equity/*.json.gz"),
        *OUT.glob("before_*.json.gz"),
        *OUT.glob("*_ends.json.gz"),
        OUT / "prices.json",
    ]
    return {str(f.relative_to(OUT)): fingerprint(f) for f in sorted(files)}


def freeze() -> None:
    start = time.monotonic()
    h.limits()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    h.verify_reference()
    w = h.cross.locks()[0]["elastic"]
    inventory = sources()
    u, events = inputs()
    names, dates, p, _, _, _, bad, ends = u
    print("Snapshot", len(names), len(events), len(ends), int(bad.sum()), flush=True)
    results = {}
    for y in YEARS:
        ticks = clock(y, dates)
        scored, observed = {}, []
        for d in ticks[:-1:2]:
            s, info = signal(dates.index(d), u, w, True)
            if len(s) < 3000 or not s.index.is_unique:
                raise ValueError("Insufficient breadth")
            scored[d] = s.to_frame("elastic")
            observed.append(info)
        plan = h.base.basket(ticks, scored, "elastic")
        trading = [d for d in dates if d[:4] == y]
        if (
            any(h.base.top(f["elastic"]) != plan[d] for d, f in scored.items())
            or h.base.reserve_exit(trading, plan) != plan
        ):
            raise ValueError("Unfrozen basket")
        h.cross.rights_check({"market": {"elastic": plan}})
        count = [v["scored"] for v in observed]
        print(
            y,
            min(count),
            max(count),
            max(v["reference_diff"] for v in observed),
            usage(start),
            flush=True,
        )
        results[y] = dict(
            plan=plan,
            observed=observed,
            scores={d: f["elastic"].to_dict() for d, f in scored.items()},
        )
    if inventory != sources():
        raise ValueError("Inputs changed during ranking")
    path = OUT / "signals.json.gz"
    digest = h.base.archive(path, results)
    _write_new(
        OUT / "freeze.json",
        dict(
            model=h.cross.WEIGHTS,
            refit=False,
            sources=inventory,
            signals=digest,
            years=YEARS,
            features=11,
            max_starts_per_year=1,
            previous="NO_GO",
            files=h.cross.fingerprint(
                [
                    "scripts/prepare_elastic_market.py",
                    "scripts/screen_elastic_market.py",
                    "src/qtrade/data/research_elastic_market.py",
                ]
            ),
        ),
    )


def frozen() -> dict:
    reg = json.loads((OUT / "freeze.json").read_bytes())
    if (
        reg["sources"] != sources()
        or reg["model"] != h.cross.WEIGHTS
        or reg["refit"]
        or reg["files"] != h.cross.fingerprint(list(reg["files"]))
    ):
        raise ValueError("Frozen market data or ranking code changed")
    return json.loads(gzip.decompress(checked(OUT / "signals.json.gz", reg["signals"])))


if __name__ == "__main__" and sys.argv[1:] == ["freeze"]:
    freeze()
