"""Offline, bounded input availability audit. No labels, orders or output files."""

from __future__ import annotations

import gzip
import json
import os
import sys
import tarfile
import time
from collections import Counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from qtrade.data.research_amihud_size import known_size
from qtrade.data.research_panel_actions import supplement
from qtrade.data.research_training_panel import LOOKBACK, STEP, rights
from scripts import build_ashare_training as stage
from scripts import prepare_elastic_market as raw
from scripts import screen_elastic_market as market
from scripts import study_baseline_diagnosis as old

YEARS = ("2019", "2020", "2021")


def table(archive: tarfile.TarFile, name: str, columns: list[str]) -> pa.Table:
    item = archive.getmember(name)
    if not item.isfile() or item.size > 2 * 1024**2:
        raise ValueError(name)
    reader = pq.ParquetFile(pa.BufferReader(archive.extractfile(item).read()))
    return reader.read(columns=columns, use_threads=False)


def early_tape() -> tuple:
    if raw.fingerprint(raw.ARCHIVE) != raw.PIN:
        raise ValueError("Release changed")
    with tarfile.open(raw.ARCHIVE, "r:") as archive:
        cal = table(
            archive,
            "raw/trade_calendar/trade_calendar.parquet",
            ["calendar_date", "is_trading_day"],
        )
        dates = [
            d
            for d, v in zip(*[c.to_pylist() for c in cal.columns], strict=True)
            if d[:4] in YEARS and v == "1"
        ]
        if dates != sorted(set(dates)) or dates.index("2020-01-02") < LOOKBACK:
            raise ValueError("Calendar")
        files = {}
        for f in archive.getmembers():
            if not (z := raw.MEMBER.fullmatch(f.name)):
                continue
            c = ("sh." if z[1] == "SSE" else "sz.") + z[2]
            if raw.STOCK.fullmatch(c):
                if c in files:
                    raise ValueError("Repeated issuer")
                files[c] = f.name
        codes = sorted(files)
        if len(codes) > 6000 or len(dates) > 750:
            raise ValueError("Allocation guard")
        bars = np.full((len(files), len(dates), 9), np.nan)
        ids = {d: i for i, d in enumerate(dates)}
        adjustments = set()
        names = set(archive.getnames())
        for i, c in enumerate(codes):
            path = files[c]
            tape = table(archive, path, ["date", "code", "adjustflag", *raw.BARS])
            first = tape["date"].to_pylist()
            subset = [j for j, d in enumerate(first) if d[:4] in YEARS]
            if subset:
                block = tape.take(pa.array(subset))
                ds = block["date"].to_pylist()
                if (
                    ds != sorted(set(ds))
                    or set(block["code"].to_pylist()) != {c}
                    or set(block["adjustflag"].to_pylist()) != {"3"}
                ):
                    raise ValueError("Date, code or adjustment mismatch: " + c)
                loc = [ids[d] for d in ds]
                for k, field in enumerate(raw.BARS):
                    bars[i, loc, k] = [v or np.nan for v in block[field].to_pylist()]
            adj = path.replace("/bars_daily/", "/adj_factors/")
            if adj in names:
                dates_col = table(archive, adj, ["dividOperateDate"])["dividOperateDate"]
                adjustments.update((c, d) for d in dates_col.to_pylist() if d and d[:4] in YEARS)
    return codes, dates, bars, adjustments


def actions() -> tuple:
    extra = json.loads(old.checked(old.EXTRA / "cohort.json", old.LOCK))["collection_order"]
    ref = old.actions(old.ROOT / old.SOURCES["events"]) + old._extra_events(extra)
    sup = supplement(stage.BASE / "supplement")
    rows = []
    for r in sup:
        ex = r["EX_DIVIDEND_DATE"][:10]
        if ex[:4] in YEARS:
            rows.append(
                dict(
                    code=market.issuer(r),
                    ex_date=ex,
                    record_date=r["EQUITY_RECORD_DATE"][:10],
                    announcement_date=r["NOTICE_DATE"][:10],
                    cash_per_share_before_tax=(r["PRETAX_BONUS_RMB"] or 0) / 10,
                    share_multiplier=1 + ((r["BONUS_RATIO"] or 0) + (r["IT_RATIO"] or 0)) / 10,
                )
            )
    keys = {(v["code"], v["ex_date"]) for v in rows}
    rows.extend(
        v for v in ref if v["ex_date"][:4] in YEARS and (v["code"], v["ex_date"]) not in keys
    )
    return rows, keys


def ends() -> dict:
    result = {}
    for exchange in ("sh", "sz"):
        for r in market.m.read(raw.OUT / f"{exchange}_ends.json.gz")["records"]:
            c = exchange + "." + r[0]
            if raw.STOCK.fullmatch(c) and r[3][:4] in YEARS:
                result[c] = r[3]
    return result


def snapshot(codes: list[str], dates: list[str], status: np.ndarray) -> dict:
    path = raw.ROOT / "research/short_term_reversal_v2/bundle_2026-11-05_retry1/universe.json.gz"
    with gzip.open(path, "rt") as f:
        u = json.load(f)
    if u["start"] != u["end"] or u["start"] != "2019-12-31":
        raise ValueError("Wrong snapshot")
    ref = {r[0]: r[1] for r in u["rows"] if raw.STOCK.fullmatch(r[0])}
    today = status[:, dates.index(u["start"])]
    live = {c: str(int(v)) for c, v in zip(codes, today, strict=True) if np.isfinite(v)}
    return dict(
        reference=len(ref),
        observed=len(live),
        missing=sorted(ref.keys() - live.keys()),
        extra=sorted(live.keys() - ref.keys()),
        status_diff=sum(live[c] != ref[c] for c in live.keys() & ref.keys()),
    )


def legacy_equity() -> dict:
    """Potential leads only: never merge unverified snapshots into the primary book."""
    by_code = {}
    for mask in (
        "amihud_size_v1/shares/batch_*/raw.json.gz",
        "size_stagger_2024_v1/shares/batch_*/raw.json.gz",
        "size_transfer_v1/equity/*.json.gz",
        "ashare_elastic_holdout_v1/raw/equity_*.json.gz",
        "ashare_elastic_transfer_v1/raw/equity_*.json.gz",
    ):
        for path in sorted(raw.OUT.parent.glob(mask)):
            for r in market.m.read(path)["result"]["data"]:
                end = r["END_DATE"][:10]
                notice = r["NOTICE_DATE"][:10]
                if max(end, notice) >= "2022":
                    continue
                by_code.setdefault(market.issuer(r), []).append(
                    dict(
                        change=end,
                        notice=notice,
                        effective=max(end, (r["LISTING_DATE"] or end)[:10]),
                        shares=r["TOTAL_SHARES"],
                        listed=r["LISTED_A_SHARES"],
                    )
                )
    return by_code


def signal_check(
    codes: list[str],
    dates: list[str],
    b: np.ndarray,
    bad: np.ndarray,
    book: dict,
    endings: dict,
    legacy: dict,
) -> dict:
    """Check shares independently of missing rights so the latter do not hide the first gap."""
    out = {}
    leads, unknown = set(), set()
    valid = np.isfinite(b[:, :, :7]).all(axis=2) & (b[:, :, :7] > 0).all(axis=2) & (b[:, :, 7] == 1)
    steps = range(dates.index("2020-01-02"), len(dates), STEP)
    for y in YEARS[1:]:
        counts = Counter()
        missing = set()
        raw_sizes = Counter()
        for j in steps:
            d = dates[j]
            if d[:4] != y:
                continue
            counts["signals"] += 1
            sl = slice(j - LOOKBACK + 1, j + 1)
            available = (b[:, j, 8] == 0) & valid[:, sl].all(axis=1) & (b[:, j - LOOKBACK, 3] > 0)
            resolved = ~bad[:, sl].any(axis=1)
            for i in np.flatnonzero(available):
                c = codes[i]
                if endings.get(c, "9999") <= d:
                    continue
                key = known_size(book[c], d, b[i, j, 3])["status"]
                raw_sizes[key] += 1
                if key != "ok":
                    missing.add(c)
                    if (
                        key == "no_disclosure"
                        and known_size(legacy.get(c, []), d, b[i, j, 3])["status"] == "ok"
                    ):
                        leads.add(c)
                        counts["legacy_leads"] += 1
                    else:
                        unknown.add(c)
                else:
                    counts["as_is" if resolved[i] else "blocked_rights"] += 1
        out[y] = dict(
            counts,
            share_status=dict(raw_sizes),
            share_names=len(missing),
            examples=sorted(missing)[:5],
        )
    out["share_names_total"] = len(leads | unknown)
    out["fully_covered_by_legacy"] = len(leads - unknown)
    out["still_missing"] = len(unknown)
    out["missing_examples"] = sorted(unknown)[:8]
    return out


def audit() -> dict:
    start = time.monotonic()
    codes, dates, b, adj = early_tape()
    rows, sup = actions()
    keys = {(r["code"], r["ex_date"]) for r in rows if raw.STOCK.fullmatch(r["code"])}
    _, _, bad, stats = rights(codes, dates, b, rows)
    ids = {c: i for i, c in enumerate(codes)}
    days = {d: j for j, d in enumerate(dates)}
    unresolved = {(c, d) for c, d in keys if c in ids and d in days and bad[ids[c], days[d]]}
    book = market.equity(codes)
    endings = ends()
    status = b[:, :, 7]
    seen = np.isfinite(status)
    change = np.abs(b[:, :-1, 3] - b[:, 1:, 4]) > 0.011 + 1e-10
    resets = {(codes[i], dates[j + 1]) for i, j in zip(*np.where(change), strict=True)}
    data = dict(snapshot=snapshot(codes, dates, status), checks=stats)
    for y in YEARS:
        lo = next(i for i, d in enumerate(dates) if d[:4] == y)
        hi = 1 + max(i for i, d in enumerate(dates) if d[:4] == y)
        year = b[:, lo:hi]
        on = seen[:, lo:hi]
        active = year[:, :, 7] == 1
        first = np.argmax(seen, axis=1)
        last = len(dates) - 1 - np.argmax(seen[:, ::-1], axis=1)
        inside = (
            (first[:, None] <= np.arange(lo, hi))
            & (last[:, None] >= np.arange(lo, hi))
            & seen.any(axis=1)[:, None]
        )
        touched = {codes[i] for i in np.flatnonzero(on.any(axis=1))}
        removed = {c for c, d in endings.items() if d[:4] == y}
        vanished = {codes[i] for i in np.flatnonzero(on.any(axis=1) & ~on[:, -1])} - removed
        positive = np.isfinite(year[:, :, :7]).all(axis=2) & (year[:, :, :7] > 0).all(axis=2)
        a = dict(
            sessions=hi - lo,
            first=dates[lo],
            last=dates[hi - 1],
            issuers=len(touched),
            sh=sum(c.startswith("sh") for c in touched),
            sz=sum(c.startswith("sz") for c in touched),
            records=int(on.sum()),
            firstday=int(on[:, 0].sum()),
            lastday=int(on[:, -1].sum()),
            active=int(active.sum()),
            halts=int((year[:, :, 7] == 0).sum()),
            st=int((year[:, :, 8] == 1).sum()),
            flag_unknown=int(
                (on & (~np.isin(year[:, :, 8], [0, 1]) | ~np.isin(year[:, :, 7], [0, 1]))).sum()
            ),
            active_bad=int((active & ~positive).sum()),
            gap_days=int((inside & ~on).sum()),
            gap_names=[codes[i] for i in np.flatnonzero((inside & ~on).any(axis=1))],
            end_records=len(removed),
            end_absent=sorted(removed - touched),
            unexplained_year_ends=sorted(vanished),
        )
        aa, kk, rr, ss = [
            {(c, d) for c, d in pairs if d[:4] == y} for pairs in (adj, keys, resets, sup)
        ]
        a["rights"] = dict(
            adj=len(aa),
            unresolved_examples=sorted(x for x in unresolved if x[1][:4] == y)[:3],
            unexplained_examples=sorted(rr - kk)[:3],
            sup=len(ss),
            terms=len(kk),
            only_dates=len(aa - kk),
            only_terms=len(kk - aa),
            resets=len(rr),
            unexplained=len(rr - kk),
            missing_union=len((rr | aa) - kk),
            reset_no_marker=len(rr - aa),
        )
        end_issues = Counter(
            known_size(book[codes[i]], dates[hi - 1], 1.0)["status"]
            for i in np.flatnonzero(on[:, -1])
        )
        a["last_day_size"] = end_issues
        a["last_gap_examples"] = {c: dates[last[codes.index(c)]] for c in sorted(vanished)}
        data[y] = a
    data["signals"] = signal_check(codes, dates, b, bad, book, endings, legacy_equity())
    data["resources"] = stage.usage(start)
    return data


if __name__ == "__main__":
    if any(
        os.getenv(k) != "1"
        for k in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "BLIS_NUM_THREADS",
        )
    ):
        raise RuntimeError("Set numerical thread limits to 1")
    sys.addaudithook(stage._no_network)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
