"""Verify 2019-23 historical inputs offline before producing any training labels."""

from __future__ import annotations

import os
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from qtrade.data import research_early_history as eh
from qtrade.data import research_elastic_market as em
from qtrade.data.research_amihud_size import known_size
from qtrade.data.research_training_panel import LOOKBACK, STEP, Panel, rights
from scripts import audit_early_market_history as audit
from scripts import build_ashare_training as stage
from scripts import prepare_elastic_market as raw
from scripts import screen_elastic_market as market

BASE = raw.OUT.parent / "ashare_early_backfill_v1"
YEARS = {"2019": 244, "2020": 243, "2021": 243, "2022": 242, "2023": 242}
START, END = "2019-01-02", "2023-12-29"
OLD, NEW, SWITCH = "sz.000043", "sz.001914", "2019-12-16"
# Only reference-price deductions, not the cash entitlement (see pilot announcements).
GREE = {"2020-11-12": (1.0, 0.984344), "2021-08-23": (3.0, 2.784787)}


def offline() -> None:
    for name in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        if os.getenv(name) != "1":
            raise ValueError("Single numerical thread required")
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    sys.addaudithook(stage._no_network)


def identity(c: str) -> str:
    # Stable internal series only. All signal dates follow the 2019 switch.
    return {OLD: NEW, "sz.302132": "sz.300114"}.get(c, c)


def link(codes: list[str], dates: list[str], b: np.ndarray) -> None:
    a, n, j = codes.index(OLD), codes.index(NEW), dates.index(SWITCH)
    overlap = b[a, :j, 7] == 1
    if (
        not np.array_equal(b[a, :j, 7], b[n, :j, 7])
        or not np.allclose(b[a, :j][overlap, :7], b[n, :j][overlap, :7], rtol=0, atol=1e-6)
        or b[a, j - 1, 3] != b[n, j, 4]
        or (b[a, j:, 7] == 1).any()
    ):
        raise ValueError("Ambiguous 000043 / 001914 history")
    b[n, :j] = b[a, :j]
    b[a] = np.nan


def prices() -> tuple:
    if raw.fingerprint(raw.ARCHIVE) != raw.PIN:
        raise ValueError("Changed price archive")
    markers = {}
    with tarfile.open(raw.ARCHIVE, "r:") as t:
        cal = audit.table(
            t, "raw/trade_calendar/trade_calendar.parquet", ["calendar_date", "is_trading_day"]
        )
        dates = [
            d
            for d, active in zip(*[v.to_pylist() for v in cal.columns], strict=True)
            if START <= d <= END and active == "1"
        ]
        if Counter(d[:4] for d in dates) != YEARS or dates != sorted(set(dates)):
            raise ValueError("Calendar mismatch")
        idx = {d: i for i, d in enumerate(dates)}
        members = set(t.getnames())
        paths = {}
        for f in t.getmembers():
            if m := raw.MEMBER.fullmatch(f.name):
                c = ("sh." if m[1] == "SSE" else "sz.") + m[2]
                if raw.STOCK.fullmatch(c):
                    if c in paths:
                        raise ValueError("Duplicate " + c)
                    paths[c] = f.name
        codes = sorted(paths)
        if len(codes) > 6000:
            raise ValueError("Size guard")
        b = np.full((len(codes), len(dates), len(raw.BARS)), np.nan)
        for i, c in enumerate(codes):
            name = paths[c]
            tbl = audit.table(t, name, ["date", "code", "adjustflag", *raw.BARS])
            tbl = tbl.filter(
                pc.and_(pc.greater_equal(tbl["date"], START), pc.less_equal(tbl["date"], END))
            )
            if not len(tbl):
                continue
            ds = tbl["date"].to_pylist()
            ids = [idx[d] for d in ds]
            if (
                ids != list(range(ids[0], ids[-1] + 1))
                or set(tbl["code"].unique().to_pylist()) != {c}
                or set(tbl["adjustflag"].unique().to_pylist()) != {"3"}
            ):
                raise ValueError("Broken tape " + c)
            for k, key in enumerate(raw.BARS):
                arr = pc.if_else(pc.equal(tbl[key], ""), None, tbl[key])
                b[i, ids, k] = pc.cast(arr, pa.float64()).to_numpy()
            tape = b[i, ids]
            active = tape[tape[:, 7] == 1, :7]
            if (
                not np.isin(tape[:, 7:], [0, 1]).all()
                or not np.isfinite(active).all()
                or (active <= 0).any()
            ):
                raise ValueError("Invalid flags or prices " + c)
            adj = name.replace("/bars_daily/", "/adj_factors/")
            if adj in members:
                tab = audit.table(t, adj, ["dividOperateDate", "backAdjustFactor"])
                prev = None
                for d, v in sorted(
                    (d, v)
                    for d, v in zip(*[s.to_pylist() for s in tab.columns], strict=True)
                    if d and d <= END
                ):
                    if d >= START and not ((c == NEW and d < SWITCH) or (c == OLD and d >= SWITCH)):
                        markers[identity(c), d] = prev is None or v != prev
                    prev = v
    link(codes, dates, b)
    return codes, dates, b, markers


def equity(codes: list[str]) -> tuple:
    gaps = em.read(BASE / "share_gaps.json.gz")
    pending = gaps["pending"]
    if set(gaps["first"]) != set(pending) | set(gaps["legacy"]) | {"sh.600000"}:
        raise ValueError("Share batch list changed")
    new = eh.shares(BASE / "raw", pending)
    if {market.issuer(r) for r in new} != set(pending):
        raise ValueError("Missing equity batch")
    book = market.equity(codes)
    legacy = audit.legacy_equity()
    for c in gaps["legacy"]:
        book[c].extend(r for r in legacy[c] if r["notice"] < "2021" and r["change"] < "2021")
    pilot = em.read(BASE.parent / "ashare_early_pilot_v1/equity.json.gz")
    pilotrows = [r for r in pilot["response"]["result"]["data"] if market.issuer(r) == "sh.600000"]
    for r in new + pilotrows:
        d = r["END_DATE"][:10]
        book[market.issuer(r)].append(
            dict(
                change=d,
                notice=r["NOTICE_DATE"][:10],
                effective=max(d, (r["LISTING_DATE"] or d)[:10]),
                shares=r["TOTAL_SHARES"],
                listed=r["LISTED_A_SHARES"],
            )
        )
    book[NEW].extend(book[OLD])
    conflicts = []
    for c, records in book.items():
        seen = {}
        for r in records:
            if r["notice"] >= END or r["effective"] > END:
                continue
            key = r["change"], r["notice"]
            if key in seen and seen[key] != r:
                conflicts.append([c, *key])
            seen[key] = r
        book[c] = list(seen.values())
    if conflicts:
        raise ValueError(f"Share conflicts {conflicts[:5]}")
    missing = [c for c, d in gaps["first"].items() if known_size(book[c], d, 1)["status"] != "ok"]
    return book, dict(
        first_gaps=len(gaps["first"]),
        first_unresolved=missing,
        fetched=len(new),
        issuers=len(pending),
        local=len(gaps["legacy"]),
        pilot=len(pilotrows),
    )


def distributions(*, secondary: bool = False) -> tuple:
    fresh = eh.distributions(BASE / "raw")
    rows = {}
    prior, _ = audit.actions()
    for r in prior:
        c, d = identity(r["code"]), r["ex_date"]
        if (c, d) in rows:
            raise ValueError("Duplicate local term")
        rows[c, d] = r | dict(code=c)
    overlap = 0
    for r in fresh:
        c, d = identity(market.issuer(r)), r["EX_DIVIDEND_DATE"][:10]
        entry = dict(
            code=c,
            ex_date=d,
            announcement_date=r["NOTICE_DATE"][:10],
            record_date=r["EQUITY_RECORD_DATE"][:10],
            cash_per_share_before_tax=(r["PRETAX_BONUS_RMB"] or 0) / 10,
            share_multiplier=1 + ((r["BONUS_RATIO"] or 0) + (r["IT_RATIO"] or 0)) / 10,
        )
        if (c, d) in rows:
            old = rows[c, d]
            if any(old[k] != entry[k] for k in ("record_date", "announcement_date")) or any(
                abs(float(old[k]) - entry[k]) > 1e-6
                for k in ("cash_per_share_before_tax", "share_multiplier")
            ):
                raise ValueError(f"Conflicting distribution {c} {d}")
            overlap += 1
        rows[c, d] = entry
    extra = {}
    if secondary:
        notices(rows)
        if (
            raw.fingerprint(BASE / "audit/events.csv")
            != "01e2d6a0b8bfa5c7d8952501b5da179ea970f5b0a6d032e919542383810db0fd"
        ):
            raise ValueError("Changed exception list")
        recovered, rejected = eh.payments(BASE)
        conflicts = [(identity(c), d) for c, d in rejected]
        added = []
        for (c, d), e in recovered.items():
            key = identity(c), d
            if key not in rows:
                rows[key] = e | dict(code=key[0])
                added.append(key)
            else:
                old = rows[key]
                if old["record_date"] != e["record_date"] or any(
                    abs(float(old[k]) - e[k]) > 1e-6
                    for k in ("cash_per_share_before_tax", "share_multiplier")
                ):
                    conflicts.append(key)
        extra = dict(
            secondary_rows=len(recovered),
            secondary_added=added,
            rejected=rejected,
            conflicts=conflicts,
        )
    existing, _ = stage.event_rows()
    events = list(rows.values()) + [
        e | dict(code=identity(e["code"]))
        for e in existing
        if "2022" <= e["ex_date"] <= END and raw.STOCK.fullmatch(identity(e["code"]))
    ]
    return events, dict(
        **extra,
        fetched=len(fresh),
        overlap=overlap,
        added=len(fresh) - overlap,
        terms_by_year=dict(Counter(r["ex_date"][:4] for r in events)),
    )


def notices(rows: dict) -> None:
    # Issuer notices 1209969713 and 2021071400516. Never write into the source rows.
    key = ("sh.600188", "2021-07-23")
    original = rows[key]
    if (
        original["record_date"] != "2021-07-22"
        or original["announcement_date"] != "2021-07-15"
        or original["cash_per_share_before_tax"] != 0.6
        or original["share_multiplier"] != 1
        or ("sh.600068", "2021-05-21") in rows
    ):
        raise ValueError("Recheck 2021 dividend notices")
    rows[key] = original | dict(cash_per_share_before_tax=1.0)
    rows["sh.600068", "2021-05-21"] = dict(
        code="sh.600068",
        ex_date="2021-05-21",
        announcement_date="2021-05-14",
        record_date="2021-05-20",
        cash_per_share_before_tax=0.073,
        share_multiplier=1.0,
    )


def endings() -> dict:
    out = {}
    for exchange in ("sh", "sz"):
        for row in em.read(raw.OUT / f"{exchange}_ends.json.gz")["records"]:
            c = exchange + "." + row[0]
            if (
                raw.STOCK.fullmatch(c)
                and START <= row[3] <= END
                and out.setdefault(c, row[3]) != row[3]
            ):
                raise ValueError("Conflicting termination dates " + c)
    return out


def reconcile(
    codes: list[str],
    dates: list[str],
    bars: np.ndarray,
    events: list[dict],
    markers: dict,
    conflicts: tuple = (),
) -> tuple:
    rows = {(e["code"], e["ex_date"]): e for e in events}
    index, clock = {c: i for i, c in enumerate(codes)}, {d: i for i, d in enumerate(dates)}
    if len(rows) != len(events) or any(c not in index or d not in clock for c, d in rows):
        raise ValueError("Ambiguous issuer/date")
    cash, mult, bad, _ = rights(codes, dates, bars, events)
    reset = np.abs(bars[:, :-1, 3] - bars[:, 1:, 4]) > 0.011 + 1e-10
    jumps = {(codes[i], dates[j + 1]) for i, j in zip(*np.where(reset), strict=True)}
    observations = []
    for key in sorted(set(rows) | set(markers) | jumps):
        c, d = key
        i, j = index[c], clock[d]
        if j == 0:
            continue
        prior, reference = bars[i, j - 1, 3], bars[i, j, 4]
        deduction = cash[i, j]
        if key in conflicts:
            state = "source_conflict"
            bad[i, j] = True
        elif key in rows:
            event = rows[key]
            if not event["announcement_date"] <= event["record_date"] == dates[j - 1]:
                state = "invalid_timing"
            elif c == "sz.000651" and d in GREE:
                amount, deduction = GREE[d]
                if (
                    cash[i, j] != amount
                    or mult[i, j] != 1
                    or abs(round(prior - deduction, 2) - reference) > 1e-8
                    or not np.isfinite(prior + reference)
                ):
                    raise ValueError("Gree notice discrepancy")
                bad[i, j] = False
                state = "verified_reference"
            else:
                state = "terms_mismatch" if bad[i, j] else "terms_ok"
        elif key in jumps:
            state = "missing_terms"
        elif not np.isfinite(prior) and not np.isfinite(bars[i, :j, 7]).any():
            state = "first_observation"
        elif markers[key]:
            state = "marker_unresolved"
        else:
            state = "unchanged_marker"
        if state in ("missing_terms", "marker_unresolved", "terms_mismatch", "invalid_timing"):
            bad[i, j] = True
        observations.append(
            dict(
                code=OLD if c == NEW and d < SWITCH else c,
                ex_date=d,
                status=state,
                has_marker=key in markers,
                has_jump=key in jumps,
                prior=prior,
                reference=reference,
                cash=cash[i, j] if key in rows else None,
                multiplier=mult[i, j] if key in rows else None,
                deduction=deduction if key in rows else None,
                blocked=bool(bad[i, j]),
            )
        )
    return cash, mult, bad, pd.DataFrame(observations)


def load(*, secondary: bool = False) -> tuple:
    codes, dates, b, markers = prices()
    book, share_info = equity(codes)
    ends = endings()
    for c, tape in zip(codes, b, strict=True):
        active = np.flatnonzero(np.isfinite(tape[:, 7]))
        if len(active) and active[-1] < len(dates) - 1 and c not in ends:
            raise ValueError("Unexplained end of " + c)
    events, event_info = distributions(secondary=secondary)
    cash, mult, bad, detail = reconcile(
        codes, dates, b, events, markers, event_info.get("conflicts", ())
    )
    info = dict(
        shares=share_info,
        actions=event_info,
        terminations=dict(Counter(d[:4] for d in ends.values())),
        calendar=YEARS,
        archive=raw.PIN,
    )
    return Panel(codes, dates, b, book, cash, mult, bad, ends), info, detail


def signals(dates: list[str]) -> range:
    return range(dates.index("2020-01-02"), len(dates) - 21, STEP)


def inputs(panel: Panel) -> pd.DataFrame:
    b = panel.bars
    valid = (b[:, :, 7] == 1) & np.isfinite(b[:, :, :7]).all(axis=2) & (b[:, :, :7] > 0).all(axis=2)
    out = []
    for j in signals(panel.dates):
        d = panel.dates[j]
        span = slice(j - LOOKBACK + 1, j + 1)
        available = (b[:, j, 8] == 0) & valid[:, span].all(axis=1) & (b[:, j - LOOKBACK, 3] > 0)
        unresolved = panel.anomalies[:, span].any(axis=1)
        total = missing = blocked = 0
        for i in np.flatnonzero(available):
            c = panel.codes[i]
            if panel.endings.get(c, "9999") <= d:
                continue
            total += 1
            if known_size(panel.equity[c], d, b[i, j, 3])["status"] != "ok":
                missing += 1
            elif unresolved[i]:
                blocked += 1
        out.append(
            dict(
                signal=d,
                year=d[:4],
                pool=total,
                missing_share=missing,
                blocked_event=blocked,
                eligible=total - missing - blocked,
            )
        )
    return pd.DataFrame(out)


def gate(df: pd.DataFrame) -> dict:
    result = {}
    for year in list(YEARS)[1:]:
        g = df.loc[df.year == year]
        if not len(g) or g.pool.min() <= 0:
            raise ValueError("Missing eligible day")
        totals = {
            key: int(g[key].sum()) for key in ("pool", "missing_share", "blocked_event", "eligible")
        }
        coverage = totals["eligible"] / totals["pool"]
        worst = float((g.eligible / g.pool).min())
        result[year] = dict(
            **totals,
            days=len(g),
            coverage=coverage,
            minimum=worst,
            accepted=coverage >= 0.95 and worst >= 0.90,
        )
    return result


def check(out: Path, *, secondary: bool = False) -> None:
    start = time.monotonic()
    panel, info, events = load(secondary=secondary)
    stats = events.groupby([events.ex_date.str[:4], "status"]).size().unstack(fill_value=0)
    print(stats.to_string(), flush=True)
    df = inputs(panel)
    info["years"] = gate(df)
    info["resources"] = stage.usage(start)
    info["passed"] = all(x["accepted"] for x in info["years"].values())
    files = [BASE / "share_gaps.json.gz", *sorted((BASE / "raw").glob("*.gz"))]
    if secondary:
        files.extend(sorted((BASE / "payments").glob("*.gz")))
    info["sources"] = {str(p.relative_to(BASE)): raw.fingerprint(p) for p in files}
    out.mkdir(parents=True, exist_ok=False)
    events.to_csv(out / "events.csv", index=False, mode="x")
    df.to_csv(out / "coverage.csv", index=False, mode="x")
    stage._write_new(out / "summary.json", info)
    print(info["years"], info["resources"], flush=True)


if __name__ == "__main__":
    offline()
    check(BASE / "verified", secondary=True)
