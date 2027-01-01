"""Read the verified raw daily archive for 2026 only. Append dated public events in memory."""

from __future__ import annotations

import json
import sys
import tarfile
from decimal import Decimal as D

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from scripts import collect_fixed_supplement as supp
from scripts import score_fixed_holdout as hold
from scripts.score_fixed_holdout import f

SUPPLEMENT = "4fe4f44c9097f158a874ccfac50f86984a7cc8c75a81184f16c7682a251e20e6"


def prices(names: list[str]) -> tuple:
    with tarfile.open(f.checked(f.raw.ARCHIVE, f.raw.PIN), "r:") as t:

        def table(member: tarfile.TarInfo, cols: list[str]) -> pa.Table:
            if not member.isfile() or member.size > 2 * 1024**2:
                raise ValueError("Unexpected archive member")
            data = pa.BufferReader(t.extractfile(member).read())
            return pq.ParquetFile(data).read(columns=cols, use_threads=False)

        cal = table(
            t.getmember("raw/trade_calendar/trade_calendar.parquet"),
            ["calendar_date", "is_trading_day"],
        )
        days = [
            row["calendar_date"]
            for row in cal.to_pylist()
            if "2026" <= row["calendar_date"] <= supp.END and row["is_trading_day"] == "1"
        ]
        if days != sorted(set(days)) or len(days) != 178 or days[-1] != supp.END:
            raise ValueError("Bad YTD calendar")
        order = {d: i for i, d in enumerate(days)}
        ids = {c: i for i, c in enumerate(names)}
        x = np.full((len(names), len(days), 9), np.nan)
        seen = set()
        for member in t.getmembers():
            mt = f.raw.MEMBER.fullmatch(member.name)
            if not mt:
                continue
            code = ("sh." if mt[1] == "SSE" else "sz.") + mt[2]
            if not f.raw.STOCK.fullmatch(code):
                continue
            if code not in ids or code in seen:
                raise ValueError("Unexpected issuer")
            seen.add(code)
            data = table(member, ["date", "code", "adjustflag", *f.raw.BARS])
            data = data.filter(
                pc.and_(
                    pc.greater_equal(data["date"], days[0]), pc.less_equal(data["date"], supp.END)
                )
            )
            if not len(data):
                continue
            ds = data["date"].to_pylist()
            if (
                ds != sorted(set(ds))
                or data["code"].unique().to_pylist() != [code]
                or data["adjustflag"].unique().to_pylist() != ["3"]
            ):
                raise ValueError("Invalid unadjusted tape " + code)
            indices = [order[d] for d in ds]
            for k, key in enumerate(f.raw.BARS):
                col = data[key]
                x[ids[code], indices, k] = pc.cast(
                    pc.if_else(pc.equal(col, ""), None, col), pa.float64()
                ).to_numpy()
        if (
            seen != set(names)
            or not np.isfinite(x[[ids["sh.600000"], ids["sz.000001"]], :, 7]).all()
        ):
            raise ValueError("Calendar or universe mismatch")
        return days, x


def inputs() -> tuple:
    audit = json.loads(f.checked(supp.SOURCE / "audit.json", SUPPLEMENT).read_text())
    for key, stamp in audit["files"].items():
        f.checked(supp.SOURCE / key, stamp)
    old, events, _, coef = hold.sources()
    days, new = prices(old.codes)
    start = old.dates.index("2025-01-02")
    dates = old.dates[start:] + days
    bars = np.concatenate([old.bars[:, start:], new], axis=1)
    book = old.equity
    equity = supp.records("equity") + supp.records("late")
    count = 0
    for r in equity:
        c = f.stage.market.issuer(r)
        if c not in book:
            continue
        change = r["END_DATE"][:10]
        book[c].append(
            dict(
                change=change,
                notice=r["NOTICE_DATE"][:10],
                effective=max(change, (r["LISTING_DATE"] or change)[:10]),
                shares=r["TOTAL_SHARES"],
                listed=r["LISTED_A_SHARES"],
            )
        )
        count += 1
    for r in supp.records("actions"):
        c = f.stage.market.issuer(r)
        if c not in book:
            continue
        key = c, r["EX_DIVIDEND_DATE"][:10]
        record, notice = r["EQUITY_RECORD_DATE"][:10], r["NOTICE_DATE"][:10]
        e = events.setdefault(
            key, dict(record=record, notice=notice, cash=D(0), bonus=D(0), cap=D(0), rows=0)
        )
        if (record, notice) != (e["record"], e["notice"]):
            raise ValueError("Ambiguous action")
        for k, field in [
            ("cash", "PRETAX_BONUS_RMB"),
            ("bonus", "BONUS_RATIO"),
            ("cap", "IT_RATIO"),
        ]:
            e[k] += D(str(r[field] or 0)) / 10
        e["rows"] += 1
    rights = [
        dict(
            code=c,
            ex_date=d,
            announcement_date=e["notice"],
            record_date=e["record"],
            cash_per_share_before_tax=e["cash"],
            share_multiplier=1 + e["bonus"] + e["cap"],
        )
        for (c, d), e in events.items()
        if d > dates[0]
    ]
    cash, mult, bad, info = f.bd.rights(old.codes, dates, bars, rights)
    ends = old.endings
    for venue in ("sh", "sz"):
        for row in f.raw.read(f.raw.OUT / (venue + "_ends.json.gz"))["records"]:
            c = venue + "." + row[0]
            if c in book and days[0] <= row[3] <= supp.END:
                ends[c] = row[3]
    panel = f.stage.Panel(old.codes, dates, bars, book, cash, mult, bad, ends)
    active = np.isfinite(new[:, :, 7])
    info.update(
        equity=count,
        issuers=int(active.any(axis=1).sum()),
        bars=int(active.sum()),
        sessions=len(days),
        supplement=SUPPLEMENT,
    )
    if info["issuers"] != 5239 or info["2026_checked"] < 0.95 * (
        info["2026_checked"] + info.get("2026_unresolved", 0)
    ):
        raise ValueError(f"Unreliable coverage: {info}")
    return panel, events, coef, info, equity


if __name__ == "__main__":
    sys.addaudithook(f.stage._no_network)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    panel, _, coef, info, _ = inputs()
    print(info, flush=True)
    hold.generate(panel, coef, "2026", 242 * 3 + 243, supp.END)
    hold.save(hold.OUT / "2026" / "coverage.json", info)
