"""Local-only audit of the seven transfer listings flagged in Phase 14 preflight."""

from __future__ import annotations

import tarfile
from dataclasses import replace
from decimal import Decimal as D

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.replay_funding_review import f, rh

# Ex-date, record date, disclosure date, cash and shares per ordinary share.
EVENTS = {
    "sh.688023": ("2024-07-05", "2024-07-04", "2024-07-01", "0", "0.3"),
    "sh.688130": ("2024-07-12", "2024-07-11", "2024-07-06", "0", "0.4"),
    "sh.688368": ("2024-06-14", "2024-06-13", "2024-06-06", "0", "0.4"),
    "sh.688391": ("2024-05-14", "2024-05-13", "2024-05-08", "0.8", "0.45"),
    "sz.300845": ("2024-05-30", "2024-05-29", "2024-05-23", "0.25", "0.3"),
    "sh.688152": ("2025-06-13", "2025-06-12", "2025-06-05", "0", "0.3"),
    "sh.688651": ("2026-07-10", "2026-07-09", "2026-07-04", "0", "0.36"),
}


def check_reference(
    before: D,
    reference: D,
    adj_before: D,
    adj_after: D,
    shares_before: int,
    shares_after: int,
    cash: D,
    cap: D,
) -> dict:
    if min(before, reference, adj_before, adj_after, shares_before, cap) <= 0:
        raise ValueError("Missing transfer evidence")
    implied = before * adj_before / adj_after
    effective = D(shares_after) / D(shares_before) - 1
    if not 0 < effective <= cap or abs(implied - reference) >= D(".001"):
        raise ValueError("Transfer or adjustment chain inconsistent")
    by_shares = (before - cash * effective / cap) / (1 + effective)
    if abs(reference - by_shares) >= D(".01"):
        raise ValueError("Share count does not support the reference within one tick")
    return dict(
        before=str(before),
        reference=str(reference),
        implied=str(implied),
        by_shares=str(by_shares),
        shares=[shares_before, shares_after],
        effective=str(effective),
        factors=[str(adj_before), str(adj_after)],
    )


def verified_view(year: str, panel: f.stage.Panel, events: dict, listed: dict) -> tuple:
    market = f.stage.market
    records = market.m.reports(f.raw.OUT, "equity")
    if year == "2026":
        records = records + rh.ytd.supp.records("equity") + rh.ytd.supp.records("late")
    flags = panel.anomalies.copy()
    proof = {}
    with tarfile.open(f.checked(f.raw.ARCHIVE, f.raw.PIN), "r:") as archive:
        for c, (day, record, notice, cash, cap) in EVENTS.items():
            if not day.startswith(year):
                continue
            i, j = panel.codes.index(c), panel.dates.index(day)
            if (
                not flags[i, j]
                or not notice <= record == panel.dates[j - 1]
                or listed.get((c, day)) != notice
                or events[c, day]
                != dict(record=record, notice=notice, cash=D(cash), bonus=D(0), cap=D(cap), rows=1)
            ):
                raise ValueError("Cannot verify listing " + c)
            market_id = "CN_SSE_" if c.startswith("sh.") else "CN_SZSE_"
            file = archive.getmember("raw/adj_factors/" + market_id + c[3:] + ".parquet")
            if not file.isfile() or file.size > 2**20:
                raise ValueError("Invalid adjustment file")
            buf = pa.BufferReader(archive.extractfile(file).read())
            table = pq.ParquetFile(buf).read(
                columns=["code", "dividOperateDate", "backAdjustFactor"], use_threads=False
            )
            pairs = sorted(
                (r["dividOperateDate"], D(r["backAdjustFactor"]))
                for r in table.to_pylist()
                if r["code"] == c and r["dividOperateDate"] <= day
            )
            if len(pairs) < 2 or not pairs[-2][0] < pairs[-1][0] == day:
                raise ValueError("No consecutive reference factors")
            shares = {
                r["END_DATE"][:10]: int(r["TOTAL_SHARES"])
                for r in records
                if market.issuer(r) == c
                and r["NOTICE_DATE"][:10] <= notice
                and r["END_DATE"][:10] <= day
            }
            previous = max(d for d in shares if d < day)
            audit = check_reference(
                D(str(panel.bars[i, j - 1, 3])),
                D(str(panel.bars[i, j, 4])),
                pairs[-2][1],
                pairs[-1][1],
                shares[previous],
                shares[day],
                D(cash),
                D(cap),
            )
            proof[c] = dict(original_alert=True, terms=EVENTS[c], previous=previous, **audit)
            flags[i, j] = False
    return replace(panel, anomalies=flags), proof
