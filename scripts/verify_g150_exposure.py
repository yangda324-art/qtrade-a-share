"""Check two differential dividends and one local transfer in a private ledger view."""

from __future__ import annotations

import csv
import tarfile
from dataclasses import replace
from decimal import Decimal as D

import pyarrow as pa
import pyarrow.parquet as pq

from qtrade.data import research_differential_rights as rights
from scripts import verify_software_actions as tr
from scripts.seal_g150_exposure import PLAN, checked

NOTICES = "fa8d7de4cc8888bf1e70e2ec1340562a4bd3cde4c4344e3516c0c401c4620173"


def dividend(year: str) -> dict:
    with checked(PLAN.with_name("notices.csv"), NOTICES).open(encoding="utf-8") as f:
        (row,) = (row for row in csv.DictReader(f) if row["ex"].startswith(year))
    return row


def transfer(panel, events: dict, listed: dict) -> tuple:
    code, ex = "sz.300915", "2025-05-27"
    i, j = panel.codes.index(code), panel.dates.index(ex)
    notice = "2025-05-21"
    cash = cap = D("0.4")
    if (
        not panel.anomalies[i, j]
        or panel.dates[j - 1] != "2025-05-26"
        or events[code, ex]
        != dict(record=panel.dates[j - 1], notice=notice, cash=cash, cap=cap, bonus=D(0), rows=1)
        or listed.get((code, ex)) != notice
        or panel.cash[i, j] != float(cash)
        or panel.multiplier[i, j] != float(1 + cap)
    ):
        raise ValueError("Transfer terms or dates changed")
    market = tr.f.stage.market
    history = {}
    for r in market.m.reports(tr.f.raw.OUT, "equity"):
        if (
            market.issuer(r) == code
            and r["NOTICE_DATE"][:10] <= notice
            and r["END_DATE"][:10] <= ex
        ):
            history.setdefault(r["END_DATE"][:10], set()).add(int(r["TOTAL_SHARES"]))
    prior = max(d for d in history if d < ex)
    (before,) = history[prior]
    (after,) = history[ex]
    with tarfile.open(checked(tr.f.raw.ARCHIVE, tr.f.raw.PIN), "r:") as archive:
        member = archive.getmember("raw/adj_factors/CN_SZSE_300915.parquet")
        if not member.isfile() or member.size > 2**20:
            raise ValueError("Unexpected factor archive")
        with archive.extractfile(member) as stream:
            factors = pq.ParquetFile(pa.BufferReader(stream.read())).read(
                columns=["code", "dividOperateDate", "backAdjustFactor"], use_threads=False
            )
    chain = sorted(
        (row["dividOperateDate"], D(row["backAdjustFactor"]))
        for row in factors.to_pylist()
        if row["code"] == code and row["dividOperateDate"] <= ex
    )
    if len(chain) < 2 or not chain[-2][0] < chain[-1][0] == ex:
        raise ValueError("No historical adjustment chain")
    proof = tr.check_reference(
        D(str(panel.bars[i, j - 1, 3])),
        D(str(panel.bars[i, j, 4])),
        chain[-2][1],
        chain[-1][1],
        before,
        after,
        cash,
        cap,
    )
    flags = panel.anomalies.copy()
    flags[i, j] = False
    return replace(panel, anomalies=flags), dict(
        code=code, ex=ex, prior=prior, notice=notice, **proof
    )


def verify(data: tuple, year: str) -> tuple:
    panel, events, listed, proof = data
    row = dividend(year)
    panel, extra = rights.verified(panel, events, [row])
    if year == "2025":
        panel, terms = transfer(panel, events, listed)
        extra.append(terms)
    return panel, events, listed, proof + extra
