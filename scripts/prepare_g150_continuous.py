"""Phase 25: build continuous G150 calendars and read-only event tapes offline."""

from __future__ import annotations

import csv
import json
import tarfile
from collections import Counter, defaultdict
from dataclasses import replace
from decimal import Decimal as D

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts import prepare_early_inputs as early
from scripts import replay_g150_mpt as mpt
from scripts import verify_software_actions as tr
from scripts.study_g150_interaction import (
    ORIGIN,
    checked,
    dev,
    development,
    r,
    transfer,
)

NAME = "ashare_g150_continuous_v1"
PLAN = early.raw.ROOT / "research" / NAME / "PLAN.md"
PIN = "27184b147196558f236d4c0f246e75f7a76791add7ee6b587328f1c78c5678fc"
OUT = early.BASE.parent / NAME
RH = r.old.rh


def schedule(days: list[str], first: str) -> list[str]:
    # Last signal is liquidation. Allow a next-open sale and five runoff sessions.
    indices = range(days.index(first), len(days) - 6, 20)
    if days != sorted(set(days)) or len(indices) < 2:
        raise ValueError("Invalid trading calendar")
    return [days[i] for i in indices]


def development_plan(panel, dates: list[str]) -> dict:
    names, clock = dev.settings()
    ranks = json.loads(checked(dev.RANKS / "manifest.json", ORIGIN).read_text())
    if clock.signal.tolist()[::4] != dates[:-1] or names != ranks["names"]:
        raise ValueError("Not the original development grid")
    plan = {}
    for day in dates[:-1]:
        codes, values, _ = development.read_day(day, ranks["files"][day])
        score = values[:, names.index("G150")].astype(float)
        ids = np.searchsorted(panel.codes, codes)
        raw = transfer.rank_inputs(panel, ids, panel.dates.index(day))[:, 0]
        np.testing.assert_array_equal(transfer.ranks(raw).ravel(), score)
        plan[day] = codes[transfer.membership(codes, -score)].tolist()
    return {**plan, dates[-1]: []}


def validation_plan(old, ytd, dates: list[str]) -> dict:
    anchors = mpt.inputs()["plans"]
    plan = {}
    for day in dates[:-1]:
        panel = old if day < "2026" else ytd
        j = panel.dates.index(day)
        frame, _ = transfer.p.f.stage.features(panel, j)
        ids = np.searchsorted(panel.codes, frame.code)
        bars = panel.bars[ids, j - 239 : j + 1]
        avg = bars[:, :, 6] / bars[:, :, 5]
        valid = ~((avg < bars[:, :, 2] - 0.011) | (avg > bars[:, :, 1] + 0.011)).any(axis=1)
        ids = ids[valid]
        codes = np.array(panel.codes)[ids]
        raw = transfer.rank_inputs(panel, ids, j)[:, 0]
        plan[day] = codes[transfer.membership(codes, -raw)].tolist()
        anchor = anchors[day[:4]].get(day)
        if anchor and plan[day] != anchor:
            raise ValueError("Archived basket mismatch: " + day)
    return {**plan, dates[-1]: []}


def dev_events() -> dict:
    rows, _ = early.distributions(secondary=True)
    events = {}
    for item in rows:
        d = item["ex_date"]
        if d < "2020":
            continue
        events[item["code"], d] = dict(
            notice=item["announcement_date"],
            record=item["record_date"],
            rows=1,
            cash=D(str(round(float(item["cash_per_share_before_tax"]), 10))),
            cap=D(0),
            bonus=D(0),
        )
    # Use the actual terms (capitalization vs bonus), not a guess from the multiplier.
    for source in (
        early.eh.distributions(early.BASE / "raw"),
        early.market.m.reports(early.raw.OUT, "actions"),
    ):
        for row in source:
            key = early.identity(early.market.issuer(row)), row["EX_DIVIDEND_DATE"][:10]
            if key in events and (row["IT_RATIO"] or row["BONUS_RATIO"]):
                e = events[key]
                e["cap"] = D(str(row["IT_RATIO"] or 0)) / 10
                e["bonus"] = D(str(row["BONUS_RATIO"] or 0)) / 10
    return events


def equity(validation: bool) -> tuple:
    records = list(early.market.m.reports(early.raw.OUT, "equity"))
    if validation:
        records.extend(RH.ytd.supp.records("equity"))
        records.extend(RH.ytd.supp.records("late"))
    else:
        gaps = early.em.read(early.BASE / "share_gaps.json.gz")
        records.extend(early.eh.shares(early.BASE / "raw", gaps["pending"]))
    listed = defaultdict(set)
    for row in records:
        if row["LISTING_DATE"] and "转增股上市" in (row["CHANGE_REASON"] or ""):
            key = (early.market.issuer(row), row["END_DATE"][:10], row["NOTICE_DATE"][:10])
            listed[key].add(row["LISTING_DATE"][:10])
    return records, listed


def transfer_proof(panel, code: str, ex: str, terms: dict, records: list) -> dict:
    day = panel.dates.index(ex)
    stock = panel.codes.index(code)
    prefix = "CN_SSE_" if code.startswith("sh.") else "CN_SZSE_"
    with tarfile.open(checked(early.raw.ARCHIVE, early.raw.PIN), "r:") as archive:
        f = archive.getmember("raw/adj_factors/" + prefix + code[3:] + ".parquet")
        if not f.isfile() or f.size > 2**20:
            raise ValueError("Invalid local adjustment evidence")
        with archive.extractfile(f) as stream:
            table = pq.ParquetFile(pa.BufferReader(stream.read())).read(
                columns=["code", "dividOperateDate", "backAdjustFactor"], use_threads=False
            )
    factors = sorted(
        (row["dividOperateDate"], D(row["backAdjustFactor"]))
        for row in table.to_pylist()
        if row["code"] == code and row["dividOperateDate"] <= ex
    )
    if len(factors) < 2 or not factors[-2][0] < factors[-1][0] == ex:
        raise ValueError("Adjustment chain missing")
    shares = defaultdict(set)
    for row in records:
        if (
            early.market.issuer(row) == code
            and row["NOTICE_DATE"][:10] <= terms["notice"]
            and row["END_DATE"][:10] <= ex
        ):
            shares[row["END_DATE"][:10]].add(int(row["TOTAL_SHARES"]))
    (before,) = shares[max(d for d in shares if d < ex)]
    (after,) = shares[ex]
    return tr.check_reference(
        D(str(panel.bars[stock, day - 1, 3])),
        D(str(panel.bars[stock, day, 4])),
        factors[-2][1],
        factors[-1][1],
        before,
        after,
        terms["cash"],
        terms["cap"],
    )


def validation_inputs() -> tuple:
    # The YTD source starts in 2025. Preserve the earlier signal universe and
    # validate the overlap before appending only the incremental trading days.
    old, prior, _, _ = RH.h.sources()
    old, _ = transfer.rights.verified(old, prior, transfer.protocol())
    ytd, latest, _, _ = RH.inputs("2026")
    first = old.dates.index(ytd.dates[0])
    n = len(old.dates) - first
    if old.codes != ytd.codes or old.dates[first:] != ytd.dates[:n]:
        raise ValueError("Overlapping tapes have different identities")
    for j in range(0, n, 20):
        end = min(j + 20, n)
        np.testing.assert_array_equal(old.bars[:, first + j : first + end], ytd.bars[:, j:end])
    days = [d for d in old.dates if d >= "2024"] + ytd.dates[n:]
    if Counter(d[:4] for d in days) != r.old.COUNTS or days[-1] != "2026-09-24":
        raise ValueError("Validation scope mismatch")
    plan = validation_plan(old, ytd, schedule(days, "2024-01-03"))
    events = prior | {k: v for k, v in latest.items() if k[1] >= "2026"}
    # Keep only the necessary rows in the stitched execution tape.
    codes = sorted({c for names in plan.values() for c in names})
    ids = np.searchsorted(old.codes, codes)

    def join(key: str) -> np.ndarray:
        return np.concatenate([getattr(old, key)[ids], getattr(ytd, key)[ids, n:]], axis=1)

    panel = replace(
        old,
        codes=codes,
        dates=old.dates + ytd.dates[n:],
        bars=join("bars"),
        cash=join("cash"),
        multiplier=join("multiplier"),
        anomalies=join("anomalies"),
        endings=old.endings | ytd.endings,
    )
    # Ledger-only evidence must never expand the already fixed ranking population.
    from scripts.replay_g150_interaction import NOTICE
    from scripts.verify_g150_exposure import NOTICES

    for path, sha in [
        (transfer.PLAN.with_name("ledger_notices.csv"), r.EXTRA),
        (PLAN.parents[1] / "ashare_g150_exposure_v1" / "notices.csv", NOTICES),
        (PLAN.parents[1] / "ashare_g150_interaction_v1" / "notice.csv", NOTICE),
    ]:
        with checked(path, sha).open(encoding="utf-8") as stream:
            rows = [row for row in csv.DictReader(stream) if row["code"] in codes]
        panel, _ = transfer.rights.verified(panel, events, rows)
    return panel, events, days, plan


def prepare(validation: bool) -> tuple:
    checked(PLAN, PIN)
    if validation:
        panel, events, days, plan = validation_inputs()
    else:
        panel = early.load(secondary=True)[0]
        events = dev_events()
        days = [d for d in panel.dates if d >= "2020"]
        plan = development_plan(panel, schedule(days, "2020-01-02"))
    print("targets", len(plan) - 1, min(plan), max(plan), flush=True)
    return build_tape(panel, events, days, plan, validation)


def build_tape(panel, events: dict, days: list, plan: dict, validation: bool) -> tuple:
    calendar = panel.dates
    order = {d: i for i, d in enumerate(calendar)}
    ids = {c: panel.codes.index(c) for c in sorted({c for names in plan.values() for c in names})}
    endings = {c: d for c, d in panel.endings.items() if c in ids and d <= days[-1]}
    relevant = {
        (c, d)
        for t, names in plan.items()
        for c in names
        for d in calendar[order[t] + 1 : order[t] + 22]
    }
    records, listed = equity(validation)
    tape, unknown, actions, proofs, hashes = {}, {}, {}, {}, {}
    failures = []
    for key in sorted(events):
        c, d = key
        if c not in ids or not days[0] <= d <= days[-1]:
            continue
        e = events[key]
        i, j = ids[c], order[d]
        proof = {"notice": e["notice"]}
        try:
            if (
                not e["notice"] <= e["record"] == calendar[j - 1]
                or abs(panel.cash[i, j] - float(e["cash"])) > 1e-9
                or abs(panel.multiplier[i, j] - float(1 + e["bonus"] + e["cap"])) > 1e-9
            ):
                raise ValueError("Terms or calendar mismatch")
            if panel.anomalies[i, j]:
                if key not in relevant:
                    continue
                if not (e["cap"] and not e["bonus"] and e["rows"] == 1):
                    raise ValueError("Unresolved distribution")
                proof["reference"] = transfer_proof(panel, c, d, e, records)
            file = early.raw.OUT / "payments" / f"{c}_{d[:4]}.json.gz"
            if file.exists():
                entry = RH.payment(c, d, e, hashes)
                if e["cash"] and entry["cash_pay_date"] not in days:
                    raise ValueError("Unsupported cash date")
            else:
                listing = None
                if e["bonus"]:
                    raise ValueError("Unknown bonus date")
                if e["cap"]:
                    (listing,) = listed[c, d, e["notice"]]
                    if listing < d or listing not in days:
                        raise ValueError("Unknown share listing")
                entry = dict(
                    event_id=c + ":" + d,
                    code=c,
                    record_date=e["record"],
                    ex_date=d,
                    cash_pay_date=None,
                    bonus_listing_date=listing,
                    cash_per_share_before_tax=str(e["cash"]),
                    bonus_per_share=str(e["bonus"]),
                    capitalization_per_share=str(e["cap"]),
                )
            actions[key] = entry
            proofs[entry["event_id"]] = proof
        except (ValueError, KeyError) as err:
            if key in relevant:
                failures.append((key, str(err)))
    # Include verified entitlements beyond the planned exit for any delayed sales.
    for d in [calendar[order[days[0]] - 1], *days]:
        j = order[d]
        rows = tape[d] = {}
        for c, i in ids.items():
            x = panel.bars[i, j]
            if d >= endings.get(c, "9999") or not np.isfinite(x[7]):
                if (c, d) in relevant and d < endings.get(c, "9999"):
                    raise ValueError("Missing target quote " + c + d)
                continue
            if not np.isfinite(x[[0, 3, 4, 7, 8]]).all() or min(x[0], x[3], x[4]) <= 0:
                raise ValueError("Invalid price " + c + d)
            if x[7] == 0:
                x = x.copy()
                x[5:7] = 0
            elif x[7] != 1 or not np.isfinite(x).all() or min(x[5:7]) <= 0:
                raise ValueError("Invalid activity " + c + d)
            rows[c] = early.market.row(c, d, x)
            if (c, d) not in actions and (panel.anomalies[i, j] or (c, d) in events):
                unknown[c, d] = (float(panel.bars[i, j - 1, 3]), float(x[4]))
                if (c, d) in relevant and (c, d) not in events:
                    failures.append(((c, d), "Unknown reference reset"))
    if failures:
        raise ValueError(f"Not verified: {failures}")
    return (
        (tape, list(actions.values()), endings, calendar, days, plan),
        unknown,
        dict(distributions=proofs, payments=hashes, endings=endings),
    )
