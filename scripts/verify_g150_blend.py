"""Verified Phase 32 entitlements, applied to the execution tape after selection only."""

from __future__ import annotations

import csv
import gzip
import json
from dataclasses import replace
from decimal import Decimal as D
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "research" / "ashare_g150_blend_v1"
PIN = "aef6439a3e80fb007e4d7f46439d68291d06c0220b64994db60d97b199bd60a6"


def entitlement(r: dict, prior: D, reference: D, prev: str) -> dict | None:
    """The exchange deduction may be smaller than the cash paid to an eligible share."""
    if r["kind"] == "marker":
        if prior != reference:
            raise ValueError("Non-flat reference at isolated adjustment marker")
        return None
    if r["kind"] == "rights":
        if abs((prior + D(".3") * D("4.59")) / D("1.3") - reference) > D(".005"):
            raise ValueError("Unverified paid rights price")
        return None
    ratio = 1 + D(r["bonus"]) + D(r["capitalization"])
    if not r["notice"] <= r["record"] == prev or abs(
        (prior - D(r["deduction"])) / ratio - reference
    ) > D(".011"):
        raise ValueError("Date/reference not explained by notice " + r["code"])
    return dict(
        event_id=r["code"] + ":" + r["ex"],
        code=r["code"],
        record_date=prev,
        ex_date=r["ex"],
        cash_pay_date=r["paid"] or None,
        bonus_listing_date=r["listing"] or None,
        cash_per_share_before_tax=r["cash"],
        bonus_per_share=r["bonus"],
        capitalization_per_share=r["capitalization"],
    )


def local(panel, events: dict) -> list:
    from scripts import prepare_g150_continuous as feed

    early = feed.early
    with feed.checked(ROOT / "evidence.csv", PIN).open() as stream:
        rows = list(csv.DictReader(stream))
    if len({(r["code"], r["ex"]) for r in rows}) != 12:
        raise ValueError("Unexpected evidence")
    records, _ = feed.equity(False)
    extra = early.stage.supplement(early.stage.BASE / "supplement")
    for r in rows:
        code, ex = r["code"], r["ex"]
        term = events.get((code, ex))
        i, j = panel.codes.index(code), panel.dates.index(ex)
        if r["kind"] == "marker":
            path = early.BASE / "payments" / (code + "_2020.json.gz")
            data = json.loads(gzip.decompress(path.read_bytes()))
            if (
                term
                or data["code"] != code
                or not data["rows"]
                or any(row[data["fields"].index("dividOperateDate")] == ex for row in data["rows"])
                or any(e["END_DATE"][:10] == ex and early.market.issuer(e) == code for e in records)
            ):
                raise ValueError("Conflicting A-share event")
        elif r["kind"] == "rights":
            if term or not any(
                e["END_DATE"][:10] == ex
                and early.market.issuer(e) == code
                and "配售A股上市" in e["CHANGE_REASON"]
                for e in records
            ):
                raise ValueError("Paid subscription not documented")
        else:
            if term and (
                term["cash"] != D(r["cash"])
                or term["notice"] != r["notice"]
                or term["record"] != r["record"]
            ):
                raise ValueError("Contradictory local entitlement")
            if r["kind"] == "shares":
                if code == "sz.300763":
                    (source,) = [
                        e
                        for e in extra
                        if early.market.issuer(e) == code and e["EX_DIVIDEND_DATE"][:10] == ex
                    ]
                    if (
                        D(str(source["IT_RATIO"])) / 10 != D(r["capitalization"])
                        or source["BONUS_RATIO"]
                    ):
                        raise ValueError("Missing capitalization")
                elif term["cap"] != D(r["capitalization"]) or term["bonus"] != D(r["bonus"]):
                    raise ValueError("Incorrect allocation of bonus shares")
                if (
                    not any(
                        early.market.issuer(e) == code
                        and e["END_DATE"][:10] == ex
                        and (e["LISTING_DATE"] or "")[:10] == r["listing"]
                        and e["NOTICE_DATE"][:10] == r["notice"]
                        and "股上市" in e["CHANGE_REASON"]
                        for e in records
                    )
                    or abs(
                        panel.multiplier[i, j] - 1 - float(r["bonus"]) - float(r["capitalization"])
                    )
                    > 1e-9
                ):
                    raise ValueError("Share listing or multiplier conflict")
        prior = D(str(panel.bars[i, j - 1, 3]))
        ref = D(str(panel.bars[i, j, 4]))
        r.update(
            prior=str(prior),
            reference=str(ref),
            entry=entitlement(r, prior, ref, panel.dates[j - 1]),
        )
    return rows


def prepare(panel, events: dict, days: list, plan: dict, validation: bool, verified: list) -> tuple:
    from scripts import prepare_g150_continuous as feed

    # All previously unaudited events still go through the original strict checks.
    subset = {c for names in plan.values() for c in names}
    fixes = [r for r in verified if r["code"] in subset and days[0] <= r["ex"] <= days[-1]]
    terms = events.copy()
    if fixes:
        panel = replace(panel, anomalies=panel.anomalies.copy())
    for r in fixes:
        c, d = r["code"], r["ex"]
        terms.pop((c, d), None)
        panel.anomalies[panel.codes.index(c), panel.dates.index(d)] = False
    args, unknown, proof = feed.build_tape(panel, terms, days, plan, validation)
    actions = args[1]
    for r in fixes:
        if r["entry"] is not None:
            actions.append(r["entry"])
    actions.sort(key=lambda e: (e["code"], e["ex_date"]))
    proof["ledger_evidence"] = fixes
    return args, unknown, proof
