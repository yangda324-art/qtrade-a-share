"""Extend historical action coverage beyond an intended exit, not the trading window."""

from __future__ import annotations

from decimal import ROUND_HALF_UP
from decimal import Decimal as D

from qtrade.data.research_training_panel import Panel


def extend_coverage(
    prepared: tuple, panel: Panel, events: dict, listings: dict, notice: dict
) -> tuple:
    """Register a verified ordinary distribution. Only actual record-close lots earn it."""
    args, unresolved, proof = prepared
    tape, actions, ends, calendar, days, plan = args
    code, ex = key = (notice["code"], notice["ex"])
    record, published = notice["record"], notice["notice"]
    pay, listing = notice["payment"], notice["listing"]
    cash, bonus, cap = (D(notice[k]) for k in ("cash", "bonus", "cap"))
    if (
        key not in unresolved
        or any((a["code"], a["ex_date"]) == key for a in actions)
        or not any(d < record and code in names for d, names in plan.items())
        or notice["differential"] is not False
        or not published <= record < ex <= min(pay, listing)
        or not {record, ex, pay, listing}.issubset(days)
        or cash <= 0
        or cap <= 0
        or bonus != 0
        or listings.get(key) != published
        or events.get(key)
        != dict(notice=published, record=record, cash=cash, bonus=bonus, cap=cap, rows=1)
    ):
        raise ValueError("Unverified or duplicate carry action")

    i, j = panel.codes.index(code), panel.dates.index(ex)
    before, ref = (D(str(x)) for x in unresolved[key])
    if (
        j == 0
        or panel.dates[j - 1] != record
        or panel.anomalies[i, j]
        or panel.cash[i, j] != float(cash)
        or panel.multiplier[i, j] != float(1 + cap)
        or before <= cash
        or ref <= 0
        or before != D(str(tape[record][code]["close"]))
        or ref != D(str(tape[ex][code]["preclose"]))
        or ((before - cash) / (1 + cap)).quantize(D("0.01"), rounding=ROUND_HALF_UP) != ref
    ):
        raise ValueError("Carry reference mismatch")

    event = dict(
        event_id=code + ":" + ex,
        code=code,
        record_date=record,
        ex_date=ex,
        cash_pay_date=pay,
        bonus_listing_date=listing,
        cash_per_share_before_tax=str(cash),
        bonus_per_share=str(bonus),
        capitalization_per_share=str(cap),
    )
    remaining = unresolved.copy()
    del remaining[key]
    audit = proof | {"carry_notice": notice, "carry_reference": [str(before), str(ref)]}
    return (tape, [*actions, event], ends, calendar, days, plan), remaining, audit
