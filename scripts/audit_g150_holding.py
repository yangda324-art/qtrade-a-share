"""Reconcile normal-session exposure to the sealed two-opening ledger (offline)."""

from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal as D

import pandas as pd

from qtrade.backtest.size_robustness import capacity
from qtrade.execution.historical_account import number
from qtrade.execution.historical_batch import Demand, allocate
from scripts import audit_g150_intraday as prior

BASE = prior.baseline
NAME = "ashare_g150_holding_v1"
OUT = prior.OUT.parent / NAME
ZERO = D(0)


def shortfall(
    code: str, day: str, price: D, gap: D, order: dict, limit: int, first_blocked: bool
) -> Counter:
    """Split a positive post-open gap; hypothetical lot sizing, never a fill."""
    if not order:
        return Counter(blocked=gap) if first_blocked else Counter(unbudgeted=gap)
    if order["reason"] not in (None, "batch_budget_slots_or_volume"):
        return Counter(blocked=gap)
    budget, qty = D(order["budget"]), order["quantity"]

    def affordable(bound: int) -> int:
        return allocate(day, {code: Demand(price, budget, bound)}, budget, 1)[code]

    individual = affordable(limit)
    unlimited = affordable(int(budget / price))
    if not 0 <= qty <= individual <= unlimited:
        raise ValueError("Unreconciled auction capacity")
    unspent = budget - price * qty
    # Prioritize demonstrable missing lots; NAV after fees can slightly shrink the gap.
    volume = min(gap, price * (unlimited - individual))
    shared = min(gap - volume, price * (individual - qty))
    residual = gap - volume - shared
    unbudgeted = max(ZERO, gap - unspent)
    return Counter(
        volume=volume, shared=shared, unbudgeted=unbudgeted, rounding=residual - unbudgeted
    )


def snapshots(book: dict):
    by_day = defaultdict(list)
    for e in book["journal"]:
        by_day[e["date"]].append(e)
    targets = book["schedule"]
    marks = book["marks"]
    for prev, first, second, held, _, buys, retries in prior.rotations(book):
        day = second["date"]
        i = next(i for i, m in enumerate(marks) if m["date"] == day)
        normal = marks[i + 1 : i + 19]
        if len(normal) != 18 or normal[-1]["date"] not in targets:
            raise ValueError("Missing full cycle")
        for e in by_day[day]:
            if e["kind"] == "ex_entitlement":
                held[e["code"]] += e["whole_shares"]
            elif e["kind"] == "fill":
                held[e["code"]] += (1 if e["side"] == "buy" else -1) * e["quantity"]
        if min(held.values(), default=0) < 0:
            raise ValueError("Negative position")
        yield (
            targets[prev["date"]],
            first,
            second,
            +held,
            by_day[day],
            {a["code"]: a for a in buys},
            {a["code"]: a for a in retries},
            normal,
        )


def attribute(
    quote: dict,
    target: list,
    first: dict,
    second: dict,
    held: dict,
    events: list,
    buys: dict,
    retries: dict,
    normal: list,
) -> dict:
    day = second["date"]
    opened = {c: D(quote[c, day]["open"]) * qty for c, qty in held.items()}
    mv = sum(opened.values(), ZERO)
    nav, _, _ = prior.funding(events, first, mv)
    end = sum((D(quote[c, day]["close"]) * v for c, v in held.items()), ZERO)
    if end != number(second["market_value"]) or nav - mv + end != number(second["net_assets"]):
        raise ValueError(f"Opening ledger mismatch {day}")
    pieces = Counter(
        dict(
            volume=ZERO,
            shared=ZERO,
            blocked=ZERO,
            rounding=ZERO,
            unbudgeted=ZERO,
            offset=-sum((v for c, v in opened.items() if c not in target), ZERO),
        )
    )
    for c in target:
        gap = nav * D(".04") - opened.get(c, ZERO)
        if gap <= 0:
            pieces["offset"] += gap
            continue
        old = quote[c, first["date"]]
        limit = capacity(
            c,
            dict(
                volume=old["volume"],
                vendor_trade_status=old["tradestatus"],
                observed_activity_blocked=D(old["volume"]) <= 0 or D(old["amount"]) <= 0,
            ),
        )
        blocked = buys.get(c, {}).get("reason") not in (None, "batch_budget_slots_or_volume")
        parts = shortfall(c, day, D(quote[c, day]["open"]), gap, retries.get(c), limit, blocked)
        if min(parts.values()) < 0 or sum(parts.values()) != gap:
            raise ValueError("Duplicate attribution")
        pieces.update(parts)
    if sum(pieces.values()) != nav * D(".8") - mv:
        raise ValueError("Exposure bridge mismatch")
    d2 = second["market_value"] / second["net_assets"]
    later = [r["market_value"] / r["net_assets"] for r in normal]
    return dict(
        day=day,
        names=len(held),
        targets_held=len(set(held) & set(target)),
        first=first["market_value"] / first["net_assets"],
        after_open=float(mv / nav),
        second=d2,
        normal=sum(later) / 18,
        below=sum(v < 0.8 for v in later),
        opening_to_close=float(mv / nav) - d2,
        holding_drift=d2 - sum(later) / 18,
        **{key: float(value / nav) for key, value in pieces.items()},
    )


def diagnose() -> pd.DataFrame:
    requested = defaultdict(set)
    inputs = {}
    for phase, sha in (("development", BASE.DEV), ("validation", BASE.TEST)):
        b = BASE.accounts(phase, sha)["2"][0][0]
        inputs[phase] = list(snapshots(b))
        for target, first, second, held, *_ in inputs[phase]:
            for code in set(held).union(target):
                requested[code].update([first["date"], second["date"]])
    quotes = prior.read_quotes(requested)
    return pd.DataFrame(
        dict(period=phase, **attribute(quotes, *row))
        for phase, rows in inputs.items()
        for row in rows
    )
