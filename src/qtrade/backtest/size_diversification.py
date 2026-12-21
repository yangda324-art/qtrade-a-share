"""Phase 10: compare portfolio breadth using the same point-in-time size snapshots."""

from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal as D

from qtrade.backtest.size_robustness import capacity, concentration
from qtrade.backtest.swing_study import CAP, START
from qtrade.execution.historical_account import number
from qtrade.execution.historical_swing import costs
from qtrade.risk.research_rules import checked_open


def widen(old: dict, snapshots: dict, strategy: str) -> dict:
    field = {"small_total": "total", "small_float": "float"}[strategy]
    result = {}
    for d in sorted(old)[:-1]:
        points = snapshots[d]
        if len(points) < 20 or any(
            r["status"] != "ok" or r["notice"] >= d or r["effective"] > d or number(r[field]) <= 0
            for r in points.values()
        ):
            raise ValueError(f"Invalid point-in-time ranks: {d}")
        top = sorted(points, key=lambda c: (number(points[c][field]), c))[:20]
        if top[:10] != old[d]:
            raise ValueError(f"Top ten changed: {d}")
        result[d] = top
    if not result or old[max(old)]:
        raise ValueError("Missing exit")
    return result | {max(old): []}


def checks(base: dict, new: dict) -> dict:
    if "invalid" in base or "invalid" in new:
        return {"valid": False}
    a, b = (s["audit"]["concentration"]["top"]["3"] for s in (base, new))
    return {
        "valid": True,
        "retention": new["net"] > 0
        and number(new["annualized"]) >= D(".9") * number(base["annualized"]),
        "drawdown": new["drawdown"] <= base["drawdown"],
        "sharpe": None not in (new["sharpe"], base["sharpe"]) and new["sharpe"] >= base["sharpe"],
        "concentration": None not in (a["net_share"], b["net_share"])
        and number(a["net_share"]) - number(b["net_share"]) >= D(".05"),
        "remaining": b["remaining"] > 0,
    }


def audit(ledger: dict, stats: dict, tape: dict, ex: set, slots: int) -> dict:
    """Reconcile recorded fills only. Phase 7's auditor assumes ten 8% weights."""
    schedule = ledger["schedule"]
    if slots not in (10, 20) or any(len(x) != slots for x in schedule.values() if x):
        raise ValueError("Unexpected breadth")
    weight = CAP / slots
    by_day = defaultdict(list)
    for e in ledger["journal"]:
        by_day[e["date"]].append(e)
    held = Counter()
    pnl = defaultdict(D)
    nav = cash = START
    tax = recv = fees = D(0)
    prev = None
    counts = []
    expected, actual = [], []
    marks = ledger["marks"]
    for i, m in enumerate(marks):
        day = m["date"]
        items = by_day[day]
        for e in items:
            if e["kind"] == "ex_entitlement":
                c = e["code"]
                held[c] += e["whole_shares"]
                div, reserve = number(e["cash_receivable"]), number(e["tax_reserve"])
                recv += div
                tax += reserve
                pnl[c] += div - reserve
        opened = {c: q * number(tape[day][c]["open"]) for c, q in held.items() if q}
        mv = sum(opened.values(), D(0))
        opening = cash + recv - tax + mv
        free, room = cash - tax, opening * CAP - mv
        for e in items:
            c = e["code"]
            if e["kind"] == "dividend_paid":
                recv -= number(e["cash"])
                cash += number(e["cash"])
            if e["kind"] == "record_entitlement" and held[c] != e["quantity"]:
                raise ValueError("Record date mismatch")
            if e["kind"] != "fill":
                continue
            side, q = e["side"], e["quantity"]
            row = tape[day][c]
            _, blocked = checked_open(c, day, side, row)
            price = number(row["open"])
            gross = price * q
            parts = costs(day, gross, side)
            fee = sum(parts.values())
            if (
                blocked
                or price != number(e["price"])
                or gross != number(e["notional"])
                or parts != {k: number(v) for k, v in e["costs"].items()}
                or fee != number(e["fee"])
            ):
                raise ValueError("Invalid fill or fees")
            fees += fee
            if side == "buy":
                cap = capacity(c, tape[prev][c])
                spent = gross + fee
                if (c, day) in ex or q > cap or q % 100 or spent > min(room, free):
                    raise ValueError("Blocked or excessive entry")
                if held[c]:
                    if prev in schedule or spent > opening * weight - opened[c]:
                        raise ValueError("Top-up exceeds target")
                    actual.append((day, c, q, spent))
                else:
                    remainder = nav * weight - spent
                    if c not in schedule.get(prev, []) or remainder < 0:
                        raise ValueError("Invalid initial allocation")
                    if q == cap and remainder:
                        expected.append((marks[i + 1]["date"], c, remainder))
                free -= spent
                room -= gross
                held[c] += q
                flow = -spent
            else:
                held[c] -= q
                if held[c] < 0:
                    raise ValueError("Oversold")
                flow = gross - fee
            cash += flow
            pnl[c] += flow
        counts.append(sum(q > 0 for q in held.values()))
        mv = sum((number(tape[day][c]["close"]) * q for c, q in held.items() if q), D(0))
        nav = cash + recv + mv - tax
        if counts[-1] > slots or any(
            number(m[k]) != x
            for k, x in (
                ("cash", cash),
                ("receivables", recv),
                ("market_value", mv),
                ("net_assets", nav),
                ("tax_reserve", tax),
            )
        ):
            raise ValueError(f"Daily account mismatch {day}")
        prev = day
    attempts = [e for e in ledger["attempts"] if e.get("topup")]
    fills = [e for e in attempts if e["quantity"]]
    if expected != [(e["date"], e["code"], number(e["remainder"])) for e in attempts] or (
        [(d, c, q) for d, c, q, _ in actual]
        != [(e["date"], e["code"], e["quantity"]) for e in fills]
        or any(a[-1] > number(e["remainder"]) for a, e in zip(actual, fills, strict=True))
    ):
        raise ValueError("Incorrect top-up timing, amount or quantity")
    if (
        any(held.values())
        or recv
        or fees != number(stats["total_cost"])
        or sum(pnl.values()) != nav - START
        or abs(nav - START - number(stats["net"])) > D(".00001")
    ):
        raise ValueError("Unreconciled terminal account")
    return dict(
        concentration=concentration(pnl),
        mean_held=sum(counts) / len(counts),
        peak_held=max(counts),
        full_days=counts.count(slots),
        topups=len(actual),
    )
