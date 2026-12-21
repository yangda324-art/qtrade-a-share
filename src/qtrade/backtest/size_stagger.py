"""Checks for the one-session, volume-limited entry experiment."""

from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal as D

from qtrade.backtest.size_robustness import WEIGHT, capacity, concentration
from qtrade.backtest.swing_study import CAP, START
from qtrade.execution.historical_account import number
from qtrade.execution.historical_swing import costs
from qtrade.risk.research_rules import checked_open


def checks(base: dict, result: dict, original_top: dict, new_top: dict) -> dict[str, bool]:
    """Compare unrounded metrics only after the ledger and schedule have reconciled."""
    return {
        "exposure": number(result["exposure"]) - number(base["exposure"]) >= D(".02"),
        "annualized": number(result["annualized"]) - number(base["annualized"]) >= D(".005"),
        "sharpe": result["sharpe"] is not None and result["sharpe"] >= base["sharpe"],
        "drawdown": number(result["drawdown"]) - number(base["drawdown"]) <= D(".02"),
        "concentration": new_top["net_share"] is not None
        and number(new_top["net_share"]) - number(original_top["net_share"]) <= D(".05"),
        "remaining_profit": new_top["remaining"] > 0,
    }


def audit(ledger: dict, stats: dict, tape: dict, ex: set[tuple[str, str]]) -> dict:
    """Rebuild cash, positions, eligibility and next-open budget from the recorded fills."""
    journal = defaultdict(list)
    for item in ledger["journal"]:
        journal[item["date"]].append(item)
    attempts = [a for a in ledger["attempts"] if a.get("topup")]
    expected, actual = [], []
    held, pnl = Counter(), defaultdict(D)
    cash, nav = START, START
    recv = tax = fees = extra_amount = extra_fees = D(0)
    days = [m["date"] for m in ledger["marks"]]
    for i, mark in enumerate(ledger["marks"]):
        day = days[i]
        prev = days[i - 1] if i else None
        target = ledger["schedule"].get(prev)
        items = journal[day]
        for e in items:
            if e["kind"] == "ex_entitlement":
                c = e["code"]
                dividend, reserve = number(e["cash_receivable"]), number(e["tax_reserve"])
                recv += dividend
                tax += reserve
                pnl[c] += dividend - reserve
                held[c] += e["whole_shares"]
        opened = {c: q * number(tape[day][c]["open"]) for c, q in held.items() if q}
        mv = sum(opened.values(), D(0))
        opening_nav = cash + recv - tax + mv
        room = opening_nav * CAP - mv
        free = cash - tax
        for e in items:
            c = e["code"]
            if e["kind"] == "record_entitlement" and held[c] != e["quantity"]:
                raise ValueError("Record-date shares changed")
            if e["kind"] == "dividend_paid":
                recv -= number(e["cash"])
                cash += number(e["cash"])
            if e["kind"] != "fill":
                continue
            qty, side = e["quantity"], e["side"]
            price, fee = number(e["price"]), number(e["fee"])
            gross = qty * price
            parts = costs(day, gross, side)
            if (
                price != number(tape[day][c]["open"])
                or gross != number(e["notional"])
                or parts != {k: number(v) for k, v in e["costs"].items()}
                or fee != sum(parts.values())
            ):
                raise ValueError("Price or cost mismatch")
            fees += fee
            if side == "buy":
                cap = capacity(c, tape[prev][c])
                spent = gross + fee
                _, reason = checked_open(c, day, side, tape[day][c])
                if reason or (c, day) in ex or qty > cap or qty % 100 or spent > min(free, room):
                    raise ValueError("Blocked or excessive purchase")
                if held[c]:
                    if target is not None or spent > opening_nav * WEIGHT - opened[c]:
                        raise ValueError("Invalid top-up weight or date")
                    actual.append((day, c, qty, spent))
                    extra_amount += gross
                    extra_fees += fee
                else:
                    remaining = nav * WEIGHT - spent
                    if not target or c not in target or remaining < 0:
                        raise ValueError("Unexpected initial buy")
                    if qty == cap and remaining > 0:
                        expected.append((days[i + 1], c, remaining))
                room -= gross
                free -= spent
                held[c] += qty
                flow = -spent
            else:
                held[c] -= qty
                if held[c] < 0:
                    raise ValueError("Negative holdings")
                flow = gross - fee
            cash += flow
            pnl[c] += flow
        mv = sum((q * number(tape[day][c]["close"]) for c, q in held.items() if q), D(0))
        nav = cash + recv + mv - tax
        daily = dict(cash=cash, receivables=recv, tax_reserve=tax, market_value=mv, net_assets=nav)
        if any(number(mark[k]) != v for k, v in daily.items()):
            raise ValueError("Daily reconciliation failed: " + day)
    if expected != [(a["date"], a["code"], number(a["remainder"])) for a in attempts]:
        raise ValueError("Missing, late, duplicated or out-of-order top-up")
    fills = [a for a in attempts if a["quantity"]]
    if [(d, c, q) for d, c, q, _ in actual] != [
        (a["date"], a["code"], a["quantity"]) for a in fills
    ] or any(cost > number(a["remainder"]) for (*_, cost), a in zip(actual, fills, strict=True)):
        raise ValueError("Top-up fill mismatch or exceeded unspent budget")
    if (
        any(held.values())
        or recv
        or fees != number(stats["total_cost"])
        or sum(pnl.values()) != nav - START
        or abs(number(stats["net"]) - nav + START) > D(".00001")
    ):
        raise ValueError("Final account reconciliation failed")
    return dict(
        days=len(days),
        attempts=len(attempts),
        fills=len(fills),
        missed=Counter(a["reason"] for a in attempts if not a["quantity"]),
        notional=float(extra_amount),
        fees=float(extra_fees),
        concentration=concentration(pnl),
    )
