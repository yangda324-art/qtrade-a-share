"""Read-only diagnostics for the two ten-stock historical portfolios."""

from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal as D

from qtrade.backtest.swing_study import CAP, START
from qtrade.execution.historical_account import historical_fee, number
from qtrade.execution.historical_swing import costs
from qtrade.risk.research_rules import buy_quantity, checked_open

WEIGHT = CAP / 10


def concentration(pnl: dict[str, D]) -> dict:
    ordered = sorted(pnl.items(), key=lambda item: (-item[1], item[0]))
    total = sum(pnl.values(), D(0))
    positive = sum((v for v in pnl.values() if v > 0), D(0))
    top = {}
    for n in (1, 3, 5):
        part = sum((v for _, v in ordered[:n] if v > 0), D(0))
        top[str(n)] = dict(
            amount=float(part),
            net_share=float(part / total) if total > 0 else None,
            gains_share=float(part / positive) if positive else None,
            remaining=float(total - part),
        )
    return dict(
        symbols=len(pnl),
        profitable=sum(v > 0 for v in pnl.values()),
        gains=float(positive),
        losses=float(total - positive),
        top=top,
        by_symbol={k: float(v) for k, v in ordered},
    )


def capacity(code: str, prior: dict) -> int:
    if prior["observed_activity_blocked"] or prior["vendor_trade_status"] != "1":
        return 0
    return buy_quantity(code, int(number(prior["volume"]) // 100))


def next_open(
    day: str, tomorrow: str, table: dict, ex: set, mark: dict, held: dict, unfilled: dict
) -> dict:
    """Single-session headroom only. No fills, no future performance, no reused sale cash."""
    rows = table[tomorrow]
    mv = number(mark["market_value"])
    nav = number(mark["net_assets"])
    if any((c, tomorrow) in ex or c not in rows or rows[c]["open"] <= 0 for c in held):
        return {"date": tomorrow, "skipped": True, "fraction": 0.0, "notional": 0.0, "slots": 0}
    opened = {c: number(rows[c]["open"]) * q for c, q in held.items()}
    value = sum(opened.values(), D(0))
    opening_nav = nav - mv + value
    room = max(
        D(0), min(opening_nav * CAP - value, number(mark["cash"]) - number(mark["tax_reserve"]))
    )
    filled = D(0)
    slots = 0
    for c, remainder in unfilled.items():
        _, reason = checked_open(c, tomorrow, "buy", rows[c])
        if reason:
            continue
        price = number(rows[c]["open"])
        available = min(remainder, room, opening_nav * WEIGHT - opened[c])
        qty = buy_quantity(c, min(capacity(c, table[day][c]), int(available / price)))
        while qty:
            gross = price * qty
            cost = max(
                historical_fee(tomorrow, gross, "buy"), sum(costs(tomorrow, gross, "buy").values())
            )
            if gross + cost <= available:
                slots += 1
                filled += gross
                room -= gross + cost
                break
            qty = buy_quantity(c, qty - 100)
    return dict(
        date=tomorrow,
        skipped=False,
        fraction=float(filled / opening_nav),
        notional=float(filled),
        slots=slots,
    )


def audit(ledger: dict, stats: dict, tape: dict, ex: set, multiplier: int) -> dict:
    events = defaultdict(list)
    for e in ledger["journal"]:
        events[e["date"]].append(e)
    pnl = defaultdict(D)
    cash, recv, tax, fees = START, D(0), D(0), D(0)
    held, entry = {}, {}
    gaps = defaultdict(D)
    days = [m["date"] for m in ledger["marks"]]
    prev_nav = START
    exposure = D(0)
    target = []
    openings = limited = retained = 0
    available = []
    empty = Counter()
    for i, m in enumerate(ledger["marks"]):
        day = days[i]
        prev = days[i - 1] if i else None
        plan = ledger["schedule"].get(prev)
        if plan is not None:
            if len(set(plan)) != len(plan) or len(plan) not in (0, 10):
                raise ValueError("Expected ten targets or liquidation")
            target = plan
            retained += len(set(plan) & held.keys())
        unfilled = {}
        for e in events[day]:
            c = e["code"]
            if e["kind"] == "fill":
                fee = number(e["fee"])
                q, price = e["quantity"], number(e["price"])
                gross = q * price
                expected = {k: v * multiplier for k, v in costs(day, gross, e["side"]).items()}
                if (
                    gross != number(e["notional"])
                    or fee != sum(expected.values())
                    or expected != {k: number(v) for k, v in e["costs"].items()}
                ):
                    raise ValueError("Cost mismatch")
                fees += fee
                if e["side"] == "buy":
                    if c in held or not plan or c not in plan:
                        raise ValueError("Unexpected entry")
                    openings += 1
                    qty_cap = capacity(c, tape[prev][c])
                    if q > qty_cap or gross + fee > prev_nav * WEIGHT:
                        raise ValueError("Entry exceeded budget or capacity")
                    gap = max(D(0), WEIGHT - price * qty_cap / prev_nav)
                    entry[c] = (gross / prev_nav, gap)
                    if gap > 0:
                        limited += 1
                        unfilled[c] = prev_nav * WEIGHT - gross - fee
                    held[c] = q
                    change = -gross - fee
                else:
                    held[c] -= q
                    if held[c] < 0:
                        raise ValueError("Negative inventory")
                    if held[c] == 0:
                        del held[c], entry[c]
                    change = gross - fee
                cash += change
                pnl[c] += change
            elif e["kind"] == "record_entitlement":
                if held[c] != e["quantity"]:
                    raise ValueError("Wrong entitlement")
            elif e["kind"] == "ex_entitlement":
                held[c] += e["whole_shares"]
                dividend, reserve = number(e["cash_receivable"]), number(e["tax_reserve"])
                recv += dividend
                tax += reserve
                pnl[c] += dividend - reserve
            elif e["kind"] == "dividend_paid":
                paid = number(e["cash"])
                cash += paid
                recv -= paid
            else:
                raise ValueError("Unknown journal type")
        values = {c: q * number(tape[day][c]["close"]) for c, q in held.items()}
        mv = sum(values.values(), D(0))
        nav = cash + recv + mv - tax
        expected_mark = dict(
            cash=cash, receivables=recv, tax_reserve=tax, market_value=mv, net_assets=nav
        )
        if any(number(m[k]) != v for k, v in expected_mark.items()):
            raise ValueError(f"Ledger mismatch on {day}")
        prev_nav = nav
        exposure += mv / nav
        if plan and multiplier == 1:
            available.append(next_open(day, days[i + 1], tape, ex, m, held, unfilled))
        if not target:
            gaps["outside"] += CAP - mv / nav
            continue
        # Per active slot: target - weight = entry gap + drift since entry.
        for c in target:
            if c not in held:
                gaps["empty"] += WEIGHT
                empty[c] += 1
                continue
            initial, cap_gap = entry[c]
            gaps["capacity"] += cap_gap
            gaps["other_entry"] += WEIGHT - initial - cap_gap
            gaps["drift"] += initial - values[c] / nav
        gaps["pending_offset"] -= sum((v for c, v in values.items() if c not in target), D(0)) / nav
    n = len(days)
    if (
        held
        or recv
        or abs(sum(pnl.values()) - number(stats["net"])) > D("0.00001")
        or fees != number(stats["total_cost"])
        or abs(exposure / n - number(stats["exposure"])) > D("1e-10")
        or abs(sum(gaps.values()) + exposure - CAP * n) > D("1e-12")
    ):
        raise ValueError("Final reconciliation failed")
    return dict(
        concentration=concentration(pnl),
        utilization=dict(
            gaps={k: float(v / n) for k, v in gaps.items()},
            openings=openings,
            limited=limited,
            retained=retained,
            empty_slot_days=sum(empty.values()),
            missed=Counter(
                a["reason"] for a in ledger["attempts"] if a["side"] == "buy" and not a["quantity"]
            ),
            next_open=available,
        ),
    )
