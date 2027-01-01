"""Historical only: identical rebalance mechanics for the three Phase 12 sleeves."""

from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal as D

from qtrade.backtest.funding_retry import retry_amount
from qtrade.backtest.size_robustness import capacity
from qtrade.backtest.swing_study import CAP, START, summary
from qtrade.execution.historical_account import CorporateAction, number
from qtrade.execution.historical_batch import Demand, allocate
from qtrade.execution.historical_delisting import MARK, mark_delisting
from qtrade.execution.historical_swing import SwingAccount, costs
from qtrade.risk.research_rules import checked_open, sell_quantity

MODES = ("base", "screen", "half")
SLOTS = 20
ZERO = D(0)


def targets(names: list[str], low: set[str], mode: str) -> dict[str, D]:
    if mode not in MODES or len(names) != SLOTS or len(set(names)) != SLOTS:
        raise ValueError("Wrong portfolio or breadth")
    count = len(low.intersection(names))
    if (mode == "screen" and count) or count == SLOTS:
        raise ValueError("Invalid low-score membership")
    cut = D(".02") if mode == "half" else CAP / SLOTS
    other = (CAP - count * cut) / (SLOTS - count)
    return {c: cut if c in low else other for c in names}


def _trim(account: SwingAccount, rows: dict, prior: dict, pending: dict, attempts: list) -> None:
    for c, limit in sorted(pending.items()):
        price = number(rows[c]["open"])
        held = account.quantity(c)
        desired = held if not limit else max(0, int((held * price - limit) / price))
        if not sell_quantity(c, desired, held, held, held):
            del pending[c]
            continue
        _, reason = checked_open(c, account.day, "sell", rows[c])
        yesterday = prior[c]
        cap = 0
        if yesterday["vendor_trade_status"] == "1" and not yesterday["observed_activity_blocked"]:
            cap = int(number(yesterday["volume"]) // 100)
        qty = 0 if reason else sell_quantity(c, desired, account.available(c), held, cap)
        if qty:
            account.trade(c, "sell", qty, price)
        if not sell_quantity(c, desired - qty, held - qty, held - qty, held - qty):
            del pending[c]
        attempts.append(
            dict(
                date=account.day,
                code=c,
                side="sell",
                quantity=qty,
                reason=None if qty else reason or "volume_or_lock",
                pending=c in pending,
            )
        )


def _purchases(
    account: SwingAccount,
    rows: dict,
    prior: dict,
    ex: set,
    budgets: dict,
    funds: D,
    slots: int,
    attempts: list,
    retry: bool,
) -> dict:
    day = account.day
    carry = {}
    for held in (True, False):
        orders, blocked = {}, {}
        for c, budget in budgets.items():
            if bool(account.quantity(c)) != held:
                continue
            _, reason = checked_open(c, day, "buy", rows.get(c))
            if (c, day) in ex:
                reason = "ex_date_entry"
            if reason:
                blocked[c] = reason
                continue
            cap = capacity(c, prior[c]) if c in prior else 0
            orders[c] = Demand(number(rows[c]["open"]), budget, cap)
        for c, reason in sorted(blocked.items()):
            attempts.append(
                dict(date=day, code=c, side="buy", quantity=0, reason=reason, topup=retry)
            )
        fills = allocate(day, orders, funds, len(orders) if held else slots)
        for c, qty in fills.items():
            fee = ZERO
            order = orders[c]
            if qty:
                account.trade(c, "buy", qty, order.price)
                fee = number(account.journal[-1]["fee"])
                funds -= qty * order.price + fee
            if not retry:
                left = retry_amount(day, c, rows[c], prior.get(c), ex, order.budget, qty, fee)
                if left:
                    carry[c] = left
            attempts.append(
                dict(
                    date=day,
                    code=c,
                    side="buy",
                    quantity=qty,
                    reason=None if qty else "budget_slots_or_lot",
                    topup=retry,
                    budget=str(order.budget),
                )
            )
        if funds < 0 or len(account.active_cycles) > SLOTS:
            raise ValueError("Position or cash limit exceeded")
    return carry


def rebalance(
    account: SwingAccount,
    rows: dict,
    prior: dict,
    ex: set,
    assets: D,
    invested: D,
    goal: dict,
    pending: dict,
    carry: dict,
    attempts: list,
    *,
    fresh: bool,
) -> dict:
    """Freeze buying power before sales. A new signal supersedes old sell limits."""
    positions = set(account.active_cycles)
    funds = max(ZERO, min(account.spendable, assets * CAP - invested))
    opened = {c: account.quantity(c) * number(rows[c]["open"]) for c in positions}
    if fresh:
        pending.clear()
        pending.update({c: goal.get(c, ZERO) for c in positions if opened[c] > goal.get(c, ZERO)})
    budgets = {}
    for c, amount in goal.items():
        if not fresh and c not in carry:
            continue
        gap = amount - opened.get(c, ZERO)
        if not fresh:
            gap = min(gap, carry[c])
        if gap > 0 and c not in pending:
            budgets[c] = gap
    _trim(account, rows, prior, pending, attempts)
    return _purchases(
        account, rows, prior, ex, budgets, funds, SLOTS - len(positions), attempts, not fresh
    )


def replay(
    tape: dict,
    events: list,
    endings: dict,
    calendar: list,
    days: list,
    schedule: dict,
    *,
    weights: dict,
    labels: dict,
) -> tuple[dict, dict]:
    account = SwingAccount(START, [CorporateAction.from_event(e) for e in events])
    ex = {(e["code"], e["ex_date"]) for e in events}
    i0 = calendar.index(days[0])
    if (
        not i0
        or calendar[i0 : i0 + len(days)] != days
        or set(schedule) != set(weights)
        or schedule[max(schedule)]
    ):
        raise ValueError("Trading calendar or schedule mismatch")
    pending, carry, current = {}, {}, {}
    marks, attempts, nav = [], [], [float(START)]
    frozen = ZERO
    status = {}
    for i, day in enumerate(days, i0):
        prev = calendar[i - 1]
        rows = tape[day]
        account.begin_day(day)
        for c in sorted(set(account.active_cycles) | set(carry)):
            if endings.get(c) == day:
                if account.quantity(c):
                    frozen += mark_delisting(account, c, day, calendar[:i], tape)
                pending.pop(c, None)
                carry.pop(c, None)
        fresh = prev in schedule
        if fresh:
            current = {c: number(v) for c, v in weights[prev].items()}
            if set(current) != set(schedule[prev]) or (
                current
                and (
                    len(current) != SLOTS
                    or abs(sum(current.values()) - CAP) > D("1e-20")
                    or min(current.values()) <= 0
                )
            ):
                raise ValueError("Invalid target weights")
            if current:
                status = labels[prev]
            carry.clear()
        if any(
            c not in rows or c not in tape[prev] or endings.get(c, "9999") <= day
            for c in account.active_cycles
        ):
            raise ValueError("Unpriced position " + day)
        if fresh or pending or carry:
            opening = account.valuation(
                {c: dict(rows[c], close=rows[c]["open"]) for c in account.active_cycles}, endings
            )
            if opening["net_assets"] is None:
                raise ValueError("Unknown opening assets " + day)
            assets = number(opening["net_assets"]) + frozen
            invested = number(opening["market_value"]) + frozen
            goal = {
                c: v * (number(nav[-1]) if fresh else assets)
                for c, v in current.items()
                if endings.get(c, "9999") > day
            }
            carry = rebalance(
                account,
                rows,
                tape[prev],
                ex,
                assets,
                invested,
                goal,
                pending,
                carry,
                attempts,
                fresh=fresh,
            )
        account.close_day()
        state = account.valuation(rows, endings)
        if state["net_assets"] is None:
            raise ValueError("Unresolved close " + day)
        state["delisted_value"] = float(frozen)
        state["net_assets"] = float(number(state["net_assets"]) + frozen)
        mv = {p["code"]: p["value"] for p in state.pop("positions")}
        state["low_value"] = sum(v for c, v in mv.items() if status.get(c) == "low")
        state["unknown_value"] = sum(v for c, v in mv.items() if c not in status)
        state["largest"] = max(mv.values(), default=0)
        nav.append(state["net_assets"])
        marks.append(state)
    if pending or account.active_cycles or carry:
        raise ValueError("Unliquidated account")
    stats = summary(account, nav, [m["market_value"] / m["net_assets"] for m in marks])
    for field in ("low_value", "unknown_value", "largest"):
        stats[field] = sum(m[field] / m["net_assets"] for m in marks) / len(marks)
    stats["total_cost"] = round(sum(stats["costs"].values()), 2)
    stats["missed"] = dict(Counter(x["reason"] for x in attempts if x["reason"]))
    stats["topups"] = sum(bool(x.get("topup") and x["quantity"]) for x in attempts)
    return stats, dict(
        schedule=schedule, weights=weights, attempts=attempts, journal=account.journal, marks=marks
    )


def audit(book: dict, tape: dict, events: list, stats: dict) -> None:
    """Rebuild individual cash and stock balances from the fills and entitlement records."""
    by_day = defaultdict(list)
    for e in book["journal"]:
        by_day[e["date"]].append(e)
    ex = {(e["code"], e["ex_date"]) for e in events}
    held = Counter()
    cash = nav = START
    fees = tax = recv = frozen = ZERO
    previous_signal = last_signal = prev = None
    prior_budgets = {}
    weights = {}
    for mark in book["marks"]:
        day = mark["date"]
        entries = by_day[day]
        for e in entries:
            c = e["code"]
            if e["kind"] == MARK:
                if held[c] != e["quantity"] or e["cash"] or e["fee"]:
                    raise ValueError("Invalid recovery")
                held[c] = 0
                frozen += number(e["valuation"])
            elif e["kind"] == "ex_entitlement":
                held[c] += e["whole_shares"]
                recv += number(e["cash_receivable"])
                tax += number(e["tax_reserve"])
        opening = {c: q * number(tape[day][c]["open"]) for c, q in held.items() if q}
        invested = sum(opening.values(), frozen)
        total = cash + recv - tax + invested
        room = min(total * CAP - invested, cash - tax)
        fresh = prev in book["weights"]
        if fresh:
            last_signal = prev
            weights = {c: number(v) for c, v in book["weights"][prev].items()}
            prior_budgets = {c: nav * v - opening.get(c, ZERO) for c, v in weights.items()}
        traded = set()
        names = set(opening)
        for e in entries:
            c = e["code"]
            if e["kind"] == "record_entitlement" and held[c] != e["quantity"]:
                raise ValueError("Entitlement position mismatch")
            if e["kind"] == "dividend_paid":
                recv -= number(e["cash"])
                cash += number(e["cash"])
            if e["kind"] != "fill":
                continue
            side, q = e["side"], e["quantity"]
            price = number(tape[day][c]["open"])
            value = price * q
            charge = costs(day, value, side)
            fee = sum(charge.values())
            if (
                c in traded
                or q <= 0
                or price != number(e["price"])
                or value != number(e["notional"])
                or checked_open(c, day, side, tape[day][c])[1]
                or fee != number(e["fee"])
                or charge != {k: number(v) for k, v in e["costs"].items()}
            ):
                raise ValueError("Invalid fill or costs")
            traded.add(c)
            fees += fee
            if side == "buy":
                spent = value + fee
                if (
                    last_signal is None
                    or (not fresh and last_signal != previous_signal)
                    or c not in weights
                    or (c, day) in ex
                    or q > capacity(c, tape[prev][c])
                    or q % 100
                    or spent > room
                    or spent > prior_budgets[c]
                    or (not fresh and spent > total * weights[c] - opening.get(c, ZERO))
                ):
                    raise ValueError("Invalid target, retry or buying power")
                names.add(c)
                prior_budgets[c] -= spent
                room -= spent
                cash -= spent
                held[c] += q
            else:
                if side != "sell" or q > held[c] or q > int(number(tape[prev][c]["volume"]) // 100):
                    raise ValueError("Excess sale")
                cash += value - fee
                held[c] -= q
        mv = sum((q * number(tape[day][c]["close"]) for c, q in held.items() if q), ZERO)
        nav = cash + recv - tax + mv + frozen
        expected = dict(
            cash=cash,
            receivables=recv,
            tax_reserve=tax,
            market_value=mv,
            delisted_value=frozen,
            net_assets=nav,
        )
        if len(names) > SLOTS or any(number(mark[k]) != v for k, v in expected.items()):
            raise ValueError("Daily reconciliation failed " + day)
        previous_signal, prev = prev, day
    if (
        any(held.values())
        or fees != number(stats["total_cost"])
        or nav - START != number(round(stats["net"], 2))
    ):
        raise ValueError("Unreconciled terminal ledger")
