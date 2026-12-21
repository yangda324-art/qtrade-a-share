"""Order-invariant opening baskets on the frozen historical swing ledger."""

from __future__ import annotations

from collections import Counter
from decimal import Decimal

from qtrade.backtest.size_robustness import capacity
from qtrade.backtest.swing_runoff import reserve_exit
from qtrade.backtest.swing_study import CAP, START, summary
from qtrade.execution.historical_account import CorporateAction, number
from qtrade.execution.historical_batch import Demand, allocate
from qtrade.execution.historical_swing import SwingAccount
from qtrade.risk.research_rules import checked_open, sell_quantity

ZERO = Decimal(0)


def _sell(account: SwingAccount, pending: set, rows: dict, prior: dict, attempts: list) -> None:
    for c in sorted(pending):
        row = rows[c]
        _, reason = checked_open(c, account.day, "sell", row)
        held = account.quantity(c)
        prev = prior[c]
        # Odd-lot final exits use the raw volume bound, not the buy-lot cap.
        limit = 0
        if prev["vendor_trade_status"] == "1" and not prev["observed_activity_blocked"]:
            limit = int(number(prev["volume"]) // 100)
        qty = 0 if reason else sell_quantity(c, held, account.available(c), held, limit)
        if qty:
            account.trade(c, "sell", qty, number(row["open"]))
            if c not in account.active_cycles:
                pending.remove(c)
        attempts.append(
            dict(
                date=account.day,
                code=c,
                side="sell",
                quantity=qty,
                reason=None if qty else reason or "quantity_cash_or_lock",
                pending=c in pending,
            )
        )


def _buy(
    account: SwingAccount,
    rows: dict,
    prior: dict,
    ex: set,
    orders: dict,
    funds: Decimal,
    slots: int,
    attempts: list,
    *,
    topup: bool,
) -> dict:
    day = account.day
    requests, reasons = {}, {}
    for c, budget in orders.items():
        row = rows.get(c)
        _, reason = checked_open(c, day, "buy", row)
        if (c, day) in ex:
            reason = "ex_date_entry"
        if reason:
            reasons[c] = reason
            continue
        limit = capacity(c, prior[c]) if c in prior else 0
        requests[c] = Demand(number(row["open"]), budget, limit)
    fills = allocate(day, requests, funds, slots)
    carry = {}
    for c in sorted(orders):
        qty = fills.get(c, 0)
        entry = dict(
            date=day,
            code=c,
            side="buy",
            quantity=qty,
            pending=False,
            reason=None if qty else reasons.get(c, "batch_budget_slots_or_volume"),
        )
        if topup:
            entry["topup"] = True
        if qty:
            order = requests[c]
            account.trade(c, "buy", qty, order.price)
            remainder = order.budget - order.price * qty - number(account.journal[-1]["fee"])
            if not topup and qty == order.capacity and remainder > 0:
                carry[c] = remainder
        attempts.append(entry)
    return carry


def batch_replay(
    tape: dict, events: list, endings: dict, calendar: list[str], days: list[str], schedule: dict
) -> tuple[dict, dict]:
    """The schedule fixes membership, not priority. Keep retries and sale proceeds separate."""
    if reserve_exit(days, schedule) != schedule:
        raise ValueError("Unsafe liquidation window")
    slots = len(schedule[min(schedule)])
    if not slots or any(
        len(set(v)) != slots or len(v) != slots for d, v in schedule.items() if d != max(schedule)
    ):
        raise ValueError("Unequal or duplicate targets")
    weight = CAP / slots
    account = SwingAccount(START, [CorporateAction.from_event(e) for e in events])
    ex = {(e["code"], e["ex_date"]) for e in events}
    attempts, marks = [], []
    last = max(schedule)
    ledger = dict(
        schedule=schedule,
        attempts=attempts,
        journal=account.journal,
        marks=marks,
        runoff=dict(
            exit_signal=last, retry_dates=days[days.index(last) + 2 :], removed_intervals=0
        ),
    )
    nav, exposure = [float(START)], []
    pending, carry = set(), {}
    first = calendar.index(days[0])
    if first == 0 or calendar[first : first + len(days)] != days:
        raise ValueError("Noncontiguous historical dates")
    for i, d in enumerate(days, start=first):
        prev = calendar[i - 1]
        rows, prior = tape[d], tape[prev]
        account.begin_day(d)
        target = schedule.get(prev)
        if target is not None:
            carry.clear()
            pending.update(set(account.active_cycles) - set(target))
        for c in account.active_cycles:
            if (c in endings and endings[c] <= d) or c not in rows or c not in prior:
                return dict(invalid=f"unknown_position:{d}:{c}"), ledger

        if pending or target or carry:
            opening = account.valuation(
                {c: rows[c] | {"close": rows[c]["open"]} for c in account.active_cycles}, endings
            )
            if opening["net_assets"] is None:
                return dict(invalid="unknown_open:" + d), ledger
            assets = number(opening["net_assets"])
            room = assets * CAP - number(opening["market_value"])
            cash = account.spendable
            _sell(account, pending, rows, prior, attempts)
            funds = max(ZERO, min(cash, room, account.spendable))
            if target:
                orders = {
                    c: number(nav[-1]) * weight for c in target if c not in account.active_cycles
                }
                carry = _buy(
                    account,
                    rows,
                    prior,
                    ex,
                    orders,
                    funds,
                    slots - len(account.active_cycles),
                    attempts,
                    topup=False,
                )
            elif carry:
                extras = {
                    c: max(
                        ZERO,
                        min(
                            remainder,
                            assets * weight - account.quantity(c) * number(rows[c]["open"]),
                        ),
                    )
                    for c, remainder in carry.items()
                    if c not in pending and account.quantity(c)
                }
                start = len(attempts)
                _buy(account, rows, prior, ex, extras, funds, len(extras), attempts, topup=True)
                for item in attempts[start:]:
                    item["remainder"] = str(carry[item["code"]])
                carry = {}
        account.close_day()
        state = account.valuation(rows, endings)
        if state["net_assets"] is None:
            return dict(invalid="unknown_close:" + d, claims=state["unknown_claims"]), ledger
        nav.append(state["net_assets"])
        exposure.append(state["market_value"] / nav[-1])
        marks.append(
            {
                k: state[k]
                for k in (
                    "date",
                    "cash",
                    "receivables",
                    "tax_reserve",
                    "market_value",
                    "net_assets",
                    "indicative_halted_marks",
                )
            }
        )
    if pending or account.active_cycles or account.receivables:
        return dict(invalid="unsettled_claim", pending=sorted(pending)), ledger
    stats = summary(account, nav, exposure)
    stats["missed"] = dict(Counter(a["reason"] for a in attempts if a["reason"]))
    stats["retry"] = sum(a["pending"] for a in attempts)
    return stats, ledger
