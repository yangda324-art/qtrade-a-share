"""Non-overlapping swing labels, block inference and historical daily portfolios."""

from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal

import numpy as np
import pandas as pd

from qtrade.backtest.monthly_selection import economic_label, rank_ic
from qtrade.execution.historical_account import CorporateAction, historical_fee, number
from qtrade.execution.historical_swing import SwingAccount
from qtrade.risk.research_rules import buy_quantity, checked_open, sell_quantity
from qtrade.strategies.research_swing import HISTORY, scores

START = Decimal("3500000")
CAP = Decimal(".80")
PERIODS = {
    "train": ("2021-01-04", "2022-12-30"),
    "validation": ("2023-01-03", "2023-12-29"),
    "review": ("2024-01-02", "2024-12-31"),
}


def interval(values: list[float], block: int) -> dict:
    v = np.asarray(values)
    n = len(v)
    starts = np.random.default_rng(20261217).integers(0, n, (5000, (n + block - 1) // block))
    idx = ((starts[..., None] + np.arange(block)) % n).reshape(5000, -1)[:, :n]
    avg = v[idx].mean(axis=1)
    return {
        "mean": float(v.mean()),
        "ci95": np.quantile(avg, [0.025, 0.975]).tolist(),
        "ci995": np.quantile(avg, [0.0025, 0.9975]).tolist(),
    }


def verify(events: list[dict], sessions: list[str]) -> dict:
    effective = {}
    ids = set()
    for e in events:
        a = CorporateAction.from_event(e)
        key = (a.code, a.ex_date)
        if (
            key in effective
            or a.event_id in ids
            or not e["announcement_date"]
            or e["announcement_date"] > a.record_date
            or sessions[sessions.index(a.record_date) + 1] != a.ex_date
            or (a.cash and a.cash_pay_date not in sessions)
            or (a.bonus + a.capitalization and a.bonus_listing_date not in sessions)
            or 1 + a.bonus + a.capitalization != number(e["share_multiplier"])
        ):
            raise ValueError("Unverified rights: " + a.event_id)
        ids.add(a.event_id)
        effective[key] = e
    return effective


def observations(
    tape: dict[str, dict],
    events: list[dict],
    endings: dict,
    calendar: list[str],
    market: list[dict],
    first: str,
    last: str,
    names: list[str],
) -> tuple[dict, dict, dict]:
    active = verify(events, calendar)
    sessions = calendar[: calendar.index(last) + 1]
    if [b["date"] for b in market] != sessions:
        raise ValueError("Market calendar mismatch")
    index = np.array([float(b["close"]) for b in market])
    by_code = defaultdict(dict)
    terms = defaultdict(list)
    for e in events:
        terms[e["code"]].append(e)
    for d in sessions:
        for code, r in tape[d].items():
            by_code[code][d] = r
    plans = {name: {} for name in ["baseline", *names]}
    stats = {name: [] for name in names}
    audit = {}
    for i in range(sessions.index(first), len(sessions) - 11, 10):
        day, entry, exit_day = sessions[i], sessions[i + 1], sessions[i + 11]
        window = sessions[i - HISTORY : i + 1]
        frame = scores(
            [tape[d] for d in window], sorted(by_code), active, index[i - HISTORY : i + 1], endings
        )
        if len(frame) < 30:
            raise ValueError("Too few signal-date members")
        plans["baseline"][day] = list(frame.index)
        for name in names:
            plans[name][day] = frame[name].nlargest(10, keep="first").index.tolist()
        # Freeze membership before future labels. Never omit a losing/unpriced security.
        labels = {
            c: economic_label(
                c,
                day,
                entry,
                exit_day,
                sessions[i + 1 : i + 12],
                by_code[c],
                terms[c],
                endings.get(c),
            )
            for c in frame.index
        }
        missing = {c: x["reason"] for c, x in labels.items() if x["return"] is None}
        if missing:
            raise ValueError(f"{day}: unknown labels: {missing}")
        returns = pd.Series({c: x["return"] for c, x in labels.items()})
        audit[day] = {
            "entry": entry,
            "exit": exit_day,
            "eligible": len(frame),
            "labels": returns.to_dict(),
            "flags": dict(Counter(f for x in labels.values() for f in x["execution_flags"])),
            "rights": sum(len(x["actions"]) for x in labels.values()),
            "scores": frame[names].to_dict(),
        }
        for name in names:
            top = float(returns.loc[plans[name][day]].mean())
            ic = rank_ic(frame[name].tolist(), returns.loc[frame.index].tolist())
            if ic is None:
                raise ValueError("Undefined IC")
            stats[name].append(
                {"date": day, "ic": ic, "top": top, "lift": top - float(returns.mean())}
            )
    if len(audit) < 20:
        raise ValueError("Insufficient complete intervals")
    flat = sessions[i + 10]
    for p in plans.values():
        p[flat] = []
    return plans, stats, audit


def summary(account: SwingAccount, nav: list[float], exposure: list[float]) -> dict:
    if account.active_cycles or account.fractions or account.receivables:
        raise ValueError("Unsettled terminal position or dividend")
    pnl = np.diff(nav)
    ret = pnl / np.asarray(nav[:-1])
    daily_vol = ret.std(ddof=1)
    downside = float(np.minimum(ret, 0).dot(np.minimum(ret, 0)) / len(ret)) ** 0.5
    trades = account.completed_pnls()
    if abs(
        nav[-1] - float(START) - sum(trades)
    ) > 1e-5 or account.cash - account.tax_reserve != number(nav[-1]):
        raise ValueError("Unreconciled account")
    fills = [f for f in account.journal if f["kind"] == "fill"]
    buys = [f for f in fills if f["side"] == "buy"]
    bought = sum(float(f["notional"]) for f in buys)
    net = nav[-1] - float(START)
    return {
        "return": net / float(START),
        "net": net,
        "net_bp": net * 10000 / bought if bought else None,
        "sharpe": float(np.sqrt(252) * ret.mean() / daily_vol) if daily_vol else None,
        "sortino": float(np.sqrt(252) * ret.mean() / downside) if downside else None,
        "annual_vol": float(np.sqrt(252) * daily_vol),
        "drawdown": float((1 - np.array(nav) / np.maximum.accumulate(nav)).max()),
        "exposure": float(np.mean(exposure)),
        "peak": max(exposure),
        "turnover": sum(float(f["notional"]) for f in fills) / float(START),
        "buy_days": len({f["date"] for f in buys}),
        "cycles": len(trades),
        "win_rate": sum(x > 0 for x in trades) / len(trades) if trades else None,
        "fills": len(fills),
        "daily_net": interval(pnl.tolist(), 30),
        "costs": {
            k: round(sum(float(f["costs"][k]) for f in fills), 2)
            for k in ("commission", "stamp", "transfer", "slippage")
        },
        "dividends": float(sum(c["dividends"] for c in account.cycles)),
        "reserve": float(account.tax_reserve),
        "events": sum(e["kind"] == "ex_entitlement" for e in account.journal),
    }


def replay(
    tape: dict[str, dict],
    events: list[dict],
    endings: dict,
    calendar: list[str],
    start: str,
    end: str,
    schedule: dict[str, list[str]],
    *,
    cost_multiplier: int = 1,
    staggered_entry: bool = False,
) -> tuple[dict, dict]:
    """Execute yesterday's targets only. Keep unavailable inventory and retry exits."""
    account = SwingAccount(
        START, [CorporateAction.from_event(e) for e in events], cost_multiplier=cost_multiplier
    )
    ex = {(e["code"], e["ex_date"]) for e in events}
    nav, exposure = [float(START)], []
    pending = set()
    carry: dict[str, tuple[Decimal, Decimal]] = {}
    attempts, marks = [], []
    evidence = {
        "schedule": schedule,
        "attempts": attempts,
        "marks": marks,
        "journal": account.journal,
    }
    for i in range(calendar.index(start), calendar.index(end) + 1):
        d, prev = calendar[i], calendar[i - 1]
        rows, prior = tape[d], tape[prev]
        account.begin_day(d)
        target = schedule.get(prev)
        # Consume once on the very next exchange session, even if that open is blocked.
        topups, carry = carry, {}
        if target is not None:
            topups.clear()
            pending.update(set(account.active_cycles) - set(target))
        for c in account.active_cycles:
            if (c in endings and endings[c] <= d) or c not in rows or c not in prior:
                return {"invalid": "unknown_position:" + d + ":" + c}, evidence
        budget = number(nav[-1]) * CAP / len(target) if target else Decimal(0)
        # Reserve only cash available before the auction. No reuse of proceeds
        # from other orders that have not actually settled at this open.
        cash = account.spendable
        before = account.valuation({c: r | {"close": r["open"]} for c, r in rows.items()}, endings)
        if before["net_assets"] is None:
            return {"invalid": "unknown_open:" + d}, evidence
        room = number(before["net_assets"]) * CAP - number(before["market_value"])
        entries = [c for c in (target or []) if c not in account.active_cycles]
        extras = [c for c in topups if c not in pending and account.quantity(c) > 0]
        for c in [*sorted(pending), *entries, *extras]:
            sell = c in pending
            topup = c in topups and not sell
            side = "sell" if sell else "buy"
            row = rows.get(c)
            _, reason = checked_open(c, d, side, row)
            if not sell and (c, d) in ex:
                reason = "ex_date_entry"
            if not sell and not topup and len(account.active_cycles) >= len(target):
                reason = "pending_slots"
            prior_row = prior.get(c)
            capacity = 0
            if (
                prior_row
                and prior_row["vendor_trade_status"] == "1"
                and not prior_row["observed_activity_blocked"]
            ):
                capacity = int(number(prior_row["volume"]) // 100)
            qty = 0
            if not reason:
                price = number(row["open"])
                if sell:
                    held = account.quantity(c)
                    qty = sell_quantity(c, held, account.available(c), held, capacity)
                else:
                    allowance = budget
                    if topup:
                        remainder, weight = topups[c]
                        slot = number(before["net_assets"]) * weight - account.quantity(c) * price
                        allowance = min(remainder, slot)
                    limit = max(Decimal(0), min(account.spendable, cash, room, allowance))
                    qty = buy_quantity(c, min(int(limit / price), capacity))
                    while qty:
                        value = qty * price
                        if (
                            value
                            + max(
                                historical_fee(d, value, side),
                                sum(account.fill_costs(value, side).values()),
                            )
                            <= limit
                        ):
                            break
                        qty = buy_quantity(c, qty - 100)
                if qty:
                    account.trade(c, side, qty, price)
                    if sell:
                        if c not in account.active_cycles:
                            pending.remove(c)
                    else:
                        spent = price * qty + number(account.journal[-1]["fee"])
                        cash -= spent
                        room -= price * qty
                        if (
                            staggered_entry
                            and not topup
                            and qty == buy_quantity(c, capacity)
                            and spent < budget
                        ):
                            carry[c] = (budget - spent, CAP / len(target))
                else:
                    reason = "quantity_cash_or_lock"
            attempts.append(
                {
                    "date": d,
                    "code": c,
                    "side": side,
                    "quantity": qty,
                    "reason": reason,
                    "pending": c in pending,
                    **({"topup": True, "remainder": str(topups[c][0])} if topup else {}),
                }
            )
        account.close_day()
        state = account.valuation(rows, endings)
        if state["net_assets"] is None:
            return {"invalid": "unknown_close:" + d, "claims": state["unknown_claims"]}, evidence
        nav.append(state["net_assets"])
        exposure.append(state["market_value"] / nav[-1])
        marks.append(
            {
                key: state[key]
                for key in (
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
        return {"invalid": "unsettled_claim", "pending": sorted(pending)}, evidence
    result = summary(account, nav, exposure)
    result["missed"] = dict(Counter(a["reason"] for a in attempts if a["reason"]))
    result["retry"] = sum(a["pending"] for a in attempts)
    return result, evidence


def select(stage: str, arms: dict, names: list[str]) -> list[str]:
    base = arms["baseline"]["account"]
    passed = []
    for name in names:
        arm = arms[name]
        a, p = arm["account"], arm["prediction"]
        checks = {
            "ic": p["ic"]["mean"] > 0,
            "lift": p["lift"]["mean"] > 0,
            "absolute": p["top"]["mean"] > 0.0016,
            "settled": "invalid" not in a and "invalid" not in base,
        }
        if checks["settled"]:
            checks.update(
                net=a["net"] > 0,
                beats=a["return"] > base["return"],
                unit=a["net_bp"] is not None
                and base["net_bp"] is not None
                and a["net_bp"] > base["net_bp"],
                breadth=a["cycles"] >= (30 if stage == "train" else 15)
                and a["buy_days"] >= (15 if stage == "train" else 10),
            )
            if stage != "train":
                checks["risk"] = (a["sharpe"] or 0) >= 1 and a["drawdown"] <= 0.1
            if stage == "review":
                checks["precision"] = min(p["lift"]["ci95"][0], a["daily_net"]["ci95"][0]) > 0
        arm["checks"] = checks
        if all(checks.values()):
            passed.append(name)
    if stage == "train":
        passed.sort(key=lambda n: -(arms[n]["account"]["sharpe"] or 0))
        return passed[:2]
    return passed[:1]
