"""Frozen SMC engine plus one closing profit guard; original engine remains unchanged."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict
from datetime import datetime, timedelta
from decimal import Decimal

import pandas as pd

from qtrade.backtest.metrics import compute_metrics
from qtrade.execution.historical_account import (
    CorporateAction,
    HistoricalAccount,
    historical_fee,
    number,
)
from qtrade.risk.research_rules import buy_quantity, checked_open, sell_quantity
from qtrade.risk.smc_historical import checked_intraday_sell, ohlc, prior_capacity
from qtrade.strategies.research_smc import entry_constraints
from qtrade.strategies.smc_holding import HOLDING_RULES, Holding
from qtrade.strategies.smc_profit_protection import PROTECTION_RULE, protect_at_close

D = Decimal


def run_smc_accounting(frames: dict[str, pd.DataFrame], events: list[dict], delistings: dict[str, str],
                       intents: list[dict], sessions: list[str], *, start: str, end: str) -> dict:
    """Fixed long-only policy. Daily OHLC fills are assumptions, never real orders."""
    if not "2020-01-01" <= start <= end <= "2024-12-31" or not 1 <= len(frames) <= 100:
        raise ValueError("unsupported period/symbol budget")
    if sum(len(f) for f in frames.values()) > 150000 or any(len(f) > 1500 for f in frames.values()):
        raise ValueError("row budget exceeded")
    if sessions != sorted(set(sessions)) or len(sessions) > 1500:
        raise ValueError("invalid calendar")
    calendar = set(sessions)
    dates = [d for d in sessions if start <= d <= end]
    if not dates:
        raise ValueError("empty simulation calendar")
    by_day: dict[str, dict[str, dict]] = {}
    for code, frame in frames.items():
        if (frame.session_date.duplicated().any() or not frame.session_date.is_monotonic_increasing
                or set(frame.vendor_code) != {code} or set(frame.adjustflag) != {"3"}
                or not set(frame.session_date) <= calendar):
            raise ValueError("invalid historical frame")
        for row in frame[frame.session_date <= end].to_dict("records"):
            by_day.setdefault(row["session_date"], {})[code] = row
    next_day = dict(zip(sessions[:-1], sessions[1:], strict=True))
    entries: dict[str, list[dict]] = {}
    seen = set()
    for intent in intents:
        key = (intent["code"], intent["confirmed_on"])
        due = next_day.get(intent["confirmed_on"])
        if (key in seen or key[0] not in frames or intent.get("kind") != "historical_research_intent_not_order"
                or intent["confirmed_on"] not in calendar or due != intent["earliest_entry_session"]):
            raise ValueError("invalid/duplicate intent or next-session timing")
        seen.add(key)
        # Independent period starts: warm-up signals cannot open inherited positions.
        if start <= intent["confirmed_on"] <= end and due is not None and due <= end:
            entries.setdefault(due, []).append(intent)
    account = HistoricalAccount(D(HOLDING_RULES["initial_cash"]), [CorporateAction.from_event(e) for e in events])
    action_dates = {(e["code"], e["ex_date"]) for e in events}
    holdings: dict[str, Holding] = {}
    trend_sessions = HOLDING_RULES["trend_exit_sessions"]
    closes = {code: deque(maxlen=trend_sessions) for code in frames}
    attempts, snapshots, adjustments, decisions = [], [], [], []
    protection_events = []
    initial = D(HOLDING_RULES["initial_cash"])
    equity = initial
    curve = [(datetime.fromisoformat(dates[0]) - timedelta(days=1), initial)]
    exposures: list[float] = []
    uncertain = False
    first_unknown = None
    previous: dict[str, dict] = {}
    used: Counter = Counter()
    slippage = D(0)

    def coordinate_ratio(code: str, row: dict | None) -> Decimal | None:
        try:
            pre, last = number(row["preclose"]), number(previous[code]["close"])
            return pre / last if pre > 0 and last > 0 else None
        except (KeyError, TypeError, ValueError, ArithmeticError):
            return None

    def request(code: str, reason: str, day: str) -> None:
        holding = holdings[code]
        # A full liquidation survives every new signal; stop overrides partial profit.
        if (holding.pending is None or (holding.pending == "target2" and reason != "target2")
                or (reason == "stop" and holding.pending != "stop")):
            holding.pending = reason
            decisions.append({"date": day, "code": code, "exit": reason})

    def sell(code: str, day: str, rows: dict, *, intraday: bool = False) -> None:
        nonlocal slippage
        holding = holdings[code]
        reason = holding.pending
        total = account.quantity(code)
        desired = min(total, holding.half_remaining) if reason == "target2" else total
        row = rows.get(code)
        reference = None
        if intraday and row is not None:
            opened = number(row["open"])
            reference = min(opened, holding.stop) if reason == "stop" else max(
                opened, holding.target2 if reason == "target2" else holding.target3)
            price, failure = checked_intraday_sell(code, day, row, reference)
        else:
            price, failure = checked_open(code, day, "sell", row)
            if price is not None:
                reference = number(row["open"])
        if holding.coordinate_error:
            failure = holding.coordinate_error
        if code in delistings and day >= delistings[code]:
            failure = "delisted_hold_unvalued_claim"
        cap = max(0, prior_capacity(previous.get(code)) - used[code])
        qty = 0
        if not failure:
            if account.available(code) == 0:
                failure = "T1_or_bonus_listing_lock" if total else "pending_bonus_entitlement"
            elif cap == 0:
                failure = "prior_volume_limit"
            else:
                qty = sell_quantity(code, desired, account.available(code), total, cap)
                if not qty:
                    failure = "lot_or_prior_volume_limit"
                elif account.cash + qty * price < historical_fee(day, qty * price, "sell"):
                    failure, qty = "insufficient_cash_for_minimum_sale_fee", 0
        if qty:
            account.trade(code, "sell", qty, price)
            used[code] += qty
            slippage += (reference - price) * qty
            if reason == "target2":
                holding.half_remaining -= qty
                if buy_quantity(code, holding.half_remaining) == 0:
                    holding.half_done, holding.pending = True, None
            elif code not in account.active_cycles:
                holding.pending = None
        attempts.append({"date": day, "phase": "intraday" if intraday else "open",
                         "code": code, "side": "sell", "exit": reason, "desired": desired,
                         "filled": qty, "reason": failure, "reference": None if reference is None else str(reference),
                         "status": "rejected" if not qty else "filled" if qty == desired else "partial"})

    for day in (d for d in sessions if d <= end):
        rows = by_day.get(day, {})
        if day >= start:
            before_qty = {c: account.quantity(c) for c in holdings}
            account.begin_day(day)
            used.clear()
            for code, holding in holdings.items():
                holding.sessions += 1
                ratio = coordinate_ratio(code, rows.get(code))
                if (code, day) in action_dates:
                    if ratio is None:
                        holding.coordinate_error = "ex_date_price_coordinate_unknown"
                    else:
                        old_stop = holding.stop
                        holding.adjust_coordinates(ratio, before_qty[code], account.quantity(code))
                        adjustments.append({"date": day, "code": code, "ratio": str(ratio),
                                            "old_stop": str(old_stop), "stop": str(holding.stop),
                                            "quantity_before": before_qty[code], "quantity_after": account.quantity(code)})
                elif ratio is not None and abs(number(rows[code]["preclose"]) - number(previous[code]["close"])) > D("0.011"):
                    holding.coordinate_error = "unexplained_price_coordinate_change"
            open_unknown = bool(account.fractions) or any(
                h.coordinate_error or (account.quantity(c) and (c not in rows or
                    (c in delistings and day >= delistings[c]))) for c, h in holdings.items())
            # Opening retries precede entries. Intraday proceeds are never borrowed at the open.
            unfinished_retries = set()
            for code in sorted(holdings):
                holding = holdings[code]
                row = rows.get(code)
                if holding.pending == "target2" and row is not None:
                    try:
                        if number(row["open"]) <= holding.stop:
                            request(code, "stop", day)
                    except (ValueError, ArithmeticError):
                        pass
                if holding.pending:
                    sell(code, day, rows)
                    if holding.pending:
                        unfinished_retries.add(code)
            for intent in sorted(entries.get(day, []), key=lambda x: (x["confirmed_on"], x["code"])):
                code = intent["code"]
                row = rows.get(code)
                price, failure = checked_open(code, day, "buy", row)
                if code in account.active_cycles:
                    failure = "already_held_or_pending_entitlement"
                elif uncertain or open_unknown:
                    failure = "account_valuation_uncertain_no_new_risk"
                elif code in delistings and day >= delistings[code]:
                    failure = "delisted_no_entry"
                elif (code, day) in action_dates or coordinate_ratio(code, row) is None:
                    failure = "entry_price_coordinate_unknown"
                elif abs(number(row["preclose"]) - number(previous[code]["close"])) > D("0.011"):
                    failure = "entry_price_coordinate_changed"
                qty = 0
                if not failure:
                    check = entry_constraints(intent, day, float(price))
                    if not check["price_checks_passed"]:
                        failure = check["reason"]
                    else:
                        stop = number(intent["stop_reference"])
                        risk = price - stop
                        qty = buy_quantity(code, min(int(equity * D(HOLDING_RULES["risk_fraction"]) / risk),
                            int(equity * D(HOLDING_RULES["capital_fraction"]) / price), int(account.spendable / price),
                            max(0, prior_capacity(previous.get(code)) - used[code])))
                        while qty and qty * price + historical_fee(day, qty * price, "buy") > account.spendable:
                            qty = buy_quantity(code, qty - 100)
                        if qty:
                            account.trade(code, "buy", qty, price)
                            used[code] += qty
                            slippage += (price - number(row["open"])) * qty
                            half = buy_quantity(code, qty // 2)
                            holdings[code] = Holding(day, price, stop, price + 2 * risk, price + 3 * risk,
                                                     half, sessions=1, half_done=half == 0)
                        else:
                            failure = "risk_cash_lot_or_prior_volume_limit"
                attempts.append({"date": day, "phase": "open", "code": code, "side": "buy",
                                 "filled": qty, "reason": failure, "status": "filled" if qty else "rejected"})
            for code, holding in sorted(holdings.items()):
                prices = ohlc(rows.get(code))
                if not account.quantity(code) or prices is None or holding.coordinate_error:
                    continue
                _, high, low, _ = prices
                trigger = holding.trigger(low, high)
                if trigger:
                    request(code, trigger, day)
                if holding.pending and code not in unfinished_retries:
                    sell(code, day, rows, intraday=True)
                    if account.quantity(code) and holding.pending is None and high >= holding.target3:
                        request(code, "target3", day)
                        sell(code, day, rows, intraday=True)
            account.close_day()
            snapshot = account.valuation(rows, delistings)
            for code, holding in holdings.items():
                if holding.coordinate_error:
                    snapshot["unknown_claims"].append({"code": code, "status": holding.coordinate_error})
                    snapshot["net_assets"] = None
            snapshots.append(snapshot)
            if snapshot["net_assets"] is None:
                uncertain = True
                first_unknown = first_unknown or day
            if not uncertain:
                equity = number(snapshot["net_assets"])
                curve.append((datetime.fromisoformat(day), equity))
                exposures.append(float(number(snapshot["market_value"]) / equity) if equity > 0 else 0.)
            for code in list(holdings):
                if code not in account.active_cycles:
                    del holdings[code]
        # Closing trend decisions cannot execute until the next trading session.
        for code in frames:
            prices = ohlc(rows.get(code))
            ratio = coordinate_ratio(code, rows.get(code))
            if ((code, day) in action_dates or prices is None or ratio is None
                    or abs(number(rows[code]["preclose"]) - number(previous[code]["close"])) > D("0.011")):
                closes[code].clear()
            if prices is not None:
                closes[code].append(prices[3])
            if code in holdings:
                h = holdings[code]
                if h.sessions >= HOLDING_RULES["maximum_holding_sessions"]:
                    request(code, "time20", day)
                elif (len(closes[code]) == trend_sessions and prices is not None
                      and prices[3] < sum(closes[code]) / trend_sessions):
                    request(code, "ma60", day)
                if prices is not None and (protection := protect_at_close(h, prices[3])) is not None:
                    protection_events.append({"date": day, "code": code, "entered": h.entered,
                                              "effective_from": next_day.get(day), **protection})
        previous = rows
    fills = [j for j in account.journal if j["kind"] == "fill"]
    metrics = None
    if not uncertain:
        metrics = asdict(compute_metrics(curve, trade_pnls=account.completed_pnls(), fill_count=len(fills),
                            traded_notional=sum(float(j["notional"]) for j in fills),
                            exposures=exposures, risk_free=0.02))
        if not account.completed_pnls():
            metrics["win_rate"] = metrics["profit_loss_ratio"] = None
    return {"schema": "smc_historical_accounting_v1", "period": [start, end], "rules": HOLDING_RULES,
            "performance": metrics, "first_unknown_valuation_date": first_unknown,
            "final_account": snapshots[-1], "daily_accounts": snapshots, "journal": account.journal,
            "attempts": attempts, "exit_decisions": decisions, "coordinate_adjustments": adjustments,
            "pending_holdings": {c: asdict(h) for c, h in holdings.items()},
            "fees": sum(float(j["fee"]) for j in fills), "modeled_slippage": float(slippage),
            "completed_trade_pnls": account.completed_pnls(),
            "counts": {"sessions": len(dates), "symbols": len(frames), "entry_intents": sum(map(len, entries.values())),
                       "fills": len(fills), "round_trips": len(account.completed_pnls()),
                       "rejections": dict(Counter(a["reason"] for a in attempts if a["reason"])),
                       "events": dict(Counter(j["kind"] for j in account.journal))},
            "profit_protection_rule": PROTECTION_RULE, "profit_protection_events": protection_events,
            "historical_only": True, "llm_calls": 0, "live_orders": False,
            "tax_model": "20pct_cash_and_bonus_nominal_reserve_no_rebate_not_personal_FIFO_settlement"}
