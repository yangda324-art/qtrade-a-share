"""Small fixed-cohort historical simulation with an auditable corporate-action ledger."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict
from datetime import datetime, timedelta
from decimal import Decimal

import pandas as pd

from qtrade.backtest.exit_retry import ExitRetryBook
from qtrade.backtest.metrics import compute_metrics
from qtrade.execution.historical_account import (
    CorporateAction,
    HistoricalAccount,
    historical_fee,
    number,
)
from qtrade.risk.research_rules import buy_quantity, checked_open, sell_quantity
from qtrade.strategies.research_reversal import reversal_ranking


def run_cohort(frames: dict[str, pd.DataFrame], events: list[dict], delistings: dict[str, str],
               *, start: str, end: str, retry_unselected_exits: bool = False) -> dict:
    """Fixed strategy; optional historical exit-retry experiment, disabled by default."""
    if type(retry_unselected_exits) is not bool:
        raise ValueError("exit-retry switch must be boolean")
    if not "2020-01-01" <= start <= end <= "2024-12-31" or not 1 <= len(frames) <= 100:
        raise ValueError("unsupported period or symbol budget")
    if sum(len(f) for f in frames.values()) > 150000 or any(len(f) > 1500 for f in frames.values()):
        raise ValueError("row budget exceeded")
    actions = [CorporateAction.from_event(e) for e in events]
    account = HistoricalAccount(Decimal(100000), actions)
    action_map = {(e["code"], e["ex_date"]): e for e in events}
    # Keep only this period and six warm-up sessions per symbol, not a tick-sized store.
    by_day: dict[str, dict[str, dict]] = {}
    for code, frame in frames.items():
        if (frame.session_date.duplicated().any() or not frame.session_date.is_monotonic_increasing
                or set(frame.vendor_code) != {code} or set(frame.adjustflag) != {"3"}):
            raise ValueError("invalid historical frame")
        selected = pd.concat([frame[frame.session_date < start].tail(6),
                              frame[(frame.session_date >= start) & (frame.session_date <= end)]])
        for row in selected.to_dict("records"):
            by_day.setdefault(row["session_date"], {})[code] = row
    sessions = sorted(day for day in by_day if start <= day <= end)
    if not sessions:
        raise ValueError("no historical sessions")
    history: deque = deque(maxlen=6)
    warmup_days = sorted(day for day in by_day if day < start)[-6:]
    for day in warmup_days:
        history.append(by_day[day])
    plans, snapshots, decisions, rejections = None, [], [], []
    retry = ExitRetryBook() if retry_unselected_exits else None
    initial = (datetime.fromisoformat(sessions[0]) - timedelta(days=1), Decimal(100000))
    curve, exposures = [initial], []
    uncertain = False
    first_unknown = None
    for index, day in enumerate(sessions):
        rows = by_day[day]
        previous_rows = history[-1] if history else {}
        account.begin_day(day)
        open_unknown = bool(account.fractions) or any(
            account.quantity(code) and (code not in rows or (code in delistings and day >= delistings[code]))
            for code in account.lots)
        if retry is not None and plans is not None:
            retry.update_plan(day, decisions[-1]["date"], {code for code, _ in plans}, account)
        due_exits = retry.due_codes(day, account, delistings) if retry is not None else set()
        if plans is not None or due_exits:
            scheduled = plans is not None
            budgets = dict(plans) if scheduled else {}
            targets = {}
            target_codes = set(budgets) | set(account.lots) if scheduled else due_exits
            for code in target_codes:
                row = rows.get(code)
                try:
                    price = number(row["open"]) if row else Decimal(0)
                    targets[code] = buy_quantity(code, int(budgets.get(code, 0) / price)) if price > 0 else account.quantity(code)
                except (ValueError, ArithmeticError):
                    targets[code] = account.quantity(code)
            # An outstanding liquidation is a zero-quantity target, including
            # invalid opens; the shared execution gates below still prohibit fills.
            targets.update({code: 0 for code in due_exits})
            if retry is not None:
                for code, intent in retry.pending.items():
                    if intent["status"] == "delisted_unvalued":
                        targets.pop(code, None)
            # Sell first. Unknown recovery is never converted into a synthetic fill.
            for side in ("sell", "buy"):
                ordering = sorted(targets) if side == "sell" else list(budgets)
                for code in ordering:
                    total = account.quantity(code)
                    desired = total - targets[code] if side == "sell" else targets[code] - total
                    if desired <= 0:
                        continue
                    filled = 0
                    reason = None
                    if code in delistings and day >= delistings[code]:
                        reason = "delisted_hold_unvalued_claim"
                    price, gate = checked_open(code, day, side, rows.get(code))
                    reason = reason or gate
                    if side == "buy" and (uncertain or open_unknown):
                        reason = "account_valuation_uncertain_no_new_risk"
                    previous = previous_rows.get(code)
                    try:
                        cap = max(0, int(number(previous["volume"]) * Decimal("0.01"))) if previous else 0
                    except (ValueError, ArithmeticError):
                        cap = 0
                    if reason is None:
                        if side == "sell":
                            qty = sell_quantity(code, desired, account.available(code), total, cap)
                        else:
                            within_budget = max(0, int(budgets[code] / price) - total)
                            qty = buy_quantity(code, min(desired, cap, within_budget, int(account.spendable / price)))
                            while qty and qty * price + historical_fee(day, qty * price, side) > account.spendable:
                                qty = buy_quantity(code, qty - 100)
                        if qty == 0:
                            reason = "cash_lot_T1_listing_or_prior_volume_limit"
                        elif side == "sell" and account.cash + qty * price < historical_fee(day, qty * price, side):
                            reason = "insufficient_cash_for_minimum_sale_fee"
                        else:
                            account.trade(code, side, qty, price)
                            filled = qty
                    if reason:
                        rejections.append({"date": day, "code": code, "side": side, "reason": reason})
                    if side == "sell" and code in due_exits:
                        retry.record_attempt(day, code, desired, filled, reason, account)
            plans = None
        account.close_day()
        snapshot = account.valuation(rows, delistings)
        snapshots.append(snapshot)
        if snapshot["net_assets"] is None:
            uncertain = True
            first_unknown = first_unknown or day
        if not uncertain:
            curve.append((datetime.fromisoformat(day), number(snapshot["net_assets"])))
            exposures.append(snapshot["market_value"] / snapshot["net_assets"] if snapshot["net_assets"] > 0 else 0.)
        history.append(rows)
        if len(history) == 6 and index % 5 == 0:
            ranking = reversal_ranking(list(history), action_map)
            if not uncertain and snapshot["net_assets"] > 0:
                budget = number(snapshot["net_assets"]) * Decimal("0.18")
                plans = [(code, budget) for code, _ in ranking[:5]]
                decisions.append({"date": day, "selected": [c for c, _ in plans],
                                  "scores": ranking[:5], "per_name_budget": str(budget),
                                  "execution": "next_session_open_reference"})
    fills = [j for j in account.journal if j["kind"] == "fill"]
    # Do not erase unpriced periods with dropna, forward-fill, or zero-value exits.
    complete = first_unknown is None
    metrics = None
    if complete:
        metrics = asdict(compute_metrics(curve, trade_pnls=account.completed_pnls(), fill_count=len(fills),
                                        traded_notional=sum(float(j["notional"]) for j in fills),
                                        exposures=exposures, risk_free=0.02))
        if not account.completed_pnls():
            metrics["win_rate"] = None
            metrics["profit_loss_ratio"] = None
    result = {"schema": "cohort_accounting_backtest_v1", "period": [start, end],
            "status": "completed_historical_simulation" if complete else "completed_with_unvalued_claims",
            "performance": metrics, "first_unknown_valuation_date": first_unknown,
            "final_account": snapshots[-1], "daily_accounts": snapshots,
            "decisions": decisions, "journal": account.journal, "rejections": rejections,
            "counts": {"sessions": len(sessions), "symbols": len(frames), "fills": len(fills),
                       "round_trips": len(account.completed_pnls()),
                       "events": dict(Counter(j["kind"] for j in account.journal)),
                       "rejections": dict(Counter(r["reason"] for r in rejections))},
            "fees": sum(float(j["fee"]) for j in fills),
            "completed_trade_pnls": account.completed_pnls(),
            "unsettled_dividend_claims": [
                {"event_id": key, "quantity": c["quantity"], "cash": str(c["cash"]),
                 "pay_date": c["action"].cash_pay_date}
                for key, c in account.claims.items() if c["cash"] and not c["paid"]],
            "tax_model": "20pct_cash_and_bonus_nominal_reserve_no_rebate_not_personal_FIFO_settlement",
            "capitalization_tax_assumption": "share_premium_exempt_not_individually_verified",
            "dividend_cash_timing": "end_of_payment_date_available_next_session",
            "historical_only": True, "live_orders": False, "llm_calls": 0}
    if retry is not None:
        result.update(exit_retry_policy="retry_unselected_exit_next_session",
                      exit_retry_events=retry.events, pending_exits=retry.snapshot(account))
    return result
