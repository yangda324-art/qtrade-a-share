"""Frozen daily-exit ledger with one recent-return check for new monthly entries."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime, timedelta
from decimal import Decimal as D

import pandas as pd

from qtrade.backtest.metrics import compute_metrics
from qtrade.backtest.momentum_accounting import reconcile_momentum
from qtrade.execution.historical_account import CorporateAction, number
from qtrade.execution.historical_costs import CostScenarioAccount, scenario_fee
from qtrade.risk.research_momentum import scenario_open
from qtrade.risk.research_rules import buy_quantity, sell_quantity
from qtrade.strategies.research_monthly_momentum import (
    RULES as BASE_RULES,
)
from qtrade.strategies.research_monthly_momentum import (
    MonthlyMomentumHistory,
    month_end_sessions,
    select_monthly,
)
from qtrade.strategies.research_monthly_recent import check_recent_entry

RULES = BASE_RULES | {"exit": "not_in_daily_top_five", "exit_review_frequency": "each_session_close",
                     "new_entry_recent_sessions": 21, "new_entry_recent_return_strictly_above": 0.}

reconcile_recent_entry = reconcile_momentum


def run_monthly_recent_entry(frames: dict[str, pd.DataFrame], events: list[dict], delistings: dict[str, str],
                 sessions: list[str], *, start: str, end: str, cost_multiplier: int = 1,
                 check_budget: Callable[[], None] | None = None) -> dict:
    """Original top five, recent 21-session return > 0 for new entries, no substitutes."""
    if (not "2020-01-02" <= start <= end <= "2024-12-31" or not 1 <= len(frames) <= 100
            or sessions != sorted(set(sessions)) or len(sessions) > 1500
            or start not in sessions or end not in sessions
            or sum(len(f) for f in frames.values()) > 150000 or any(len(f) > 1500 for f in frames.values())):
        raise ValueError("Invalid historical period/calendar/row budget")
    by_day: dict[str, dict] = {}
    for code, frame in frames.items():
        if (frame.session_date.duplicated().any() or not frame.session_date.is_monotonic_increasing
                or set(frame.vendor_code) != {code} or set(frame.adjustflag) != {"3"}
                or not set(frame.session_date) <= set(sessions)):
            raise ValueError("Invalid frame identity/order/adjustment")
        for row in frame[frame.session_date <= end].to_dict("records"):
            by_day.setdefault(row["session_date"], {})[code] = row
    actions = [CorporateAction.from_event(e) for e in events if e["record_date"] <= end]
    if any(a.code not in frames for a in actions):
        raise ValueError("Action outside cohort")
    action_map = {(e["code"], e["ex_date"]): e for e in events if e["ex_date"] <= end}
    account = CostScenarioAccount(D(RULES["initial_cash"]), actions, cost_multiplier)
    histories = {code: MonthlyMomentumHistory(code) for code in frames}
    month_ends = month_end_sessions(sessions)
    snapshots, decisions, attempts = [], [], []
    month_reviews: list[dict] = []
    daily_reviews: list[dict] = []
    entry_checks: list[dict] = []
    skips: Counter = Counter()
    pending: dict[str, dict] = {}
    plans: list[dict] = []
    coordinate_errors: dict[str, str] = {}
    previous_rows: dict[str, dict] = {}
    first_unknown = None
    slippage = D(0)
    curve = [(datetime.fromisoformat(start) - timedelta(days=1), D(RULES["initial_cash"]))]
    exposures = []

    def previous_volume(code: str) -> int:
        try:
            row = previous_rows[code]
            if row["vendor_trade_status"] != "1" or row["observed_activity_blocked"]:
                return 0
            return max(0, int(number(row["volume"]) * D(str(RULES["prior_volume_fraction"]))))
        except (KeyError, ValueError, ArithmeticError):
            return 0

    for day in (d for d in sessions if d <= end):
        if check_budget:
            check_budget()
        rows = by_day.get(day, {})
        if day >= start:
            account.begin_day(day)
            # Detect an unreviewed coordinate break before increasing risk.
            for code in account.active_cycles:
                row, before = rows.get(code), previous_rows.get(code)
                if row and before and (code, day) not in action_map:
                    try:
                        if abs(number(row["preclose"]) - number(before["close"])) > D(".011"):
                            coordinate_errors[code] = "unexplained_reference_change"
                    except (ValueError, ArithmeticError):
                        coordinate_errors[code] = "invalid_price_coordinate"
            for code, intent in list(pending.items()):
                if code not in account.active_cycles:
                    del pending[code]
                    continue
                total = account.quantity(code)
                if not total:
                    continue  # Unlisted bonus rights still occupy a slot.
                price, reason = scenario_open(code, day, "sell", rows.get(code), cost_multiplier)
                if code in delistings and day >= delistings[code]:
                    reason = "delisted_recovery_unknown"
                reason = reason or coordinate_errors.get(code)
                filled = 0
                if reason is None:
                    qty = sell_quantity(code, total, account.available(code), total, previous_volume(code))
                    if not qty:
                        reason = "T1_listing_or_prior_volume_limit"
                    elif account.cash + qty * price < scenario_fee(day, qty * price, "sell", cost_multiplier):
                        reason = "insufficient_cash_for_sale_fee"
                    else:
                        account.trade(code, "sell", qty, price)
                        filled = qty
                        slippage += (number(rows[code]["open"]) - price) * qty
                attempts.append({"date": day, "code": code, "side": "sell", "signal_date": intent["date"],
                                 "filled": filled, "reason": reason, "remaining": account.quantity(code)})
                if code not in account.active_cycles:
                    del pending[code]
            # Open-only marks: never use this session's close/high/low for sizing.
            open_rows = {c: r | {"close": r["open"]} for c, r in rows.items()}
            for intent in plans:
                code = intent["code"]
                price, reason = scenario_open(code, day, "buy", rows.get(code), cost_multiplier)
                mark = account.valuation(open_rows, delistings)
                if code in delistings and day >= delistings[code]:
                    reason = "delisted_new_buy_blocked"
                elif code in account.active_cycles or code in pending:
                    reason = "already_held_or_pending_entitlement"
                elif len(account.active_cycles) >= RULES["max_positions"]:
                    reason = "maximum_positions"
                elif first_unknown or coordinate_errors or mark["net_assets"] is None:
                    reason = "unknown_account_no_new_risk"
                row, before = rows.get(code), previous_rows.get(code)
                if row and before and (code, day) not in action_map:
                    try:
                        if abs(number(row["preclose"]) - number(before["close"])) > D(".011"):
                            reason = "entry_price_coordinate_unknown"
                    except (ValueError, ArithmeticError):
                        reason = "entry_price_coordinate_unknown"
                # A signal spanning an ex-date is not repriced into a new entry.
                if (code, day) in action_map:
                    reason = "entry_ex_date_expired"
                filled = 0
                if reason is None:
                    nav = number(mark["net_assets"])
                    budget = max(D(0), min(number(intent["budget"]), nav * D(".15"),
                                           nav * D(".75") - number(mark["market_value"]), account.spendable))
                    qty = buy_quantity(code, min(int(budget / price), previous_volume(code)))
                    while qty and qty * price + scenario_fee(day, qty * price, "buy", cost_multiplier) > budget:
                        qty = buy_quantity(code, qty - 100)
                    if not qty:
                        reason = "cash_weight_lot_or_prior_volume_limit"
                    else:
                        account.trade(code, "buy", qty, price)
                        filled = qty
                        slippage += (price - number(row["open"])) * qty
                attempts.append({"date": day, "code": code, "side": "buy", "signal_date": intent["date"],
                                 "score": intent["score"], "filled": filled, "reason": reason})
            plans = []
        state = {code: histories[code].update(day, rows.get(code), action_map.get((code, day)))
                 for code in sorted(frames)}
        skips.update(s["reason"] for s in state.values() if s["reason"])
        if day >= start:
            for code in account.active_cycles:
                if state[code]["coordinate_unknown"]:
                    coordinate_errors[code] = state[code]["reason"]
            selected = select_monthly(state, day, delistings)
            selected_codes = {code for code, _ in selected}
            for code in account.active_cycles:
                if code not in selected_codes and code not in pending:
                    pending[code] = {"date": day, "reason": "not_in_daily_top_five"}
            review = {"date": day, "selected": selected,
                      "eligible_count": sum(s["eligible"] and (c not in delistings or day < delistings[c])
                                            for c, s in state.items()),
                      "unavailable": dict(Counter(s["reason"] for s in state.values() if s["reason"])),
                      "scores": {c: s["score"] for c, s in state.items()}, "pending_exits": sorted(pending)}
            daily_reviews.append(review)
            if day in month_ends:
                month_reviews.append(review)
            account.close_day()
            snapshot = account.valuation(rows, delistings)
            if coordinate_errors:
                snapshot["unknown_claims"].extend({"code": c, "status": reason}
                                                  for c, reason in sorted(coordinate_errors.items()))
                snapshot["net_assets"] = None
            snapshots.append(snapshot)
            if snapshot["net_assets"] is None:
                first_unknown = first_unknown or day
            if first_unknown is None:
                nav = number(snapshot["net_assets"])
                curve.append((datetime.fromisoformat(day), nav))
                exposures.append(snapshot["market_value"] / float(nav) if nav > 0 else 0.)
                if day in month_ends and nav > 0:
                    plans = [{"code": code, "score": score, "date": day, "budget": str(nav * D(".15"))}
                             for code, score in selected
                             if code not in account.active_cycles and code not in pending]
                    admitted = []
                    for intent in plans:
                        check = check_recent_entry(histories[intent["code"]])
                        entry_checks.append({"date": day, "code": intent["code"], **check})
                        if check["allowed"]:
                            admitted.append(intent)
                    plans = admitted
            decisions.append({"date": day, "entries": plans, "pending_exits": {c: dict(v) for c, v in pending.items()}})
        previous_rows = rows
    fills = [j for j in account.journal if j["kind"] == "fill"]
    pnls = account.completed_pnls()
    metrics = None
    if first_unknown is None:
        metrics = asdict(compute_metrics(curve, trade_pnls=pnls, fill_count=len(fills),
                                        traded_notional=sum(float(j["notional"]) for j in fills),
                                        exposures=exposures, risk_free=.02))
        if not pnls:
            metrics["win_rate"] = metrics["profit_loss_ratio"] = None
    calendar_indices = {d: i for i, d in enumerate(sessions)}
    completed = [dict(c, holding_sessions=calendar_indices[c["closed"]] - calendar_indices[c["opened"]] + 1)
                 for c in account.cycles if c["closed"]]
    return {"schema": "monthly_recent_entry_accounting_v1", "period": [start, end], "rules": RULES,
            "cost_multiplier": cost_multiplier, "performance": metrics,
            "first_unknown_valuation_date": first_unknown, "daily_accounts": snapshots,
            "final_account": snapshots[-1], "journal": account.journal, "decisions": decisions,
            "attempts": attempts, "pending_exits": pending, "completed_trade_pnls": pnls,
            "month_reviews": month_reviews, "daily_reviews": daily_reviews, "entry_checks": entry_checks,
            "completed_cycles": completed, "open_cycles": len(account.active_cycles),
            "fees": sum(float(j["fee"]) for j in fills), "modeled_slippage": float(slippage),
            "counts": {"symbols": len(frames), "sessions": len(snapshots), "fills": len(fills),
                       "buy_fills": sum(j["side"] == "buy" for j in fills), "round_trips": len(pnls),
                       "rejections": dict(Counter(a["reason"] for a in attempts if a["reason"])),
                       "signal_skip_counts_including_warmup": dict(skips),
                       "entry_filter_checks": len(entry_checks),
                       "entry_filter_allowed": sum(c["allowed"] for c in entry_checks),
                       "entry_filter_skips": dict(Counter(c["reason"] for c in entry_checks if not c["allowed"]))},
            "tax_model": "original_20pct_reserve_not_doubled_in_stress",
            "historical_only": True, "live_orders": False, "llm_calls": 0}
