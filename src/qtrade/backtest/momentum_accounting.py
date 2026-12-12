"""One fixed historical momentum portfolio; separate from production strategies."""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime, timedelta
from decimal import Decimal as D

import pandas as pd

from qtrade.backtest.metrics import compute_metrics
from qtrade.execution.historical_account import CorporateAction, number
from qtrade.execution.historical_costs import CostScenarioAccount, scenario_fee
from qtrade.risk.research_momentum import scenario_open
from qtrade.risk.research_rules import buy_quantity, sell_quantity
from qtrade.strategies.research_momentum import RULES, MomentumHistory

GATES = {"net_return_above": 0., "max_drawdown_absolute": .15, "minimum_completed_trades": 20,
         "stress_net_return_above": 0., "unknown_valuation_disqualifies": True}


def reconcile_momentum(result: dict, events: list[dict], frames: dict[str, pd.DataFrame],
                       delistings: dict[str, str]) -> dict:
    """Replay already chosen fills, not another strategy evaluation."""
    account = CostScenarioAccount(D(RULES["initial_cash"]),
                                  [CorporateAction.from_event(e) for e in events
                                   if e["record_date"] <= result["period"][1]], result["cost_multiplier"])
    by_day, fills = {}, {}
    for code, frame in frames.items():
        for row in frame[frame.session_date.between(*result["period"])].to_dict("records"):
            by_day.setdefault(row["session_date"], {})[code] = row
    for entry in result["journal"]:
        if entry["kind"] == "fill":
            fills.setdefault(entry["date"], []).append(entry)
    for snapshot in result["daily_accounts"]:
        day = snapshot["date"]
        account.begin_day(day)
        for fill in fills.get(day, []):
            account.trade(fill["code"], fill["side"], fill["quantity"], number(fill["price"]))
        account.close_day()
        actual = account.valuation(by_day.get(day, {}), delistings)
        for field in ("cash", "spendable", "receivables", "tax_reserve", "market_value", "known_net_assets",
                      "positions", "indicative_halted_marks"):
            if actual[field] != snapshot[field]:
                raise ValueError(f"Momentum ledger replay mismatch: {day} {field}")
        extra = [u for u in snapshot["unknown_claims"] if u not in actual["unknown_claims"]]
        if (any(u not in snapshot["unknown_claims"] for u in actual["unknown_claims"])
                or any(u["status"] not in {"unexplained_reference_change", "invalid_price_coordinate"} for u in extra)
                or snapshot["net_assets"] != (None if extra else actual["net_assets"])):
            raise ValueError("Momentum unknown valuation mismatch")
    if (account.journal != result["journal"] or account.completed_pnls() != result["completed_trade_pnls"]
            or result["final_account"] != result["daily_accounts"][-1]):
        raise ValueError("Momentum journal/final/closed PnL mismatch")
    return {"sessions_reconciled": len(result["daily_accounts"]), "journal_exact": True,
            "closed_pnls_exact": True, "strategy_backtests_consumed": 0}


def acceptance(result: dict, *, stress: bool = False) -> dict:
    p = result["performance"]
    known = (result["first_unknown_valuation_date"] is None and p is not None
             and all(isinstance(p.get(k), (int, float)) and math.isfinite(p[k])
                     for k in ("total_return", "max_drawdown")))
    checks = {"known_valuation": known,
              "positive_net_return": known and p["total_return"] > 1e-12}
    if not stress:
        checks.update(drawdown_within_15pct=known and abs(p["max_drawdown"]) <= .15 + 1e-12,
                      completed_trades_at_least_20=result["counts"]["round_trips"] >= 20)
    return {"passed": all(checks.values()), "checks": checks,
            "failed": [k for k, passed in checks.items() if not passed]}


def run_momentum(frames: dict[str, pd.DataFrame], events: list[dict], delistings: dict[str, str],
                 sessions: list[str], *, start: str, end: str, cost_multiplier: int = 1,
                 check_budget: Callable[[], None] | None = None) -> dict:
    """Daily close intents, next-open fills, persistent failed exits, no pyramiding."""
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
    histories = {code: MomentumHistory(code) for code in frames}
    snapshots, decisions, attempts = [], [], []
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
            entry_checks.extend({"date": day, "code": code, "score": s["score"],
                                 "signal_value": s["signal_value"], "ma20": s["ma20"],
                                 "blocked": s["entry_ma20_blocked"], "buy": s["buy"], "exit": s["exit"]}
                                for code, s in state.items() if s["base_buy"])
            for code in account.active_cycles:
                if state[code]["coordinate_unknown"]:
                    coordinate_errors[code] = state[code]["reason"]
                if state[code]["exit"] and code not in pending:
                    pending[code] = {"date": day, "reason": "close_below_total_return_MA20"}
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
                ranked = sorted(((code, s["score"]) for code, s in state.items()
                                 if s["buy"] and code not in account.active_cycles and code not in pending),
                                key=lambda pair: (-pair[1], pair[0]))
                # Keep the full prior-close rank; fill failures may leave room for the next name.
                plans = [{"code": code, "score": score, "date": day, "budget": str(nav * D(".15"))}
                         for code, score in ranked] if nav > 0 else []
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
    return {"schema": "fixed_momentum_accounting_v1", "period": [start, end], "rules": RULES,
            "cost_multiplier": cost_multiplier, "performance": metrics,
            "first_unknown_valuation_date": first_unknown, "daily_accounts": snapshots,
            "final_account": snapshots[-1], "journal": account.journal, "decisions": decisions,
            "attempts": attempts, "pending_exits": pending, "completed_trade_pnls": pnls,
            "entry_guard_audit": entry_checks,
            "completed_cycles": completed, "open_cycles": len(account.active_cycles),
            "fees": sum(float(j["fee"]) for j in fills), "modeled_slippage": float(slippage),
            "counts": {"symbols": len(frames), "sessions": len(snapshots), "fills": len(fills),
                       "buy_fills": sum(j["side"] == "buy" for j in fills), "round_trips": len(pnls),
                       "rejections": dict(Counter(a["reason"] for a in attempts if a["reason"])),
                       "signal_skip_counts_including_warmup": dict(skips)},
            "tax_model": "original_20pct_reserve_not_doubled_in_stress",
            "historical_only": True, "live_orders": False, "llm_calls": 0}
