"""Descriptive signal/entry attrition; no threshold tuning or counterfactual fills."""
from __future__ import annotations

from collections import Counter
from decimal import Decimal

from qtrade.backtest.smc_parameter_search import PERIODS
from qtrade.backtest.smc_trade_review import attribute_run
from qtrade.execution.historical_account import historical_fee, number
from qtrade.risk.research_rules import buy_quantity, checked_open
from qtrade.risk.smc_historical import prior_capacity
from qtrade.strategies.research_smc import RULES, entry_constraints
from qtrade.strategies.smc_holding import HOLDING_RULES

D = Decimal
WARMUPS = {"minimum_history_warmup", "daily_trend_warmup", "weekly_trend_warmup", "activity_warmup"}
COUNTERS = ("daily_destinations", "trend_first_failure", "trend_multiple_failures", "legacy_skip_reasons",
            "trend_components", "weekly_warmup_latest_reset", "warmup_only_latest_reset",
            "sweep_first_failure", "sweep_multiple_failures", "sweep_balance",
            "confirmation_first_failure", "confirmation_multiple_failures", "coverage")


class Funnel:
    """A bounded observer; one stock at a time, no stored daily price traces."""

    def __init__(self) -> None:
        self.periods = {p: {key: Counter() for key in COUNTERS} for p in PERIODS}
        self.last_reset = "initial_dataset_start"

    def observe(self, record: dict) -> None:
        day = record["date"]
        label = next((p for p, (a, b) in PERIODS.items() if a <= day <= b), None)
        if label is None:
            raise ValueError("Trace outside registered periods")
        out, phase = self.periods[label], record["phase"]
        if phase == "reset":
            self.last_reset = record["reason"]
            out["daily_destinations"]["reset:" + self.last_reset] += 1
            out["legacy_skip_reasons"][self.last_reset] += 1
        elif phase == "trend":
            reasons = record["reasons"]
            out["legacy_skip_reasons"].update(reasons)
            if record["pending"]:
                out["daily_destinations"]["pending_evaluation"] += 1
                return
            out["trend_multiple_failures"].update(reasons)
            if reasons:
                out["daily_destinations"]["screen_filtered"] += 1
                out["trend_first_failure"][reasons[0]] += 1
            if "weekly_trend_warmup" in reasons:
                out["weekly_warmup_latest_reset"][self.last_reset] += 1
            if reasons and set(reasons) <= WARMUPS:
                out["warmup_only_latest_reset"][self.last_reset] += 1
            t = record["trend"]
            components = {
                "minimum_120_observations": "minimum_history_warmup" not in reasons,
                "close_above_ma60": record["close"] > t["ma60"] if "ma60" in t else None,
                "ma60_rising": t["ma60"] > t["ma60_five_sessions_ago"] if "ma60" in t else None,
                "prior_week_above_ma20": t["prior_week_close"] > t["weekly_ma20"] if "weekly_ma20" in t else None,
                "prior_amount_100m": t["prior_amount_ma20_cny"] >= RULES["minimum_amount_cny"]
                    if "prior_amount_ma20_cny" in t else None,
            }
            for key, passed in components.items():
                out["trend_components"][key + (":unknown" if passed is None else ":pass" if passed else ":fail")] += 1
        elif phase == "sweep":
            failed = [k for k, passed in record["checks"].items() if not passed]
            out["daily_destinations"]["no_sweep" if failed else "sweep_formed"] += 1
            if failed:
                out["sweep_first_failure"][failed[0]] += 1
                out["sweep_multiple_failures"].update(failed)
                out["legacy_skip_reasons"]["no_sweep"] += 1
        else:
            raise ValueError("Unknown trace phase")

    def finish(self, scan: dict, rows: list[dict], sessions: list[str], delisted: str | None) -> dict:
        indexed = {r["session_date"]: r for r in rows}
        legacy: Counter = Counter()
        active = None
        events = scan["events"]
        for label, (start, end) in PERIODS.items():
            out = self.periods[label]
            days = [d for d in sessions if start <= d <= end]
            for day in days:
                if day in indexed:
                    out["coverage"]["present"] += 1
                else:
                    out["coverage"]["post_delisting_missing" if delisted and day >= delisted else "unexplained_missing"] += 1
            if sum(out["daily_destinations"].values()) != len(days):
                raise ValueError("Daily funnel does not partition the stock sessions")
            balance = out["sweep_balance"]
            balance["opening_pending"] = int(active is not None)
            for event in (e for e in events if start <= e["date"] <= end):
                kind = event["kind"]
                if kind == "sweep":
                    if active is not None:
                        raise ValueError("Overlapping sweeps")
                    active = event["date"]
                    balance["created"] += 1
                elif kind == "reset":
                    if event["cancelled_sweep"] != active:
                        raise ValueError("Reset/sweep identity mismatch")
                    if active is not None:
                        balance["cancelled_by_reset"] += 1
                        active = None
                else:
                    if event["sweep_date"] != active or kind not in {"expired", "invalidated", "confirmed", "confirmation_filtered"}:
                        raise ValueError("Unmatched sweep terminal event")
                    balance[kind] += 1
                    if kind == "confirmation_filtered":
                        out["confirmation_multiple_failures"].update(event["reasons"])
                        out["confirmation_first_failure"][event["reasons"][0]] += 1
                    active = None
            balance["closing_pending"] = int(active is not None)
            terminals = sum(balance[k] for k in ("cancelled_by_reset", "expired", "invalidated", "confirmed", "confirmation_filtered"))
            if (balance["opening_pending"] + balance["created"] != balance["closing_pending"] + terminals
                    or balance["created"] != out["daily_destinations"]["sweep_formed"]
                    or balance["confirmed"] != sum(start <= s["confirmed_on"] <= end for s in scan["signals"])):
                raise ValueError("Sweep funnel does not reconcile")
            legacy.update(out["legacy_skip_reasons"])
        if legacy != Counter(scan["skip_reason_counts"]):
            raise ValueError("Trace counters differ from original reasons")
        if active != (scan["pending_at_end"]["date"] if scan["pending_at_end"] else None):
            raise ValueError("Ending pending sweep mismatch")
        return {"code": scan["code"], "periods": {p: {k: dict(c) for k, c in out.items()} for p, out in self.periods.items()}}


def aggregate(records: list[dict]) -> dict:
    if not 1 <= len(records) <= 100 or len({r["code"] for r in records}) != len(records):
        raise ValueError("Invalid diagnostic universe")
    result = {}
    for period in PERIODS:
        result[period] = {}
        for key in COUNTERS:
            count: Counter = Counter()
            for record in records:
                count.update(record["periods"][period][key])
            result[period][key] = dict(count)
    result["all"] = {}
    for key in COUNTERS:
        count = Counter()
        for period in PERIODS:
            count.update(result[period][key])
        result["all"][key] = dict(count)
    result["all"]["sweep_balance"]["opening_pending"] = result["train"]["sweep_balance"].get("opening_pending", 0)
    result["all"]["sweep_balance"]["closing_pending"] = result["test"]["sweep_balance"].get("closing_pending", 0)
    return result


def sizing_details(code: str, price: Decimal, stop: Decimal, equity: Decimal,
                   spendable: Decimal, remaining_capacity: int, day: str) -> dict:
    """Explain original quantity formula, including legal lot and fee rounding."""
    if price <= stop or stop <= 0 or equity <= 0 or spendable < 0 or remaining_capacity < 0:
        raise ValueError("Invalid sizing audit context")
    caps = {"risk_budget": int(equity * D(HOLDING_RULES["risk_fraction"]) / (price - stop)),
            "capital_budget": int(equity * D(HOLDING_RULES["capital_fraction"]) / price),
            "cash": int(spendable / price), "prior_volume": remaining_capacity}
    qty = buy_quantity(code, min(caps.values()))
    before_fees = qty
    while qty and qty * price + historical_fee(day, qty * price, "buy") > spendable:
        qty = buy_quantity(code, qty - 100)
    return {"share_caps": caps, "binding_caps": [k for k, v in caps.items() if v == min(caps.values())],
            "individually_below_legal_lot": [k for k, v in caps.items() if buy_quantity(code, v) == 0],
            "quantity_before_fee_check": before_fees, "quantity_after_fee_check": qty,
            "equity_before_open": float(equity), "cash_before_attempt": float(spendable),
            "price": float(price), "stop": float(stop)}


def execution_funnel(saved: dict, sessions: list[str], by_day: dict, benchmark: dict) -> dict:
    """Inspect existing attempts only; action/unknown accounts fail closed, not misattributed."""
    result, intents = saved["accounting"], saved["intents"]
    if [a["date"] for a in result["attempts"]] != sorted(a["date"] for a in result["attempts"]):
        raise ValueError("Unordered execution attempts")
    # Reconciles every fill/cash/position/NAV; explicitly rejects non-fill action journals.
    audit = attribute_run(result, [{"signals": intents}], by_day, benchmark)
    start, end = result["period"]
    signal_map = {(s["code"], s["earliest_entry_session"]): s for s in intents}
    if len(signal_map) != len(intents):
        raise ValueError("Duplicate intent entry key")
    snapshots = {s["date"]: s for s in result["daily_accounts"]}
    cash = number(result["performance"]["initial_equity"])
    initial = cash
    fills = iter(result["journal"])
    seen, used, records = set(), Counter(), []
    last_day = None
    for attempt in result["attempts"]:
        day, code = attempt["date"], attempt["code"]
        if day != last_day:
            used.clear()
            last_day = day
        if attempt["side"] == "buy":
            key = code, day
            if key in seen or key not in signal_map:
                raise ValueError("Orphan/duplicate buy attempt")
            seen.add(key)
            signal = signal_map[key]
            previous_day = sessions[sessions.index(day) - 1]
            equity = number(snapshots[previous_day]["net_assets"]) if previous_day in snapshots else initial
            price, failure = checked_open(code, day, "buy", by_day.get(day, {}).get(code))
            row = {"code": code, "confirmed_on": signal["confirmed_on"], "entry_date": day,
                   "status": attempt["status"], "reason": attempt["reason"], "filled": attempt["filled"]}
            if price is not None and failure is None:
                check = entry_constraints(signal, day, float(price))
                row.update(price_check=check, stop_fraction=float(1 - number(signal["stop_reference"]) / price))
                if attempt["reason"] == "stop_distance_too_wide" and check["reason"] != attempt["reason"]:
                    raise ValueError("Stop-distance rejection not reproduced")
                if (attempt["reason"] == "risk_cash_lot_or_prior_volume_limit" or attempt["filled"]):
                    detail = sizing_details(code, price, number(signal["stop_reference"]), equity, cash,
                        max(0, prior_capacity(by_day.get(previous_day, {}).get(code)) - used[code]), day)
                    if detail["quantity_after_fee_check"] != attempt["filled"]:
                        raise ValueError("Entry sizing not reproduced")
                    row["sizing"] = detail
            records.append(row)
        if attempt["filled"]:
            fill = next(fills)
            used[code] += fill["quantity"]
            cash += (-number(fill["notional"]) if fill["side"] == "buy" else number(fill["notional"])) - number(fill["fee"])
    for key, signal in signal_map.items():
        if key not in seen:
            if key[1] is not None and key[1] <= end:
                raise ValueError("Signal with no attempt inside period")
            records.append({"code": key[0], "confirmed_on": signal["confirmed_on"], "entry_date": key[1],
                            "status": "period_boundary", "reason": "no_next_session_inside_period", "filled": 0})
    if len(records) != len(intents):
        raise ValueError("Signal/entry funnel mismatch")
    sells = [a for a in result["attempts"] if a["side"] == "sell"]
    return {"period": [start, end], "signals": len(intents),
            "entry_status": dict(Counter(r["status"] for r in records)),
            "buy_rejections": dict(Counter(r["reason"] for r in records if r["status"] == "rejected")),
            "sell_attempts": len(sells), "sell_status": dict(Counter(a["status"] for a in sells)),
            "sell_failures": dict(Counter(a["reason"] for a in sells if a["reason"])),
            "completed_trades": result["counts"]["round_trips"],
            "open_positions": len(result["final_account"]["positions"]),
            "entry_records": records, "account_reconciled_days": audit["daily_accounts_reconciled"],
            "account_backtests": 0, "new_orders": 0}
