"""Read-only accounting reconciliation and precommitted V3 adoption decision."""
from __future__ import annotations

import math
from collections import defaultdict
from statistics import fmean

from qtrade.backtest.smc_parameter_search import PERIODS
from qtrade.execution.historical_account import CorporateAction, HistoricalAccount, number

ADOPTION_RULES = {
    "evaluation_periods": ["validation", "test"],
    "positive_net_return_each": True,
    "strictly_higher_net_return_than_v2_each": True,
    "absolute_drawdown_no_worse_than_v2_each": True,
    "completed_trades_each_min": 5,
    "completed_trades_combined_min": 20,
    "unknown_valuation_disqualifies": True,
    "numerical_tolerance": 1e-12,
    "promotion_scope": "research_candidate_only_no_production_switch",
}


def reconcile_cycles(result: dict, events: list[dict], days: list[str], by_day: dict,
                     delistings: dict) -> dict:
    """Replay frozen fills through the SAME ledger; no signal/exit/price decisions.

    Corporate actions remain in the ledger, including bonus listing and unresolved
    claims. Strategy-coordinate uncertainty may add to, never remove, ledger unknowns.
    """
    account = HistoricalAccount(number(result["rules"]["initial_cash"]),
                                [CorporateAction.from_event(e) for e in events])
    indices = {d: i for i, d in enumerate(days)}
    by_date = defaultdict(list)
    for entry in result["journal"]:
        by_date[entry["date"]].append(entry)
    expected_days = [d for d in days if result["period"][0] <= d <= result["period"][1]]
    if [s["date"] for s in result["daily_accounts"]] != expected_days:
        raise ValueError("Account snapshot calendar mismatch")
    for snapshot in result["daily_accounts"]:
        day = snapshot["date"]
        account.begin_day(day)
        for entry in by_date[day]:
            if entry["kind"] == "fill":
                account.trade(entry["code"], entry["side"], entry["quantity"], number(entry["price"]))
        account.close_day()
        actual = account.valuation(by_day.get(day, {}), delistings)
        for field in ("cash", "spendable", "receivables", "tax_reserve", "market_value", "known_net_assets",
                      "positions", "indicative_halted_marks"):
            if actual[field] != snapshot[field]:
                raise ValueError(f"Account replay mismatch: {day} {field}")
        extra = [u for u in snapshot["unknown_claims"] if u not in actual["unknown_claims"]]
        if (any(u not in snapshot["unknown_claims"] for u in actual["unknown_claims"])
                or any(u.get("status") not in {"ex_date_price_coordinate_unknown", "unexplained_price_coordinate_change"}
                       for u in extra)
                or snapshot["net_assets"] != (None if extra else actual["net_assets"])):
            raise ValueError("Account unknown valuation mismatch")
    if account.journal != result["journal"] or account.completed_pnls() != result["completed_trade_pnls"]:
        raise ValueError("Ledger journal/closed PnL mismatch")
    if result["final_account"] != result["daily_accounts"][-1]:
        raise ValueError("Final account differs from last snapshot")
    closed = [c for c in account.cycles if c["closed"]]
    if len(closed) != result["counts"]["round_trips"]:
        raise ValueError("Closed-cycle count mismatch")
    durations = [indices[c["closed"]] - indices[c["opened"]] + 1 for c in closed]
    return {"reconciled_sessions": len(expected_days), "completed_cycles": len(closed),
            "open_cycles": len(account.active_cycles),
            "mean_completed_holding_sessions": fmean(durations) if durations else None,
            "holding_definition": "inclusive_exchange_sessions_entry_through_final_sale_excludes_open_cycles",
            "completed_cycles_detail": [{"code": c["code"], "opened": c["opened"], "closed": c["closed"],
                                         "sessions": n} for c, n in zip(closed, durations, strict=True)]}


def result_row(result: dict, reconciliation: dict) -> dict:
    """No zero imputation for unknown performance or absence of completed trades."""
    buys = sum(j["kind"] == "fill" and j["side"] == "buy" for j in result["journal"])
    return {"performance": result["performance"], "signals_due": result["counts"]["entry_intents"],
            "buy_fills": buys, "completed_trades": result["counts"]["round_trips"],
            "open_cycles": reconciliation["open_cycles"],
            "mean_completed_holding_sessions": reconciliation["mean_completed_holding_sessions"],
            "fees_cny": result["fees"], "modeled_slippage_cny": result["modeled_slippage"],
            "rejections": result["counts"]["rejections"],
            "unknown_since": result["first_unknown_valuation_date"],
            "open_positions": result["final_account"]["positions"],
            "pending_holdings": result["pending_holdings"], "reconciliation": reconciliation}


def decide(rows: dict) -> dict:
    """One candidate, fixed gates, no ranking/threshold selection or silent adoption."""
    if set(rows) != set(PERIODS) or any(set(pair) != {"v2", "v3"} for pair in rows.values()):
        raise ValueError("Expected exactly two versions and three periods")
    failures, gates = [], {}
    epsilon = ADOPTION_RULES["numerical_tolerance"]
    for period, pair in rows.items():
        for version, row in pair.items():
            perf = row["performance"]
            if row["unknown_since"] is not None or perf is None or any(
                    type(perf.get(k)) not in (int, float) or not math.isfinite(perf[k])
                    for k in ("total_return", "max_drawdown")):
                failures.append(period + ":" + version + ":unknown_performance")
    for period in ADOPTION_RULES["evaluation_periods"]:
        baseline, candidate = rows[period]["v2"], rows[period]["v3"]
        a, b = baseline["performance"], candidate["performance"]
        valid = not any(f.startswith(period + ":") for f in failures)
        gate = {"positive_net_return": valid and b["total_return"] > epsilon,
                "higher_net_return_than_v2": valid and b["total_return"] > a["total_return"] + epsilon,
                "drawdown_no_worse": valid and abs(b["max_drawdown"]) <= abs(a["max_drawdown"]) + epsilon,
                "minimum_completed_trades": candidate["completed_trades"] >= ADOPTION_RULES["completed_trades_each_min"]}
        gates[period] = gate
        failures.extend(period + ":" + key for key, passed in gate.items() if not passed)
    count = sum(rows[p]["v3"]["completed_trades"] for p in ADOPTION_RULES["evaluation_periods"])
    if count < ADOPTION_RULES["completed_trades_combined_min"]:
        failures.append("combined_minimum_completed_trades")
    return {"decision": "adopt_as_research_candidate" if not failures else "do_not_adopt",
            "gates": gates, "combined_completed_trades": count, "failed_gates": failures,
            "independent_out_of_sample": False, "production_switched": False,
            "additional_candidate_authorized": False, "sample_gate_is_not_statistical_proof": True}
