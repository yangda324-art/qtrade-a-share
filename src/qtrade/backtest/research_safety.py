"""Pure historical-data safety checks, not a broker or a new simulation engine."""
from __future__ import annotations

import math
from datetime import date
from typing import Any

import pandas as pd


def assess_holding(
    *, day: str, quantity: int, row: dict | None, delisting_date: str | None = None,
) -> dict[str, Any]:
    """Retain delisted shares and unknown value; never synthesize a liquidation."""
    date.fromisoformat(day)
    if isinstance(quantity, bool) or not isinstance(quantity, int) or quantity < 0:
        raise ValueError("invalid holding quantity")
    if delisting_date is not None:
        date.fromisoformat(delisting_date)
    result = {"quantity": quantity, "cash_change": 0, "market_value": None,
              "market_data_eligible": False, "valuation": "unknown", "reason": "missing_bar"}
    if delisting_date and day >= delisting_date:
        result.update(reason="delisted_no_exchange_execution", valuation="unresolved_claim")
    elif row is not None:
        if row["session_date"] != day:
            raise ValueError("holding/bar date mismatch")
        if row["vendor_trade_status"] == "0":
            result.update(reason="suspended_no_execution", valuation="stale_indicative_only")
        elif (row["vendor_trade_status"] != "1" or row["observed_activity_blocked"]
              or any(pd.isna(row[k]) or not math.isfinite(float(row[k])) or float(row[k]) <= 0
                     for k in ("open", "high", "low", "close", "preclose", "volume", "amount"))):
            result["reason"] = "invalid_or_unknown_activity"
        else:
            result.update(reason="data_only_not_order_permission", market_data_eligible=True,
                          market_value=float(row["close"]) * quantity, valuation="observed_close")
    if quantity == 0:
        result.update(market_value=0, valuation="no_holding")
    return result


def backtest_preflight(audit: dict[str, Any]) -> dict[str, Any]:
    """Never dispatch the current raw-price cohort into an incompatible qfq engine."""
    blockers = list(audit["blockers"])
    # Neither the V1 weight diagnostic nor BacktestEngine books cash/bonus claims.
    blockers.append({"reason": "v2_execution_accounting_not_implemented",
                     "required": ["record_date_entitlements", "cash_payment_dates", "bonus_share_listing",
                                  "unresolved_delisted_holdings", "historical_board_and_fee_rules"]})
    return {"schema": "research_backtest_preflight_v1", "status": "blocked_before_execution",
            "strategy": {"signal": "past_5_session_reversal", "direction": "long_low_return",
                         "holding_sessions": 5, "parameter_search": False},
            "blockers": blockers, "strategy_executed": False, "performance": None,
            "orders": [], "reason": "Do not publish raw-price or fabricated total-return results."}
