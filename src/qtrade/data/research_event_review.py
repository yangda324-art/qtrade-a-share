"""Offline cross-provider action review; never repairs raw observations."""
from __future__ import annotations

import copy
import math
from datetime import date
from typing import Any

import pandas as pd

from qtrade.data.research_actions import reconcile_actions


def _day(value: str) -> str:
    if date.fromisoformat(value).isoformat() != value:
        raise ValueError("invalid event date")
    return value


def crosscheck_dividends(actions: dict, dividends: list[dict]) -> dict[str, Any]:
    """Compare economic entitlements; never substitute reference-price adjustments."""
    primary = {e["ex_date"]: e for e in actions["dividends"]}
    secondary = {e["dividOperateDate"]: e for e in dividends}
    if len(primary) != len(actions["dividends"]) or len(secondary) != len(dividends):
        raise ValueError("duplicate dividend event date")
    if any(e["code"] != actions["code"] for e in [*primary.values(), *secondary.values()]):
        raise ValueError("crosscheck code mismatch")
    issues, compared = [], []
    for day in sorted(primary.keys() | secondary.keys()):
        detail = {"date": day, "issues": [], "warnings": []}
        if day not in primary or day not in secondary:
            detail["issues"].append("event_missing_from_one_provider")
        else:
            first, second = primary[day], secondary[day]
            for field, other in (("cash_per_share_before_tax", "dividCashPsBeforeTax"),
                                 ("bonus_per_share", "dividStocksPs"),
                                 ("capitalization_per_share", "dividReserveToStockPs")):
                raw = second[other]
                if raw == "":
                    target = "warnings" if first[field] == 0 else "issues"
                    detail[target].append(f"second_source_missing_{field}")
                    continue
                value = float(raw)
                if not math.isfinite(value) or value < 0 or abs(value - first[field]) > .000001:
                    detail["issues"].append(f"provider_disagreement_{field}")
            if _day(second["dividRegistDate"]) != first["record_date"]:
                detail["issues"].append("provider_disagreement_record_date")
            if _day(second["dividPlanDate"]) > first["record_date"]:
                detail["issues"].append("late_plan_announcement")
            for field, other, required in (
                ("cash_pay_date", "dividPayDate", first["cash_per_share_before_tax"] > 0),
                ("bonus_listing_date", "dividStockMarketDate", first["share_multiplier"] > 1),
            ):
                supplied = second[other]
                value = _day(supplied) if supplied else None
                detail[field] = value
                if required and (value is None or value < day):
                    detail["issues"].append(f"missing_or_invalid_{field}")
                if value and first[field] and value != first[field]:
                    detail["issues"].append(f"provider_disagreement_{field}")
            detail["actual_cash_per_share_before_tax"] = first["cash_per_share_before_tax"]
            detail["share_multiplier"] = first["share_multiplier"]
        compared.append(detail)
        issues.extend({"date": day, "reason": reason} for reason in detail["issues"])
    return {"code": actions["code"], "events": compared, "issues": issues,
            "status": "secondary_sources_consistent" if not issues else "needs_review",
            "certified_point_in_time": False, "primary_verified_all_events": False}


def review_references(frame: pd.DataFrame, actions: dict, notices: list[dict]) -> dict[str, Any]:
    """Use explicitly reviewed notice terms for differential reference adjustments only."""
    result = reconcile_actions(frame.reset_index(drop=True), actions)
    result = copy.deepcopy(result)
    events = {e["ex_date"]: e for e in actions["dividends"]}
    seen = set()
    for notice in notices:
        if notice["code"] != actions["code"]:
            continue
        day = _day(notice["ex_date"])
        if day in seen or day not in events:
            raise ValueError("duplicate or unmatched reviewed notice")
        seen.add(day)
        event = events[day]
        if (not notice["url"].startswith("https://") or not notice["locator"]
                or abs(notice["actual_cash_per_share_before_tax"] - event["cash_per_share_before_tax"]) > .000001
                or abs(notice["actual_share_multiplier"] - event["share_multiplier"]) > .000001):
            raise ValueError("notice/entitlement mismatch")
        cash, multiplier = notice["reference_cash_per_share"], notice["reference_share_multiplier"]
        if not math.isfinite(cash) or cash < 0 or not math.isfinite(multiplier) or multiplier < 1:
            raise ValueError("invalid reference terms")
        for item in result["price_reference_checks"]:
            if item["date"] != day or "previous_close" not in item:
                continue
            expected = (item["previous_close"] - cash) / multiplier
            item.update(notice_expected_preclose=expected, notice_url=notice["url"])
            if abs(item["observed_preclose"] - expected) <= .015:
                item["status"] = "notice_reference_consistent_not_total_return_verified"
    result["issues"] = [c for c in result["price_reference_checks"] if c["status"] not in {
        "reference_consistent_not_total_return_verified", "notice_reference_consistent_not_total_return_verified"}]
    return result
