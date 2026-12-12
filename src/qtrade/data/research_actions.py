"""Bounded corporate-action evidence and reconciliation, isolated from live IO."""
from __future__ import annotations

import math
import re
import time
from datetime import date, datetime, timezone
from io import StringIO
from typing import Any

import pandas as pd
import requests

MAX_BYTES = 512 * 1024
DIVIDEND_COLUMNS = ["公告日期", "送股(股)", "转增(股)", "派息(税前)(元)", "进度",
                    "除权除息日", "股权登记日", "红股上市日", "查看详细"]
RIGHTS_COLUMNS = ["公告日期", "配股方案(每10股配股股数)", "配股价格(元)", "基准股本(股)",
                  "除权日", "股权登记日", "缴款起始日", "缴款终止日", "配股上市日", "募集资金合计(元)", "查看详细"]


def action_url(code: str) -> str:
    if not re.fullmatch(r"(?:sh|sz)\.\d{6}", code):
        raise ValueError("invalid vendor code")
    return f"https://vip.stock.finance.sina.com.cn/corp/go.php/vISSUE_ShareBonus/stockid/{code[3:]}.phtml"


def fetch_actions(code: str) -> tuple[bytes, dict[str, Any]]:
    """Public HTML, no credentials; caller also imposes a hard process timeout."""
    url, started = action_url(code), time.monotonic()
    with requests.get(url, timeout=(4, 8), stream=True) as response:
        response.raise_for_status()
        chunks, size = [], 0
        for chunk in response.iter_content(65536):
            size += len(chunk)
            if size > MAX_BYTES or time.monotonic() - started > 20:
                raise ValueError("action response budget exceeded")
            chunks.append(chunk)
    return b"".join(chunks), {"url": url, "fetched_at": datetime.now(timezone.utc).isoformat()}


def _day(value: Any) -> str | None:
    if pd.isna(value) or str(value) in {"--", "-", ""}:
        return None
    text = str(value)
    if date.fromisoformat(text).isoformat() != text:
        raise ValueError("noncanonical event date")
    return text


def _number(value: Any) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError("invalid corporate-action value")
    return result


def _table(html: str, identity: str, columns: list[str]) -> pd.DataFrame:
    table = pd.read_html(StringIO(html), attrs={"id": identity})[0]
    if [c[-1] for c in table.columns] != columns:
        raise ValueError(f"unexpected {identity} column schema")
    if identity == "sharebonus_1" and any(table.columns[i][1] != "分红方案(每10股)" for i in (1, 2, 3)):
        raise ValueError("unconfirmed distribution units")
    table.columns = columns
    if len(table) > 150:
        raise ValueError("event row budget exceeded")
    if len(table) == 1 and table.iloc[0].eq("暂时没有数据！").all():
        return table.iloc[:0]
    return table


def parse_actions(raw: bytes, *, code: str, start: str, end: str) -> dict[str, Any]:
    """Normalize provider evidence, retaining source confidence and unknown pay dates."""
    action_url(code)
    if len(raw) > MAX_BYTES or not start <= end:
        raise ValueError("invalid response size/window")
    html = raw.decode("gb18030")
    dividends, rights = [], []
    for _, row in _table(html, "sharebonus_1", DIVIDEND_COLUMNS).iterrows():
        ex = _day(row["除权除息日"])
        if ex is None or not start <= ex <= end:
            continue
        announcement, record, listing = (_day(row[k]) for k in ("公告日期", "股权登记日", "红股上市日"))
        if row["进度"] != "实施" or announcement is None or record is None or not announcement <= record < ex:
            raise ValueError("invalid implemented distribution timing")
        bonus, reserve, cash = (_number(row[k]) / 10 for k in ("送股(股)", "转增(股)", "派息(税前)(元)"))
        if listing is not None and listing < ex:
            raise ValueError("invalid bonus-share listing date")
        dividends.append({"code": code, "ex_date": ex, "announcement_date": announcement,
                          "record_date": record, "cash_per_share_before_tax": cash,
                          "bonus_per_share": bonus, "capitalization_per_share": reserve,
                          "share_multiplier": 1 + bonus + reserve, "bonus_listing_date": listing,
                          "cash_pay_date": None, "evidence": "secondary_provider_not_primary_verified",
                          "timing_issues": (["unknown_cash_pay_date"] if cash > 0 else [])
                          + (["unknown_bonus_listing_date"] if bonus + reserve > 0 and listing is None else [])})
    for _, row in _table(html, "sharebonus_2", RIGHTS_COLUMNS).iterrows():
        ex = _day(row["除权日"])
        if ex is None or not start <= ex <= end:
            continue
        rights.append({"code": code, "ex_date": ex, "announcement_date": _day(row["公告日期"]),
                       "record_date": _day(row["股权登记日"]),
                       "rights_per_share": _number(row["配股方案(每10股配股股数)"]) / 10,
                       "subscription_price": _number(row["配股价格(元)"]),
                       "payment_start": _day(row["缴款起始日"]), "payment_end": _day(row["缴款终止日"]),
                       "listing_date": _day(row["配股上市日"]),
                       "evidence": "secondary_provider_not_primary_verified"})
    if len({e["ex_date"] for e in dividends}) != len(dividends) or len({e["ex_date"] for e in rights}) != len(rights):
        raise ValueError("duplicate action date requires review")
    return {"code": code, "start": start, "end": end,
            "dividends": sorted(dividends, key=lambda e: e["ex_date"]),
            "rights": sorted(rights, key=lambda e: e["ex_date"])}


def reconcile_actions(frame: pd.DataFrame, events: dict[str, Any]) -> dict[str, Any]:
    """Check reference-price jumps; do not confuse reference adjustment with PnL."""
    if frame.empty or frame.vendor_code.nunique() != 1 or frame.vendor_code.iloc[0] != events["code"]:
        raise ValueError("action/bar identity mismatch")
    indexed = frame.set_index("session_date")
    previous = frame.close.shift()
    jumps = frame.loc[(frame.preclose - previous).abs() > .005, "session_date"].tolist()
    by_date = {e["ex_date"]: e for e in events["dividends"]}
    rights_dates = {e["ex_date"] for e in events["rights"]}
    checks = []
    for day in sorted(set(jumps) | set(by_date) | rights_dates):
        item: dict[str, Any] = {"date": day, "status": "unexplained_reference_change"}
        if day not in indexed.index or day == frame.session_date.iloc[0]:
            item["status"] = "missing_event_or_previous_bar"
        else:
            i = int(frame.index[frame.session_date == day][0])
            old_close, reference = float(frame.close.iloc[i - 1]), float(indexed.loc[day, "preclose"])
            item.update(previous_close=old_close, observed_preclose=reference)
            if day in rights_dates:
                item["status"] = "rights_subscription_requires_review"
            elif day in by_date:
                event = by_date[day]
                theoretical = (old_close - event["cash_per_share_before_tax"]) / event["share_multiplier"]
                item.update(theoretical_preclose=theoretical, difference=reference - theoretical,
                            status="reference_consistent_not_total_return_verified" if abs(reference - theoretical) <= .015
                            else "reference_mismatch")
        checks.append(item)
    issues = [c for c in checks if c["status"] != "reference_consistent_not_total_return_verified"]
    return {"code": events["code"], "price_reference_checks": checks, "issues": issues,
            "dividend_events": len(events["dividends"]), "rights_events": len(events["rights"]),
            "unknown_cash_payment_dates": sum(e["cash_per_share_before_tax"] > 0 for e in events["dividends"]),
            "independently_verified_total_return": False}
