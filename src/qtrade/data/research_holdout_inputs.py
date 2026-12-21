"""Point-in-time input checks for the separately approved 2025 holdout."""

from __future__ import annotations

from datetime import date

import pandas as pd

from qtrade.data.research_amihud_size import known_size
from qtrade.data.research_dividends import FIELDS
from qtrade.data.research_size_transfer import distribution


def parse_reports(response: dict, codes: list[str], *, equity: bool) -> dict:
    result = response.get("result")
    if (
        response.get("success") is not True
        or not result
        or result["pages"] != 1
        or not 0 < result["count"] <= 500
        or len(result["data"]) != result["count"]
    ):
        raise ValueError("Invalid report page")
    table = {code: [] for code in codes}
    for r in result["data"]:
        n, side = r["SECUCODE"].split(".")
        code = side.lower() + "." + n
        if code not in table or n != r["SECURITY_CODE"]:
            raise ValueError("Unexpected issuer")
        if equity:
            end, notice, listing = (
                date.fromisoformat(r[k][:10]).isoformat() if r[k] else None
                for k in ("END_DATE", "NOTICE_DATE", "LISTING_DATE")
            )
            if not end or not notice or end > "2025-12-01" or notice >= "2025-12-01":
                raise ValueError("Share date outside query")
            table[code].append(
                dict(
                    change=end,
                    notice=notice,
                    effective=max(end, listing or end),
                    shares=r["TOTAL_SHARES"],
                    listed=r["LISTED_A_SHARES"],
                )
            )
        else:
            ex = date.fromisoformat(r["EX_DIVIDEND_DATE"][:10]).isoformat()
            if not "2024-01-01" <= ex <= "2025-12-31":
                raise ValueError("Unexpected ex date")
            if ex.startswith("2025"):
                table[code].append(r)
    if equity and not all(table.values()):
        raise ValueError("Missing share history")
    return table


def check_prior(snapshots: dict, equity: dict) -> int:
    count = 0
    for day, section in snapshots.items():
        for code in section.keys() & equity.keys():
            actual = known_size(equity[code], day, 1)
            for k in ("notice", "change", "effective", "shares", "listed"):
                if actual.get(k) != section[code][k]:
                    raise ValueError(f"Share history changed: {code} {day} {k}")
            count += 1
    return count


def eligible(days: list[str], tape: dict, equity: dict) -> dict:
    """Same 241-bar mask as the original stock pool, ending on the signal day."""
    if len(days) != 241 or days != sorted(set(days)):
        raise ValueError("Invalid history")
    last = days[-1]
    codes = {}
    for c in sorted(equity):
        if c not in tape[last] or tape[last][c]["vendor_is_st"] != "0":
            continue
        if c not in tape[days[0]] or any(
            c not in tape[d]
            or tape[d][c]["observed_activity_blocked"]
            or tape[d][c]["vendor_trade_status"] != "1"
            for d in days[1:]
        ):
            continue
        size = known_size(equity[c], last, tape[last][c]["close"])
        if size["status"] != "ok":
            raise ValueError(f"Missing as-of shares {c} {last}")
        codes[c] = size
    return codes


def corporate_events(
    c: str, frame: pd.DataFrame, rows: list[dict], pay: dict, review: dict
) -> list[dict]:
    if pay["fields"] != FIELDS or pay["code"] != c or pay["year"] != 2025:
        raise ValueError(f"Unverified payment feed {c}")
    payments = {}
    for values in pay["rows"]:
        r = dict(zip(FIELDS, values, strict=True))
        day = r["dividOperateDate"]
        if r["code"] != c or not day.startswith("2025-") or day in payments:
            raise ValueError(f"Payment identity or date mismatch {c}")
        payments[day] = r
    notices = {r["EX_DIVIDEND_DATE"][:10]: r for r in rows}
    if len(notices) != len(rows):
        raise ValueError(f"Duplicate notice {c}")
    events = {}
    for d in sorted(notices.keys() | payments.keys()):
        if d not in notices or d not in payments:
            raise ValueError(f"Unmatched distribution {c} {d}")
        events[d] = distribution(c, notices[d], payments[d])
    for entry in review["missing"]:
        if entry["code"] != c:
            continue
        ex = entry["ex"]
        if ex in events or not entry["url"] or not entry["cash"] > 0:
            raise ValueError(f"Conflicting notice {c} {ex}")
        events[ex] = dict(
            code=c,
            event_id=c + ":" + ex,
            ex_date=ex,
            record_date=entry["record"],
            announcement_date=entry["notice"],
            cash_pay_date=entry["pay"],
            cash_per_share_before_tax=entry["cash"],
            bonus_per_share=0,
            capitalization_per_share=0,
            share_multiplier=1,
            bonus_listing_date=None,
        )
    references = {item["ex"]: item for item in review["differential"] if item["code"] == c}
    if not references.keys() <= events.keys():
        raise ValueError("No underlying event for differential reference")
    prior = None
    for r in frame.itertuples():
        day = r.session_date
        if day.startswith("2025-"):
            event = events.get(day, {})
            cash = event.get("cash_per_share_before_tax", 0)
            extra = event.get("share_multiplier", 1) - 1
            if day in references:
                item = references[day]
                scale = item["participating"] / item["total"]
                if not item["url"] or not 0 < scale < 1:
                    raise ValueError("Invalid virtual distribution")
                cash *= scale
                extra *= scale
            if abs((prior - cash) / (1 + extra) - r.preclose) > 0.00500001:
                raise ValueError(f"Unresolved opening reference {c} {day}")
        prior = r.close
    return list(events.values())
