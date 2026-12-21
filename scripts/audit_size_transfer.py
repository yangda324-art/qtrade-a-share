"""Read-only checks on the Phase 9 archives. See REPORT.md for disclosure references."""

from __future__ import annotations

import json

from qtrade.backtest.swing_study import verify
from qtrade.data.research_actions import reconcile_actions
from qtrade.data.research_amihud_size import known_size
from qtrade.data.research_dividends import read_dividends
from qtrade.data.research_size_transfer import action_rows, distribution, equity_rows
from scripts.collect_size_transfer import (
    BASE,
    OUT,
    PILOT,
    batches,
    checked,
    checked_pilot,
    frames,
    get,
    requirements,
    scope,
)

# Disclosed distributions absent from the secondary distribution table.
# Notice, record, ex/payment date and pre-tax cash per ten shares.
DISCLOSURES = [
    ("sh.601028", "2022-11-07", "2022-11-10", "2022-11-11", "0.64"),
    ("sh.601028", "2023-06-20", "2023-06-29", "2023-06-30", "0.35"),
    ("sh.601028", "2024-06-27", "2024-07-04", "2024-07-05", "0.5"),
    ("sz.000976", "2021-08-12", "2021-08-17", "2021-08-18", "0.315"),
]
# Retrospective reference-price reconciliation only; never use as tradable cash flows.
DIFFERENTIAL = {
    ("sz.002972", "2023-05-25"): (176320000, 174222000 * 0.6, 69688800),
    ("sh.603661", "2022-07-14"): (100000000, 97667577, 39067031),
    ("sz.300617", "2020-03-30"): (100005000, 97795350 * 0.5, 29338605),
    ("sh.603377", "2021-06-16"): (610634186, 49810595.17, 117201400),
    ("sz.002271", "2024-05-22"): (1, 0.5849136, 0),
}
RIGHTS = ("sh.601236", "2021-08-04")


def issuer_payments(rows: dict) -> list:
    # 603927: BaoStock returned duplicate operation dates twice. Independently
    # transcribed from each issuer notice; compare with the distribution feed.
    confirmed = [
        ("2020-05-18", "2020-05-21", "2020-05-22", "0.45", ""),
        ("2021-06-29", "2021-07-02", "2021-07-05", "0.55", "2021-07-06"),
        ("2022-05-13", "2022-05-18", "2022-05-19", "0.55", ""),
        ("2023-05-19", "2023-05-24", "2023-05-25", "0.55", ""),
        ("2024-05-15", "2024-05-20", "2024-05-21", "0.55", "2024-05-21"),
    ]
    if any(rows[ex]["NOTICE_DATE"][:10] != notice for notice, _, ex, _, _ in confirmed):
        raise ValueError("Notice discrepancy")
    return [
        dict(
            code="sh.603927",
            dividPlanDate=n,
            dividRegistDate=r,
            dividOperateDate=d,
            dividPayDate=d,
            dividStockMarketDate=s,
            dividCashPsBeforeTax=amount,
            dividStocksPs="0",
            dividReserveToStockPs="0.4" if s else "0",
        )
        for n, r, d, amount, s in confirmed
    ]


def price_checks(code: str, frame, events: list) -> list:
    check = reconcile_actions(frame, dict(code=code, dividends=events, rights=[]))
    resolved = []
    for row in check["issues"]:
        key = code, row["date"]
        if key == RIGHTS and row["status"] == "unexplained_reference_change":
            total, cash, added = 3633405396, -7.33 * 1083382346, 1083382346
        elif key in DIFFERENTIAL and row["status"] == "reference_mismatch":
            total, cash, added = DIFFERENTIAL[key]
        else:
            raise ValueError(f"Unresolved reference change {key}: {row}")
        ref = (row["previous_close"] * total - cash) / (total + added)
        if abs(ref - row["observed_preclose"]) > 0.005:
            raise ValueError(f"Disclosure mismatch {key}")
        resolved.append(dict(code=code, adjusted_reference=ref, **row))
    return resolved


def rights_check(schedules: dict) -> None:
    # Never simulate a subscription or assign a dividend to a paid rights issue.
    for plans in schedules.values():
        for schedule in plans.values():
            if any(RIGHTS[0] in names for day, names in schedule.items() if day <= RIGHTS[1]):
                raise ValueError("Rights exposure cannot be ruled out before registration")


def events_by_code(codes: list[str]) -> dict:
    raw = checked(
        BASE / "review_01/candidate_events.json",
        "2fb9fdd3658a3c61cd741f2eae78c62365a86b171d1f6fb8d7827cfe324e81dc",
    )
    old = json.loads(raw)["events"]
    gate = json.loads((BASE / "review_01/gate.json").read_bytes())
    if len(old) != 78 or gate["blockers"] or not gate["data_consistency_gate_passed"]:
        raise ValueError("Old distribution audit changed")
    events = {c: [] for c in codes}
    for e in old:
        c = e["code"]
        if c not in codes[:20] or e["timing_issues"]:
            raise ValueError("Unconfirmed historical distribution")
        events[c].append(e | dict(event_id=c + ":" + e["ex_date"]))
    rows = action_rows(get(OUT / "actions", "pilot"), PILOT)
    for k, cs in batches([c for c in codes[20:] if c not in PILOT], 5):
        rows.update(action_rows(get(OUT / "actions", k), cs))
    for c, notice, record, ex, cash in DISCLOSURES:
        if ex in rows[c]:
            raise ValueError("Source changed: do not overwrite dividend")
        rows[c][ex] = dict(
            SECURITY_CODE=c[3:],
            NOTICE_DATE=notice,
            EQUITY_RECORD_DATE=record,
            EX_DIVIDEND_DATE=ex,
            PRETAX_BONUS_RMB=cash,
            BONUS_RATIO=None,
            IT_RATIO=None,
        )
    for c in codes[20:]:
        paid = (
            issuer_payments(rows[c])
            if c == "sh.603927"
            else read_dividends(get(OUT / "payments", c), c)
        )
        if set(rows[c]) != {e["dividOperateDate"] for e in paid}:
            raise ValueError(f"Different distribution dates: {c}")
        for p in paid:
            d = p["dividOperateDate"]
            e = distribution(c, rows[c][d], p)
            if (
                any(c == item[0] and d == item[3] for item in DISCLOSURES)
                and e["cash_pay_date"] != d
            ):
                raise ValueError("Unverified payment date")
            events[c].append(e)
    return events


def expansion(tape: dict) -> tuple:
    checked_pilot()
    codes, _, _, days = scope()
    needs = requirements()
    equity = equity_rows(get(OUT / "equity", "pilot"), PILOT)
    for k, cs in batches([c for c in needs if needs[c] and c not in PILOT], 3):
        equity.update(equity_rows(get(OUT / "equity", k), cs))
    events = events_by_code(codes)
    flat = [e for es in events.values() for e in es]
    verify(flat, days)
    coverage = {}
    exceptions = []
    for c, frame, s in frames():
        exceptions.extend(price_checks(c, frame, events[c]))
        for row in frame.to_dict("records"):
            d = row["session_date"]
            if c in tape[d]:
                raise ValueError("Stock already present")
            tape[d][c] = row
        for d in needs[c]:
            if known_size(equity[c], d, tape[d][c]["close"])["status"] != "ok":
                raise ValueError(f"Unresolved equity on {c} {d}")
        coverage[c] = dict(
            bars=s["rows"],
            last=s["last_vendor_active_date"],
            suspended=len(s["suspended_sessions"]),
            no_activity_info=len(s["unknown_activity_sessions"]),
            signals=len(needs[c]),
            equity=len(equity.get(c, [])),
            distributions=len(events[c]),
        )
    if {(e["code"], e["date"]) for e in exceptions} != set(DIFFERENTIAL) | {RIGHTS}:
        raise ValueError("Reference audit changed")
    return needs, equity, flat, dict(coverage=coverage, references=exceptions)
