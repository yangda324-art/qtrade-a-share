"""Read the historical SZSE margin roster, separately from the balance report."""

from __future__ import annotations

import io
import json
import warnings
from collections import Counter
from decimal import Decimal
from math import ceil, isfinite
from zipfile import ZipFile

from qtrade.data.research_margin_pilot import _name


def roster_rows(day: str, table: list, meta: bytes) -> dict[str, tuple[bool, bool]]:
    (reply,) = json.loads(meta)
    m = reply["metadata"]
    first = reply["data"]
    n = m["recordcount"]
    if (
        reply["error"]
        or m["catalogid"] != "1834_xxpl"
        or m["subname"] != day
        or m["tabkey"] != "tab1"
        or m["name"] != "融资融券标的证券信息"
        or n <= 0
        or len(table) != n + 1
        or m["pageno"] != 1
        or m["pagecount"] != ceil(n / m["pagesize"])
        or len(first) != min(n, m["pagesize"])
    ):
        raise ValueError("Undated or truncated eligibility report")
    fields = ("zqdm", "rjbz", "jrkrj")
    header = ("证券代码", "融券标的", "当日可融券")
    if tuple(m["cols"][f] for f in fields) != header or any(table[0].count(c) != 1 for c in header):
        raise ValueError("Changed short eligibility fields")
    indices = [table[0].index(c) for c in header]
    rows = {}
    for j, row in enumerate(table[1:]):
        code, eligible, available = (row[i] for i in indices)
        if j < len(first) and (code, eligible, available) != tuple(first[j][f] for f in fields):
            raise ValueError("Roster file and web table differ")
        if eligible not in ("Y", "N") or available not in ("Y", "N"):
            raise ValueError("Unknown roster flags")
        rows[_name("sz", code, rows)] = (eligible == "Y", available == "Y")
    return rows


def roster(day: str, raw: bytes, meta: bytes) -> dict[str, tuple[bool, bool]]:
    import openpyxl

    with ZipFile(io.BytesIO(raw)) as z:
        if sum(item.file_size for item in z.infolist()) > 16_000_000:
            raise ValueError("Invalid roster size")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Workbook contains no default style.*")
        w = openpyxl.load_workbook(io.BytesIO(raw), read_only=True, keep_links=False)
    try:
        if w.sheetnames != ["融资融券标的证券信息"]:
            raise ValueError("Wrong roster worksheet")
        w.active.reset_dimensions()
        return roster_rows(day, list(w.active.values), meta)
    finally:
        w.close()


def window_audit(
    t: str,
    section: dict,
    sessions: list[str],
    reports: dict,
    tape: dict,
    actions: dict,
    rights: tuple[str, str],
) -> dict:
    """Pre-outcome eligibility; missing quantities are never treated as reported zeros."""
    if len(sessions) != 66 or t != sessions[-1] or sessions != sorted(set(sessions)) or t >= "2023":
        raise ValueError("Bad formation calendar")
    six = sessions[-7:-1]
    a, b = six[0], six[-1]
    if set(reports) != set(six):
        raise ValueError("Missing eligibility date")
    excluded = {}
    flags = Counter()
    balances = {}
    both = 0
    cash = 0
    rescaled = 0
    for c, cap in sorted(section.items()):
        if cap["status"] != "ok" or cap["notice"] >= t or cap["effective"] > t:
            raise ValueError("Unavailable share data")
        reasons = set()
        sh = c.startswith("sh.")
        q0, q1 = (reports[d][0 if sh else 2].get(c) for d in (a, b))
        if q0 is None or q1 is None:
            reasons.add("absent_both" if q0 is None and q1 is None else "one_endpoint")
        else:
            both += 1
        for day in six:
            daily, roster, _, amounts = reports[day]
            if sh:
                if c not in daily:
                    reasons.add("sh_not_listed")
            else:
                status = roster.get(c)
                if status is None or not status[0]:
                    reasons.add("sz_not_listed")
                elif not status[1]:
                    reasons.add("sz_unavailable")
                if day in (a, b) and c in amounts:
                    price = Decimal(str(tape[day][c]["close"]))
                    if abs(price * reports[day][2][c] - amounts[c]) > 1:
                        reasons.add("sz_amount_check")
        if rights[0] == c and sessions[0] <= rights[1] <= t:
            reasons.add("paid_rights")
        for day in sessions:
            row = tape[day].get(c)
            if not row or row["vendor_trade_status"] != "1" or row["observed_activity_blocked"]:
                reasons.add("halt_or_uncertain")
                continue
            if row["adjustflag"] != "3" or row["session_date"] != day or row["vendor_code"] != c:
                raise ValueError("Unexpected daily bar")
            if not isfinite(row["volume"]) or row["volume"] <= 0:
                reasons.add("bad_volume")
            event = actions.get((c, day))
            if event:
                if event["announcement_date"] > day:
                    raise ValueError("Late action")
                if a < day <= b and float(event["share_multiplier"]) != 1:
                    reasons.add("units_changed")
        if reasons:
            flags.update(reasons)
            excluded[c] = sorted(reasons)
            continue
        rescaled += int(
            any(
                float(actions.get((c, d), {}).get("share_multiplier", 1)) != 1
                for d in sessions[1:60]
            )
        )
        cash += int(
            any(
                float(actions.get((c, d), {}).get("cash_per_share_before_tax", 0)) > 0
                for d in six[1:]
            )
        )
        balances[c] = [q0, q1]
    sh_count = sum(c.startswith("sh.") for c in balances)
    n = len(balances)
    changed = sum(old != new for old, new in balances.values())
    return dict(
        eligible=len(section),
        both=both,
        comparable=n,
        sh=sh_count,
        sz=n - sh_count,
        changed=changed,
        zero_both=sum(old == new == 0 for old, new in balances.values()),
        cash=cash,
        rescaled=rescaled,
        flags=dict(sorted(flags.items())),
        excluded=excluded,
        balances=balances,
        passed=n >= 60 and min(sh_count, n - sh_count) >= 10 and changed >= 20,
    )
