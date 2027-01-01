"""Offline input reconciliation for the 2025 cross-security replication."""

from __future__ import annotations

import json
from datetime import date
from hashlib import sha256

from qtrade.backtest.swing_study import verify
from qtrade.data.research_amihud_size import known_size
from qtrade.data.research_dividends import FIELDS
from qtrade.data.research_holdout_inputs import parse_reports
from qtrade.data.research_normalization import normalize_daily
from qtrade.data.research_size_transfer import distribution
from qtrade.data.research_snapshot import research_sessions
from scripts.audit_elastic_holdout import calendar
from scripts.collect_elastic_transfer import OUT, PIN, ROOT, checked, inventory, read


def settings() -> tuple:
    plan, lock, groups = inventory()
    ref = plan["holdout_reference"]
    request = json.loads(checked(ROOT / ref["path"], ref["sha256"]))
    trading = calendar(request, lock)
    cal = request["calendar"]
    days = (
        research_sessions(
            json.loads(checked(ROOT / cal["path"], cal["sha256"])),
            start=date(2024, 1, 4),
            end=date(2025, 12, 31),
        )
        .strftime("%Y-%m-%d")
        .tolist()
    )
    if days[240:] != trading or trading[0] != plan["ranking_days"][0]:
        raise ValueError("Warmup or clock changed")
    params = json.loads((ROOT / "research/smc_expansion_v1/cohort.json").read_bytes())[
        "data_protocol"
    ] | dict(
        start=days[0],
        end=days[-1],
        periods=dict(development=[days[0], days[239]], validation=[days[240], days[-1]]),
    )
    return params, groups, days


def raw_events(c: str, rows: list[dict], duplicates: tuple = ()) -> tuple[dict, dict]:
    approved = {item["ex"]: item for item in duplicates if item["code"] == c}
    paid = {}
    for year in [2024, 2025]:
        pay = read(f"div_{year}_{c}")
        if pay["code"] != c or pay["year"] != year or pay["fields"] != FIELDS:
            raise ValueError("Payment schema")
        for v in pay["rows"]:
            r = dict(zip(FIELDS, v, strict=True))
            d = r["dividOperateDate"]
            if r["code"] != c or not d.startswith(str(year) + "-"):
                raise ValueError("Wrong payment identity")
            if d in paid:
                proof = approved.pop(d, None)
                fields = (
                    "dividRegistDate",
                    "dividPayDate",
                    "dividStocksPs",
                    "dividStockMarketDate",
                    "dividReserveToStockPs",
                    "dividCashPsBeforeTax",
                )
                if (
                    not proof
                    or not proof["url"].startswith("https://")
                    or proof["cash"] != r["dividCashPsBeforeTax"]
                    or any(paid[d][k] != r[k] for k in fields)
                    or bool(paid[d]["dividPlanDate"]) == bool(r["dividPlanDate"])
                ):
                    raise ValueError("Unverified duplicate")
                if not r["dividPlanDate"]:
                    continue
            paid[d] = r
    if approved:
        raise ValueError("Missing expected duplicate")
    notices = {}
    for row in rows:
        if row["SECURITY_CODE"] != c[3:]:
            continue
        d = row["EX_DIVIDEND_DATE"][:10]
        if (
            d in notices
            or not "2024-01-01" <= d <= "2025-12-31"
            or row["SECUCODE"] != c[3:] + "." + c[:2].upper()
        ):
            raise ValueError("Invalid notice")
        notices[d] = row
    return notices, paid


def pilot() -> dict:
    params, groups, days = settings()
    codes = groups[0]
    eq = parse_reports(read("equity_00"), codes, equity=True)
    notices = read("actions_00")["result"]["data"]
    qa = {}
    files = {}
    for c in codes:
        frame, report = normalize_daily(read("bars_" + c), code=c, plan=params, sessions=set(days))
        if report["missing_sessions"] or report["quality_issues"]:
            raise ValueError(f"Pilot gap {c}")
        for r in frame.itertuples():
            if (
                not r.observed_activity_blocked
                and not r.low - 0.001 <= r.amount / r.volume <= r.high + 0.001
            ):
                raise ValueError(f"Volume unit {c} {r.session_date}")
        for d in days[240:461:10]:
            if known_size(eq[c], d, 1)["status"] != "ok":
                raise ValueError(f"Missing shares {d} {c}")
        rows, paid = raw_events(c, notices)
        if set(rows) != set(paid):
            raise ValueError("Pilot distribution mismatch")
        events = [distribution(c, row, paid[d]) for d, row in rows.items()]
        active = verify(events, days)
        last = None
        for r in frame.itertuples():
            e = active.get((c, r.session_date), {})
            if (
                last is not None
                and abs(
                    (last - e.get("cash_per_share_before_tax", 0)) / e.get("share_multiplier", 1)
                    - r.preclose
                )
                > 0.00500001
            ):
                raise ValueError("Opening reference")
            last = r.close
        qa[c] = dict(
            rows=len(frame),
            share_records=len(eq[c]),
            asof_checked=23,
            events=len(events),
            suspended=len(report["suspended_sessions"]),
        )
    for key in [
        "equity_00",
        "actions_00",
        *(p + c for p in ("bars_", "div_2024_", "div_2025_") for c in codes),
    ]:
        files[key] = sha256((OUT / "raw" / (key + ".json.gz")).read_bytes()).hexdigest()
    return dict(request=PIN, codes=qa, files=files)


def verify_pilot() -> None:
    if json.loads((OUT / "pilot_accepted.json").read_bytes()) != pilot():
        raise ValueError("Pilot changed")


def reconcile(c: str, frame, rows: list[dict], review: dict, days: list[str]) -> list[dict]:
    from decimal import Decimal

    combined = [r for r in review["combined"] if r["code"] == c]
    for item in combined:
        d = item["ex"]
        parts = [r for r in rows if r["SECURITY_CODE"] == c[3:] and r["EX_DIVIDEND_DATE"][:10] == d]
        if (
            sorted(r["PRETAX_BONUS_RMB"] for r in parts) != item["parts"]
            or sum(Decimal(str(x)) for x in item["parts"]) != 10 * Decimal(str(item["cash"]))
            or not item["url"].startswith("https://")
            or any(
                r["EQUITY_RECORD_DATE"][:10] != item["record"]
                or r["NOTICE_DATE"][:10] != item["notice"]
                or r["BONUS_RATIO"]
                or r["IT_RATIO"]
                for r in parts
            )
        ):
            raise ValueError("Unverified combined payment")
        rows = [r for r in rows if r not in parts] + [
            parts[0] | dict(PRETAX_BONUS_RMB=str(10 * Decimal(str(item["cash"]))))
        ]
    notices, paid = raw_events(c, rows, tuple(review.get("duplicates", [])))
    for item in combined:
        payment = paid[item["ex"]]
        if payment["dividPayDate"] != item["pay"] or Decimal(
            payment["dividCashPsBeforeTax"]
        ) * 10 not in [Decimal(str(x)) for x in item["parts"]]:
            raise ValueError("Payment not included in combined notice")
        payment["dividCashPsBeforeTax"] = str(item["cash"])
    corrections = {r["ex"]: r for r in review["missing"] if r["code"] == c}
    differentials = {r["ex"]: r for r in review["differential"] if r["code"] == c}
    delta = set(notices) ^ set(paid)
    if not delta <= corrections.keys() or corrections.keys() & notices.keys() & paid.keys():
        raise ValueError(f"Unverified distribution {c} {delta}")
    for d, item in corrections.items():
        if not item["url"].startswith("https://") or not item["cash"] > 0 or d not in days:
            raise ValueError("Invalid supplementary cash evidence")
        if d not in notices and d not in paid and not item.get("both_missing"):
            raise ValueError("Explicit two-source review needed")
        if d not in notices:
            notices[d] = dict(
                SECURITY_CODE=c[3:],
                EX_DIVIDEND_DATE=d,
                EQUITY_RECORD_DATE=item["record"],
                NOTICE_DATE=item["notice"],
                PRETAX_BONUS_RMB=str(Decimal(str(item["cash"])) * 10),
                BONUS_RATIO=None,
                IT_RATIO=None,
            )
        if d not in paid:
            paid[d] = dict(
                code=c,
                dividOperateDate=d,
                dividRegistDate=item["record"],
                dividPlanDate=item["notice"],
                dividPayDate=item["pay"],
                dividStockMarketDate="",
                dividCashPsBeforeTax=str(item["cash"]),
                dividStocksPs="0",
                dividReserveToStockPs="0",
                dividCashStock="",
            )
    events = {d: distribution(c, row, paid[d]) for d, row in notices.items() if d >= days[0]}
    if not differentials.keys() <= events.keys():
        raise ValueError("No event for differential")
    last = None
    for r in frame.itertuples():
        d = r.session_date
        event = events.get(d, {})
        cash = event.get("cash_per_share_before_tax", 0)
        extra = event.get("share_multiplier", 1) - 1
        if d in differentials:
            # Only the exchange's reference price uses a diluted amount.
            ref = differentials[d]
            if not ref["url"].startswith("https://") or not 0 < ref["participating"] < ref["total"]:
                raise ValueError("Invalid differential reference")
            fraction = ref["participating"] / ref["total"]
            cash *= fraction
            extra *= fraction
        if last is not None and abs((last - cash) / (1 + extra) - r.preclose) > 0.00500001:
            raise ValueError(f"Unexplained reference price {c} {d}")
        last = r.close
    return list(events.values())


def data() -> tuple:
    import csv
    from collections import defaultdict

    from qtrade.data.research_holdout_inputs import eligible
    from qtrade.data.research_normalization import review_listing_end

    verify_pilot()
    params, groups, days = settings()
    review = json.loads((OUT / "review_inputs.json").read_bytes())
    delists = review["endings"]
    endings = {c: r["delisting_date"] for c, r in delists.items()}
    tape = {d: {} for d in days}
    events = []
    equity = {}
    qa = {}
    for i, g in enumerate(groups):
        eq = parse_reports(read(f"equity_{i:02}"), g, equity=True)
        actions = read(f"actions_{i:02}")
        parse_reports(actions, g, equity=False)
        for c in g:
            payload = read("bars_" + c)
            end = delists.get(c)
            if end and (end["code"] != c or not end["url"].startswith("https://")):
                raise ValueError("Unverified ending")
            if not payload["rows"]:
                if not end or end["delisting_date"] >= days[0] or payload["code"] != c:
                    raise ValueError(f"Missing history: {c}")
                qa[c] = dict(rows=0, end=end["delisting_date"])
                continue
            frame, report = normalize_daily(payload, code=c, plan=params, sessions=set(days))
            gaps = review_listing_end(frame, report, end)
            if (
                report["quality_issues"]
                or gaps["unexplained_missing_sessions"]
                or gaps["conflicts"]
            ):
                raise ValueError(f"Unresolved gap or quality issue {c}")
            for row in frame.to_dict("records"):
                tape[row["session_date"]][c] = row
            eq_events = reconcile(c, frame, actions["result"]["data"], review, days)
            events.extend(eq_events)
            equity[c] = eq[c]
            qa[c] = dict(
                rows=len(frame),
                end=endings.get(c),
                suspended=len(report["suspended_sessions"]),
                st=len(report["st_sessions"]),
                events=len(eq_events),
            )
    if (
        len(qa) != 200
        or not set(endings) <= qa.keys()
        or not all(r["code"] in equity for r in review["differential"] + review["missing"])
    ):
        raise ValueError("Unrecognized review or coverage")
    active = verify(events, days)
    terms = defaultdict(list)
    for e in sorted(events, key=lambda x: x["ex_date"]):
        terms[e["code"]].append(e)
    snapshots = {
        days[i]: eligible(days[i - 240 : i + 1], tape, equity) for i in range(240, 461, 10)
    }
    with (OUT / "cohort.csv").open() as f:
        first = {r["code"] for r in csv.DictReader(f) if r["draw"] == "3"}
    if len(first) != 100 or any(len(v) < 20 for v in snapshots.values()):
        raise ValueError("Insufficient cross-section")
    audit = dict(
        codes=qa,
        rows=sum(r["rows"] for r in qa.values()),
        events=len(events),
        sizes={k: len(v) for k, v in snapshots.items()},
        raw={
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in sorted((OUT / "raw").glob("*.json.gz"))
        },
        review=sha256((OUT / "review_inputs.json").read_bytes()).hexdigest(),
    )
    return (days, snapshots, tape, terms, active, endings, first), days[240:], audit


if __name__ == "__main__":
    result = pilot()
    print(result["codes"])
    with (OUT / "pilot_accepted.json").open("x") as f:
        json.dump(result, f, indent=2)
