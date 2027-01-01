"""Validate the extended tape and keep year-specific scoring clocks identical across universes."""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from decimal import Decimal
from functools import cache
from hashlib import sha256

import pandas as pd

from qtrade.backtest.swing_study import verify
from qtrade.data.research_elastic_history import OVERLAP
from qtrade.data.research_holdout_inputs import eligible, parse_reports
from qtrade.data.research_normalization import review_listing_end
from qtrade.data.research_size_transfer import distribution
from scripts import audit_elastic_transfer as prior
from scripts.audit_elastic_history import normalize, notices, payments, pilot
from scripts.collect_elastic_history import OUT, RAW, days, old, read

PIN = "221c9db16af4bc964fc5911efcbf5f1d23c71fdb184b91b6e2e6d35f752022e8"
ARCHIVES = {"2023": "ashare_baseline_regularization_v1", "2024": "ashare_elastic_crossyear_v1"}


def schedule(year: str, calendar: list[str]) -> list[str]:
    p = old.OUT.parent / ARCHIVES[year]
    digest = json.loads((p / "summary.json").read_bytes())["sha256"]
    dates = []
    for name in ("ols", "elastic"):
        ledger = json.loads(gzip.decompress(old.checked(p / (name + ".json.gz"), digest[name])))[
            "ledger"
        ]
        clock = list(ledger["schedule"])
        first = calendar.index({"2023": "2023-01-10", "2024": "2024-01-02"}[year])
        if clock != calendar[first : first + 221 : 10] or len(clock) != 23 or first < 240:
            raise ValueError("Archive schedule mismatch")
        if [m["date"] for m in ledger["marks"]] != [d for d in calendar if d[:4] == year]:
            raise ValueError("Daily calendar mismatch")
        dates = clock
    return dates


def align(c: str, recent: dict, clock: list[str], end: dict | None) -> pd.DataFrame | None:
    """The common 2024-01-04 bar must agree before dropping one copy."""
    if end and end["delisting_date"] < clock[0]:
        if recent["rows"] or end["code"] != c:
            raise ValueError("Inconsistent historical delisting")
        return None
    early = read("bars_" + c)
    k = clock.index(OVERLAP)
    frame, rep = normalize(early, c, clock[: k + 1])
    before = end if end and end["delisting_date"] <= OVERLAP else None
    review = review_listing_end(frame, rep, before)
    if rep["quality_issues"] or review["conflicts"] or review["unexplained_missing_sessions"]:
        raise ValueError(f"Unresolved early history {c}: {str(review)[:250]}")
    if not recent["rows"]:
        if not before:
            raise ValueError("Missing overlap")
        return frame
    if early["rows"][-1] != recent["rows"][0] or recent["rows"][0][0] != OVERLAP:
        raise ValueError("Overlap mismatch " + c)
    tail = recent | dict(rows=[r for r in recent["rows"] if r[0] <= clock[-1]], end=clock[-1])
    other, rep = normalize(tail, c, clock[k:])
    after = end if end and end["delisting_date"] <= clock[-1] else None
    review = review_listing_end(other, rep, after)
    if rep["quality_issues"] or review["conflicts"] or review["unexplained_missing_sessions"]:
        raise ValueError(f"Unresolved 2024 history {c}")
    return pd.concat([frame.iloc[:-1], other], ignore_index=True)


def anchor() -> tuple:
    audit = json.loads(old.checked(old.OUT / "readiness.json", PIN))["audit"]
    review = json.loads(old.checked(old.OUT / "review_inputs.json", audit["review"]))
    return audit, review


@cache
def archived_calendar() -> list[str]:
    # The previous joint feed includes 2025. Reconcile it against its own calendar
    # before taking the 2024 prefix; never admit 2025 payments to either account.
    return prior.settings()[2]


def check_group(
    i: int, codes: list[str], clock: list[str], prior_review: dict, extra: dict
) -> tuple:
    rows = notices(i, codes)
    recent = old.read(f"actions_{i:02}")["result"]["data"]
    equity = parse_reports(old.read(f"equity_{i:02}"), codes, equity=True)
    data = {}
    for c in codes:
        history = align(c, old.read("bars_" + c), clock, prior_review["endings"].get(c))
        if history is None:
            data[c] = (None, [], [])
            continue
        current = rows_for(c, history, rows, extra, clock)
        if history.session_date.iloc[-1] >= OVERLAP:
            # Reuse the reviewed 2024 payments. No later events enter the feature or ledger inputs.
            frame = history.loc[history.session_date >= OVERLAP]
            verified = prior.reconcile(c, frame, recent, prior_review, archived_calendar())
            current.extend(e for e in verified if e["ex_date"] <= clock[-1])
        data[c] = (history, current, equity[c])
    return data, rows


def rows_for(c: str, frame, rows: list[dict], extra: dict, clock: list[str]) -> list[dict]:
    paid = payments(c)
    actions = [r for r in rows if r["SECURITY_CODE"] == c[3:]]
    for notice in extra.get("notices", []):
        if notice["code"] != c:
            continue
        ex = notice["ex"]
        if (
            ex not in paid
            or paid[ex]["dividPayDate"] != notice["pay"]
            or not notice["url"].startswith("https://")
            or paid[ex]["dividPlanDate"] != notice["notice"]
        ):
            raise ValueError("Unverified notice supplement")
        actions.append(
            dict(
                SECURITY_CODE=c[3:],
                EX_DIVIDEND_DATE=ex,
                EQUITY_RECORD_DATE=notice["record"],
                NOTICE_DATE=notice["notice"],
                PRETAX_BONUS_RMB=str(10 * Decimal(str(notice["cash"]))),
                BONUS_RATIO=None,
                IT_RATIO=None,
            )
        )
    if sorted(r["EX_DIVIDEND_DATE"][:10] for r in actions) != sorted(paid):
        raise ValueError(f"Payment record disagreement {c}")
    events = [
        distribution(c, r, paid[r["EX_DIVIDEND_DATE"][:10]])
        for r in actions
        if r["EX_DIVIDEND_DATE"][:10] >= clock[0]
    ]
    for audit in extra.get("special", []):
        if audit["code"] != c:
            continue
        (event,) = [e for e in events if e["ex_date"] == audit["ex"]]
        if (
            not audit["url"].startswith("https://")
            or event["record_date"] != audit["record"]
            or event["cash_pay_date"] != audit["pay"]
            or event["cash_per_share_before_tax"] != audit["base"]
            or Decimal(str(audit["base"])) + Decimal(str(audit["special"]))
            != Decimal(str(audit["total"]))
        ):
            raise ValueError("Unverified special dividend")
        event["cash_per_share_before_tax"] = audit["total"]
    active = verify(events, clock)
    reviewed = {r["ex"]: r for r in extra.get("differential", []) if r["code"] == c}
    adjustments = extra.get("rights", []) + extra.get("restructuring", [])
    warmup = {r["ex"]: r for r in adjustments if r["code"] == c}
    last = None
    for r in frame.itertuples():
        d = r.session_date
        if d > OVERLAP:
            break
        e = active.get((c, d), {})
        cash = e.get("cash_per_share_before_tax", 0)
        extra_shares = e.get("share_multiplier", 1) - 1
        if d in reviewed:
            ref = reviewed.pop(d)
            if (
                not e
                or not ref["url"].startswith("https://")
                or not 0 < ref["participating"] < ref["total"]
            ):
                raise ValueError("Invalid differential evidence")
            fraction = ref["participating"] / ref["total"]
            cash *= fraction
            if "virtual_cash" in ref:
                # Use only the explicitly published reference precision, never for payouts.
                value = Decimal(ref["virtual_cash"])
                if value.as_tuple().exponent != -5 or Decimal(str(cash)).quantize(value) != value:
                    raise ValueError("Unverified reference rounding")
                cash = float(value)
            extra_shares *= fraction
        if d in warmup:
            entry = warmup.pop(d)
            if (
                (d >= "2023-01-01" and not ("2023-12-08" < entry["record"] < d < "2024-01-01"))
                or not entry["url"].startswith("https://")
                or e
                or entry["ref"] != r.preclose
                or entry["close"] != last
                or not entry["record"] < d
            ):
                raise ValueError("Unverified nonstandard adjustment")
        elif last is not None and abs((last - cash) / (1 + extra_shares) - r.preclose) > 0.00500001:
            raise ValueError(
                f"Unresolved reference {c} {d} {last} {r.preclose} {cash} {extra_shares}"
            )
        last = r.close
    if reviewed or warmup:
        raise ValueError("Unused evidence")
    return events


def load(year: str) -> tuple:
    """Require both feeds and the full calendar, never replace a failed or delisted stock."""
    _, _, groups = old.inventory()
    if pilot() != json.loads((OUT / "pilot.json").read_bytes()):
        raise ValueError("Pilot changed")
    audit, review = anchor()
    for name, digest in audit["raw"].items():
        old.checked(old.OUT / "raw" / name, digest)
    clock = days()
    dates = schedule(year, clock)
    trading = [d for d in clock if d[:4] == year]
    sessions = clock[: clock.index(trading[-1]) + 1]
    terms = defaultdict(list)
    tape = {d: {} for d in sessions}
    events = []
    equity = {}
    qa = {}
    extra = json.loads((OUT / "review.json").read_bytes())
    for i, codes in enumerate(groups):
        batch, _ = check_group(i, codes, clock, review, extra)
        for c, (frame, div, shares) in batch.items():
            if frame is None:
                qa[c] = dict(rows=0, year_rows=0)
                continue
            frame = frame.loc[frame.session_date <= trading[-1]]
            for row in frame.to_dict("records"):
                tape[row["session_date"]][c] = row
            early = [e for e in div if e["ex_date"] <= trading[-1]]
            events.extend(early)
            equity[c] = shares
            qa[c] = dict(
                rows=len(frame),
                year_rows=int(frame.session_date.str.startswith(year).sum()),
                events=len(early),
                halt=int((frame.vendor_trade_status == "0").sum()),
            )
    if len(qa) != 200:
        raise ValueError("Cohort incomplete")
    active = verify(events, sessions)
    for e in sorted(events, key=lambda x: x["ex_date"]):
        terms[e["code"]].append(e)
    endings = {
        c: r["delisting_date"]
        for c, r in review["endings"].items()
        if r["delisting_date"] <= trading[-1]
    }
    first = first_draw()
    caps = {}
    for d in dates:
        i = sessions.index(d)
        caps[d] = eligible(sessions[i - 240 : i + 1], tape, equity)
        # Nonstandard price resets must be outside every usable return window.
        for entry in extra.get("rights", []) + extra.get("restructuring", []):
            if entry["code"] in caps[d] and sessions[i - 240] < entry["ex"] <= d:
                raise ValueError("Unmodelled adjustment affects a scored feature window")
    if len(first) != 100 or len(trading) != 242 or min(map(len, caps.values())) < 20:
        raise ValueError("Inadequate coverage")
    evidence = dict(
        raw={p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(RAW.glob("*.json.gz"))},
        parent=PIN,
        review=sha256((OUT / "review.json").read_bytes()).hexdigest(),
        codes=qa,
        annual_rows=sum(v["year_rows"] for v in qa.values()),
        actions=len(active),
        rank_sizes={d: len(caps[d]) for d in dates[:-1:2]},
    )
    return (sessions, caps, tape, terms, active, endings, first), trading, evidence


def first_draw() -> set[str]:
    import csv

    return {
        r["code"]
        for r in csv.DictReader(
            old.checked(old.OUT / "cohort.csv", old.ROSTER).decode().splitlines()
        )
        if r["draw"] == "3"
    }
