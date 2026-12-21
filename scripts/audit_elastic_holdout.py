"""Reconcile point-in-time data before either historical account can start."""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from datetime import date
from hashlib import sha256

from qtrade.backtest.swing_study import verify
from qtrade.data.research_holdout_inputs import (
    check_prior,
    corporate_events,
    eligible,
    parse_reports,
)
from qtrade.data.research_normalization import COLUMNS, normalize_daily, review_listing_end
from qtrade.data.research_snapshot import research_sessions
from scripts import study_elastic_crossyear as prior
from scripts.collect_elastic_holdout import OUT, PILOT, PLAN, ROOT, checked, inventory, read


def calendar(request: dict, lock: dict) -> list[str]:
    cal = request["calendar"]
    year = json.loads(checked(ROOT / cal["path"], cal["sha256"]))
    trading = (
        research_sessions(year, start=date(2025, 1, 1), end=date(2025, 12, 31))
        .strftime("%Y-%m-%d")
        .tolist()
    )
    rules = lock["execution"]
    offsets = rules["signal_offsets"]
    last = rules["liquidation_signal_offset"]
    if (
        len(trading) != cal["sessions"]
        or [trading[i] for i in offsets] != cal["signals"]
        or [trading[i + rules["repeat_after_sessions"]] for i in offsets] != cal["reissue"]
        or trading[last] != cal["exit_signal"]
        or trading[last + 1] != cal["first_liquidation_open"]
        or len(trading) - last - 2 != cal["remaining_sessions"]
    ):
        raise ValueError("Holdout calendar does not match the registration")
    return trading


def data() -> tuple:
    request, lock, names = inventory()
    trading = calendar(request, lock)
    review = json.loads((PLAN / "review_inputs.json").read_bytes())
    (old, caps, tape, _, active, endings, original), _ = prior.source_data()
    expected = set(tape[old[-1]])
    if expected != set(PILOT + names) or expected.intersection(endings):
        raise ValueError("Cohort mismatch")
    events = []
    equity = {}
    qa = {}
    fingerprints = {}

    def fetch(key: str, pilot: bool) -> dict:
        folder = "pilot" if pilot else "raw"
        raw = (OUT / folder / (key + ".json.gz")).read_bytes()
        fingerprints[folder + "/" + key] = sha256(raw).hexdigest()
        return json.loads(gzip.decompress(raw)) if pilot else read(key)

    tape.update({d: {} for d in trading})
    plan = json.loads((ROOT / "research/smc_expansion_v1/cohort.json").read_bytes())[
        "data_protocol"
    ] | dict(
        start="2024-12-30",
        end="2025-12-31",
        periods=dict(development=old[-2:], validation=["2025-01-01", "2025-12-31"]),
    )
    for i in [-1, *range(0, len(names), 5)]:
        pilot = i < 0
        group = PILOT if pilot else names[i : i + 5]
        suffix = "" if pilot else f"_{i:03}"
        equity.update(parse_reports(fetch("equity" + suffix, pilot), group, equity=True))
        actions = parse_reports(fetch("actions" + suffix, pilot), group, equity=False)
        for c in group:
            frame, report = normalize_daily(
                fetch("bars_" + c, pilot), code=c, plan=plan, sessions={*old[-2:], *trading}
            )
            ending = review["endings"].get(c)
            gaps = review_listing_end(frame, report, ending)
            if (
                report["quality_issues"]
                or gaps["unexplained_missing_sessions"]
                or gaps["conflicts"]
            ):
                raise ValueError(f"Unaudited gap: {c} {gaps} {report['quality_issues']}")
            if ending:
                if not ending["url"] or ending["delisting_date"] not in trading:
                    raise ValueError("Missing delisting evidence")
                endings[c] = ending["delisting_date"]
            for row in frame.to_dict("records"):
                day = row["session_date"]
                if day in old[-2:]:
                    if any(tape[day][c][k] != row[k] for k in COLUMNS if k != "source_fetched_at"):
                        raise ValueError(f"Changed daily overlap {c} {day}")
                else:
                    tape[day][c] = row
            cash = corporate_events(c, frame, actions[c], fetch("div_" + c, pilot), review)
            events.extend(cash)
            qa[c] = dict(
                rows=len(frame) - 2,
                distributions=len(cash),
                st=int((frame.iloc[2:].vendor_is_st == "1").sum()),
                blocked=int(frame.iloc[2:].observed_activity_blocked.sum()),
                suspended=int((frame.iloc[2:].vendor_trade_status == "0").sum()),
                end=gaps["delisting_date"],
            )
    if (
        not {r["code"] for r in review["missing"] + review["differential"]} | set(review["endings"])
        <= expected
    ):
        raise ValueError("Unexpected review ticker")
    matched = check_prior(caps, equity)
    old_ticks = sorted(d for d in caps if d.startswith("2024-"))
    for d in old_ticks:
        j = old.index(d)
        snapshot = eligible(old[j - 240 : j + 1], tape, equity)
        if snapshot != {c: v for c, v in caps[d].items() if c in expected}:
            raise ValueError(f"Historical PIT mask mismatch {d}")
    days = old[-240:] + trading
    tape = {d: tape[d] for d in days}
    active = {k: v for k, v in active.items() if k[1] >= days[0]}
    active.update(verify(events, [*old[-2:], *trading]))
    terms = defaultdict(list)
    for e in sorted(active.values(), key=lambda e: e["ex_date"]):
        terms[e["code"]].append(e)
    snapshots = {
        days[j]: eligible(days[j - 240 : j + 1], tape, equity) for j in range(240, 461, 10)
    }
    if set(snapshots) != set(
        request["calendar"]["signals"]
        + request["calendar"]["reissue"]
        + [request["calendar"]["exit_signal"]]
    ):
        raise ValueError("Missing signal day")
    audit = dict(
        files=fingerprints,
        review_sha256=sha256((PLAN / "review_inputs.json").read_bytes()).hexdigest(),
        codes=qa,
        rows=sum(row["rows"] for row in qa.values()),
        prior_shares=matched,
        prior_masks=len(old_ticks),
        events=events,
        sizes={k: len(v) for k, v in snapshots.items()},
    )
    return (days, snapshots, tape, terms, active, endings, original), trading, audit
