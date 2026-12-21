"""Freeze Phase 2, validate on the 2023 development year, then diagnose score components."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from qtrade.backtest.baseline_robustness import (
    SIZES,
    decide,
    panel_stats,
    stratified,
    stress,
    summarize,
)
from qtrade.backtest.swing_study import verify as verify_events
from qtrade.backtest.turnover_alpha import _labels
from qtrade.data import research_diagnosis_prefix as prefix
from qtrade.data.research_amihud_size import known_size
from qtrade.data.research_size_portfolios import actions, delistings
from qtrade.data.research_size_transfer import distribution
from qtrade.data.research_smc_inputs import SOURCES
from qtrade.data.research_smc_search_inputs import EVENT_AUDIT
from qtrade.data.research_swing_prefix import END, SESSIONS
from qtrade.strategies.research_factor_library import features
from qtrade.strategies.research_signal_alpha import historical_arrays
from qtrade.strategies.research_w036 import components
from qtrade.strategies.research_w036_e import design, positions
from scripts.collect_amihud_size import PRICES, inputs
from scripts.collect_size_transfer import BASE as EXTRA
from scripts.collect_size_transfer import LOCK, OUT, PILOT, batches
from scripts.study_baseline_robustness import locked_inputs, predict, verify
from scripts.study_core_screen import (
    BASE,
    ROOT,
    _write_new,
    checked,
    fingerprint,
    limits,
    styles,
    usage,
)

STUDY = "ashare_baseline_diagnosis_v1"
PLAN = "338c9464699d84b5440e338c0db7d97b988537bc7c4e2639097a8f908e1435a3"
FILES = [
    "scripts/study_baseline_diagnosis.py",
    "src/qtrade/data/research_diagnosis_prefix.py",
    "src/qtrade/backtest/baseline_robustness.py",
    "src/qtrade/backtest/baseline_diagnosis.py",
    "src/qtrade/strategies/research_factor_library.py",
    "src/qtrade/strategies/research_broker_factors.py",
]


def _extra_events(codes: list[str]) -> list:
    events = prefix.initial_events(EXTRA / "review_01/candidate_events.json")
    if any(e["code"] not in codes[:20] for e in events):
        raise ValueError("Unexpected action issuer")
    rows = prefix.distributions(OUT / "actions/pilot.json.gz", PILOT)
    for k, cs in batches([c for c in codes[20:] if c not in PILOT], 5):
        rows.update(prefix.distributions(OUT / f"actions/{k}.json.gz", cs))
    # Only the dated exceptions from the earlier Phase 9 issuer audit.
    for c, notice, record, d, cash in (
        ("sh.601028", "2022-11-07", "2022-11-10", "2022-11-11", "0.64"),
        ("sh.601028", "2023-06-20", "2023-06-29", "2023-06-30", "0.35"),
        ("sz.000976", "2021-08-12", "2021-08-17", "2021-08-18", "0.315"),
    ):
        if d in rows[c]:
            raise ValueError("Unexpected duplicate exception")
        rows[c][d] = dict(
            SECURITY_CODE=c[3:],
            NOTICE_DATE=notice,
            EQUITY_RECORD_DATE=record,
            EX_DIVIDEND_DATE=d,
            PRETAX_BONUS_RMB=cash,
            BONUS_RATIO=None,
            IT_RATIO=None,
        )
    for c in codes[20:]:
        if c == "sh.603927":
            paid = {
                d: dict(
                    code=c,
                    dividPlanDate=n,
                    dividRegistDate=r,
                    dividOperateDate=d,
                    dividPayDate=d,
                    dividStockMarketDate=s,
                    dividCashPsBeforeTax=amount,
                    dividStocksPs="0",
                    dividReserveToStockPs="0.4" if s else "0",
                )
                for n, r, d, amount, s in (
                    ("2020-05-18", "2020-05-21", "2020-05-22", "0.45", ""),
                    ("2021-06-29", "2021-07-02", "2021-07-05", "0.55", "2021-07-06"),
                    ("2022-05-13", "2022-05-18", "2022-05-19", "0.55", ""),
                    ("2023-05-19", "2023-05-24", "2023-05-25", "0.55", ""),
                )
            }
        else:
            paid = prefix.payments(OUT / f"payments/{c}.json.gz", c)
        if set(paid) != set(rows[c]):
            raise ValueError("Different distribution dates: " + c)
        events.extend(distribution(c, rows[c][d], p) for d, p in paid.items())
    return events


def load() -> tuple:
    # Never call the mixed-year historical loader or the market-data APIs.
    original, _ = inputs()
    extra = json.loads(checked(EXTRA / "cohort.json", LOCK))["collection_order"]
    names = set(original).union(extra)
    if len(names) != 200 or len(extra) != 100:
        raise ValueError("Unexpected cohort")
    caps = prefix.snapshots(OUT / "study/snapshots.json.gz")
    endings = delistings(ROOT / EVENT_AUDIT) | {
        "sz.002220": "2020-08-11",
        "sh.600891": "2021-05-12",
    }
    events = actions(ROOT / SOURCES["events"]) + _extra_events(extra)
    if Counter(e["ex_date"][:4] for e in events) != {
        "2020": 142,
        "2021": 133,
        "2022": 125,
        "2023": 118,
    }:
        raise ValueError("Event prefix mismatch")
    tape = defaultdict(dict)
    digests = {}
    for c in sorted(names):
        if c in original:
            path = sorted(PRICES.glob(c + ".*.json.gz"))[0]
        else:
            paths = list(EXTRA.glob(f"batch_0[123]/{c}.*.json.gz"))
            if len(paths) > 1:
                raise ValueError("Multiple expansion files")
            path = paths[0] if paths else OUT / f"prices/{c}.json.gz"
        bars = prefix.prices(path, c)
        digests[c] = hashlib.sha256(json.dumps(bars, allow_nan=False).encode()).hexdigest()
        for bar in bars:
            tape[bar["session_date"]][c] = bar
    days = sorted(tape)
    if len(days) != SESSIONS or days[-1] != END or sum(map(len, tape.values())) != 191082:
        raise ValueError("Bar count mismatch")
    if any(set(tape[d]) != {c for c in names if d <= endings.get(c, END)} for d in days):
        raise ValueError("Unexplained bar gap")
    effective = verify_events(events, days)
    terms = defaultdict(list)
    for e in events:
        terms[e["code"]].append(e)
    digest = hashlib.sha256(
        json.dumps([digests, events, endings, caps], sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    return (days, caps, dict(tape), terms, effective, endings, set(original)), digest


def _matrix(past: list[str], cap: dict, tape: dict, active: dict) -> tuple:
    t = past[-1]
    for code, m in cap.items():
        if m["status"] != "ok" or m["notice"] >= t or m["effective"] > t or m["change"] > t:
            raise ValueError("Share timing mismatch")
        if known_size([m], t, tape[t][code]["close"]) != m:
            raise ValueError("Invalid valuation")
    x = features(past, cap, tape, active)[BASE]
    # W036 itself needs prices and volume, not the unrelated turnover panel.
    # Match research_w036.reconstruct's units without accessing later share archives.
    r, _ = historical_arrays(past, list(x.index), tape, active)
    raw = np.empty((*r.shape, 4))
    mult = np.ones_like(r)
    for i, d in enumerate(past[1:]):
        for j, c in enumerate(x.index):
            b = tape[d][c]
            if b["observed_activity_blocked"] or b["vendor_trade_status"] != "1":
                raise ValueError("Inactive input")
            raw[i, j] = b["open"], b["close"], b["volume"], b["amount"]
            if (c, d) in active:
                mult[i, j] = float(active[c, d]["share_multiplier"])
    if not np.isfinite(raw).all() or (raw <= 0).any():
        raise ValueError("Bad history")
    o, close, v, a = raw.transpose(2, 0, 1)
    linked = (1 + r).cumprod(axis=0)
    scale = linked / linked[-1] * close[-1] / close
    o, close, p = ((z * scale).round(10) for z in (o, close, a / v))
    v = (v * mult[::-1].cumprod(axis=0)[::-1] / mult).round(10)
    parts = components(o, close, v, p, r, a)
    parts.index = x.index
    parts = parts.dropna()
    price, _ = positions(past, parts.index, tape, active)
    z = styles(x.loc[parts.index], cap, t)
    return design(price, z, parts), z[list(SIZES)]


def annual(year: str, source: tuple, model: dict, ref: pd.DataFrame) -> tuple:
    days, caps, tape, terms, active, endings, original = source
    if year not in ("2022", "2023"):
        raise ValueError("Development only")
    first = days.index(min(d for d in caps if d[:4] == year))
    clock = days[first : first + 221 : 10]
    if len(clock) != 23 or not set(clock) <= set(caps) or days[first + 226][:4] != year:
        raise ValueError("Incomplete clock")
    dates = clock[:-1:2]
    if year == "2022" and dates != list(ref.index):
        raise ValueError("Unexpected review dates")
    rows = defaultdict(list)
    packed = {}
    audit = {}
    for t in dates:
        i = days.index(t)
        horizon = days[i : i + 22]
        x, sizes = _matrix(days[i - 240 : i + 1], caps[t], tape, active)
        pred = predict(x, model)
        y, flags, events = _labels(list(x.index), horizon, tape, terms, endings)
        if year == "2022":
            verify(pred, y, ref.loc[t])
        audit[t] = dict(n=len(x), entry=horizon[1], exit=horizon[-1], flags=flags, actions=events)
        frame = sizes.assign(score=pred.base, outcome=y)
        old = frame.index.isin(original)
        for k, f in (("all", frame), ("original", frame.loc[old]), ("expansion", frame.loc[~old])):
            rows[k].append(dict(day=t, **panel_stats(f)))
        for k in SIZES:
            rows["matched_" + k].append(dict(day=t, **stratified(frame, k)[0]))
        packed[t] = (x[list(model["base"])], frame)
    panels = {k: pd.DataFrame(v) for k, v in rows.items()}
    summary = pd.DataFrame.from_dict(
        {k: summarize(v, year=year) for k, v in panels.items()}, orient="index"
    )
    if summary.at["all", "rows"] != {"2022": 1935, "2023": 2003}[year]:
        raise ValueError("Unexpected sample count")
    drops = stress({k: panels[k] for k in ("all", "original", "expansion")}, year=year)
    outcome = decide(panels["all"], summary, drops, year=year)
    return (
        summary.rename_axis("scope").reset_index(),
        pd.concat(panels, names=["scope", "row"]).reset_index(level=0),
        drops,
        outcome,
        audit,
        packed,
    )


def _save(out: Path, name: str, frame: pd.DataFrame) -> None:
    frame.to_csv(
        out / (name + ".csv"), mode="x", index=False, encoding="utf-8-sig", float_format="%.12g"
    )


def run(out: Path) -> None:
    from qtrade.backtest.baseline_diagnosis import YEARS, diagnose

    limits()
    start = time.monotonic()
    checked(ROOT / "research" / STUDY / "PLAN.md", PLAN)
    if out.exists():
        raise FileExistsError(out)
    model, ref = locked_inputs()
    source, digest = load()
    if digest != "7a8b76cc0fd89a5c05e1fbfff0acfbace461d572884379ec853f7fd31980b850":
        raise ValueError("Unexpected input prefix")
    out.mkdir(parents=True, exist_ok=False)
    _write_new(
        out / "protocol.json",
        dict(
            plan=PLAN,
            cutoff=END,
            historical_only=True,
            files=fingerprint(FILES),
            prefix_sha256=digest,
            weights=model["base"],
            refit=False,
        ),
    )
    excluded = set()
    panels = {}
    for year in YEARS:
        table, periods, drops, outcome, audit, packed = annual(year, source, model, ref)
        _save(out, year + "_summary", table)
        _save(out, year + "_dates", periods)
        _save(out, year + "_stress", drops)
        _write_new(out / (year + "_checks.json"), dict(**outcome, audit=audit))
        print(year, outcome, flush=True)
        cut = drops.loc[(drops.scope == "all") & (drops.test == "top3"), "removed"].item()
        excluded.update(cut.split(";"))
        panels.update(packed)
    del source
    summary, daily, condition = diagnose(panels, model["base"], excluded)
    _save(out, "ablation", summary)
    _save(out, "paired_dates", daily)
    _save(out, "collinearity", condition)
    result = dict(
        **usage(start),
        panel_count=len(panels),
        masks=len(summary),
        exclusions=sorted(excluded),
        max_test_passed=int((summary.p_max <= 0.1).sum()),
    )
    _write_new(out / "result.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
