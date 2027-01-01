"""One independent replay per year on locked Shanghai and Shenzhen rankings."""

from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qtrade.backtest import batch_swing, size_diversification
from qtrade.backtest.swing_study import verify
from qtrade.data.research_size_transfer import distribution
from scripts import screen_elastic_market as s
from scripts import study_elastic_history as h
from scripts.holdout_workspace import PATCH, PLAN, ROOT, checked
from scripts.study_core_screen import _write_new
from scripts.study_elastic_combined import PIN, SCENARIO, WRITE_OFF, settle, write_off

OUT, YEARS = s.OUT, s.YEARS


def stage(year: str, mode: str) -> None:
    if year not in YEARS or mode not in ("lock", "run", "verify"):
        raise ValueError("Year and lock/run/verify required")
    h.verify_reference()
    checked(ROOT / SCENARIO, PIN)
    with tempfile.TemporaryDirectory(prefix="elastic_market_") as td:
        work = Path(td)
        for p in (ROOT / "src" / "qtrade").rglob("*.py"):
            dest = work / p.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
        subprocess.run(["git", "apply", str(ROOT / SCENARIO)], cwd=td, check=True)
        if year == "2025":
            path = PLAN / "engine_2025.patch"
            checked(path, PATCH)
            subprocess.run(
                [
                    "git",
                    "apply",
                    "--include=src/qtrade/execution/historical_account.py",
                    "--include=src/qtrade/risk/research_rules.py",
                    str(path),
                ],
                cwd=td,
                check=True,
            )
        env = os.environ.copy()
        for key in (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            env[key] = "1"
        env.update(PYTHONPATH=os.pathsep.join([str(work / "src"), str(ROOT)]), QTRADE_STAGE=td)
        subprocess.run(
            [sys.executable, "-B", "-m", "scripts.study_elastic_market", year, mode, "offline"],
            cwd=ROOT,
            env=env,
            check=True,
        )
    h.verify_reference()


def targets(plan: dict) -> dict:
    result = {}
    for day, codes in plan.items():
        for c in codes:
            result.setdefault(c, []).append(day)
    return result


def relevant(c: str, ex: str, days: list, picks: dict) -> bool:
    # Every 10 sessions the roster is refreshed. Cover the next 32 sessions
    # after each target; a separate ledger check prohibits any uncovered claim.
    return any(0 < days.index(ex) - days.index(t) <= 32 for t in picks.get(c, []))


def payment(c: str, ex: str, event: dict, hashes: dict) -> dict:
    path = OUT / "payments" / f"{c}_{ex[:4]}.json.gz"
    meta = s.m.read(path)
    hashes[path.name] = s.fingerprint(path)
    rows = [dict(zip(meta["fields"], r, strict=True)) for r in meta["rows"]]
    matched = [r for r in rows if r["dividOperateDate"] == ex]
    if len(matched) != 1 or meta["code"] != c or meta["year"] != ex[:4]:
        raise ValueError(f"Missing or ambiguous rights {c}:{ex}")
    return distribution(
        c,
        dict(
            SECURITY_CODE=c[3:],
            EX_DIVIDEND_DATE=ex,
            EQUITY_RECORD_DATE=event["record"],
            NOTICE_DATE=event["notice"],
            PRETAX_BONUS_RMB=event["cash"] * 10,
            BONUS_RATIO=event["bonus"] * 10,
            IT_RATIO=event["cap"] * 10,
        ),
        matched[0],
    )


def market_year(year: str, signals: dict) -> tuple:
    names, calendar, p = s.prices()
    events, _, _, bad = s.actions(names, calendar, p)
    plan = signals["plan"]
    trading = [d for d in calendar if d.startswith(year)]
    if (
        len(trading) != (243 if year == "2025" else 242)
        or list(plan) != s.clock(year, calendar)
        or h.base.reserve_exit(trading, plan) != plan
        or any(h.base.top(pd.Series(score)) != plan[d] for d, score in signals["scores"].items())
    ):
        raise ValueError("Ranking or calendar drift")
    start = calendar.index(trading[0])
    days = calendar[start - 1 : start + len(trading)]
    picks = targets(plan)
    ids = {c: names.index(c) for c in sorted(picks)}
    ends = {c: t for c, t in s.endings().items() if c in picks and t <= trading[-1]}
    hashes = {}
    active = verify(
        [
            payment(c, ex, e, hashes)
            for (c, ex), e in events.items()
            if ex.startswith(year) and relevant(c, ex, calendar, picks)
        ],
        calendar,
    )
    tape = {}
    unchecked = set()
    for j, d in enumerate(days, start - 1):
        rows = tape[d] = {}
        for c, i in ids.items():
            if d < picks[c][0] or ends.get(c, "9999") <= d:
                continue
            if (c, d) not in active and ((c, d) in events or bad[i, j]):
                if relevant(c, d, calendar, picks):
                    raise ValueError(f"Unreviewed reference reset {c}:{d}")
                unchecked.add((c, d))
            x = p[i, j]
            if not (
                np.isfinite(x[[0, 3, 4, 7, 8]]).all()
                and min(x[0], x[3], x[4]) > 0
                and x[7] in (0, 1)
                and x[8] in (0, 1)
            ):
                raise ValueError(f"Missing quote {c}:{d}")
            if x[7] == 0:
                x = x.copy()
                x[5:7] = 0
            elif not (np.isfinite(x).all() and min(x[5:7]) > 0):
                raise ValueError(f"Ambiguous activity {c}:{d}")
            rows[c] = s.row(c, d, x)
    observed = np.isfinite(p[:, start : start + len(trading), 7])
    sysmeta = dict(
        payments=hashes,
        covered_events=len(active),
        targets=len(picks),
        observed=int(observed.any(axis=1).sum()),
        annual_bars=int(observed.sum()),
        coverage={i["date"]: dict(n=i["scored"]) for i in signals["observed"]},
    )
    return (days, None, tape, None, active, ends, None), trading, unchecked, sysmeta


def check_rights(ledger: dict, unchecked: set) -> None:
    held = {}
    by_day = {}
    for e in ledger["journal"]:
        by_day.setdefault(e["date"], []).append(e)
    for mark in ledger["marks"]:
        d = mark["date"]
        if any(q and (c, d) in unchecked for c, q in held.items()):
            raise ValueError("Unverified entitlement after delayed sale on " + d)
        for e in by_day.get(d, []):
            c = e["code"]
            if e["kind"] == "fill":
                if (c, d) in unchecked:
                    raise ValueError("Unverified ex-date fill " + c + ":" + d)
                held[c] = held.get(c, 0) + e["quantity"] * (1 if e["side"] == "buy" else -1)
            elif e["kind"] == "ex_entitlement":
                held[c] += e["whole_shares"]
            elif e["kind"] == WRITE_OFF:
                held[c] = 0
    if any(held.values()):
        raise ValueError("Open position in audit")


def offline(year: str, mode: str) -> None:
    h.limits()
    h.pa.set_cpu_count(1)
    h.pa.set_io_thread_count(1)
    start = time.monotonic()
    from qtrade.execution import historical_account
    from qtrade.risk import research_rules

    tmp = Path(os.environ["QTRADE_STAGE"]).resolve()
    if not all(
        Path(m.__file__).resolve().is_relative_to(tmp)
        for m in (batch_swing, size_diversification, research_rules, historical_account)
    ):
        raise RuntimeError("Use isolated engine")
    h.verify_reference()
    folder = OUT / year
    meta = dict(
        year=year,
        model="elastic",
        refit=False,
        previous="NO_GO",
        max_starts=1,
        weights=h.cross.WEIGHTS,
        rule=WRITE_OFF,
        initial=3500000,
        extension=PATCH if year == "2025" else None,
        files=h.cross.fingerprint(
            ["scripts/study_elastic_market.py", "scripts/study_elastic_combined.py", SCENARIO]
        ),
    )
    source = s.frozen()[year]
    src, trading, unchecked, audit = market_year(year, source)
    meta.update(audit)
    dates = list(source["plan"])
    if mode == "lock":
        folder.mkdir(parents=True, exist_ok=False)
        digest = h.base.archive(folder / "signals.json.gz", source)
        _write_new(folder / "registration.json", meta | dict(signals=digest))
        print(year, "locked", audit["targets"], audit["covered_events"], audit["observed"])
    else:
        reg = json.loads((folder / "registration.json").read_bytes())
        if any(reg[k] != v for k, v in meta.items()):
            raise ValueError("Changed registration")
        signals = json.loads(gzip.decompress(checked(folder / "signals.json.gz", reg["signals"])))
        if signals != source:
            raise ValueError("Market scores changed")
        plan = signals["plan"]
        if list(plan) != dates or any(
            h.base.top(pd.Series(s)) != plan[d] for d, s in signals["scores"].items()
        ):
            raise ValueError("Changed signal plan")
        if mode == "run":
            days, _, tape, _, active, ends, _ = src
            _write_new(folder / "started.json", meta | dict(signals=reg["signals"]))
            stats, ledger = batch_swing.batch_replay(
                tape, list(active.values()), ends, days, trading, plan, write_off=write_off
            )
            digest = h.base.archive(folder / "elastic.json.gz", dict(stats=stats, ledger=ledger))
            _write_new(folder / "receipt.json", dict(sha256=digest))
        elif mode != "verify":
            raise ValueError("Unknown action")
        digest = json.loads((folder / "receipt.json").read_bytes())["sha256"]
        obj = json.loads(gzip.decompress(checked(folder / "elastic.json.gz", digest)))
        result = settle(obj, src, trading, plan)
        check_rights(obj["ledger"], unchecked)
        doc = dict(annual=result, sha256=digest, signals=reg["signals"])
        if mode == "run":
            _write_new(folder / "summary.json", doc)
        if json.loads((folder / "summary.json").read_bytes()) != doc:
            raise ValueError("Settlement changed")
        print(
            {k: result[k] for k in ("return", "drawdown", "net", "sharpe", "writeoffs", "exposure")}
        )
    print(year, mode, h.usage(start), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[3] == "offline":
        offline(*sys.argv[1:3])
    else:
        stage(*sys.argv[1:])
