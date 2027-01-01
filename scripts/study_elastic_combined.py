"""Frozen Elastic Net on two disjoint A-share universes ranked as one. Offline only."""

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
from qtrade.execution.historical_account import number
from qtrade.execution.historical_swing import SwingAccount
from scripts import audit_elastic_holdout as first
from scripts import audit_elastic_transfer as second
from scripts import study_elastic_history as h
from scripts.holdout_workspace import PATCH, PLAN, ROOT, checked
from scripts.stress_elastic_history import READY_HASH
from scripts.study_core_screen import _write_new

NAME = "ashare_elastic_combined_v1"
OUT = h.OUT.parent / NAME
SCENARIO = f"research/{NAME}/account.patch"
PIN = "28310619bb321bf4c57df15f4830e16fdced6999ac458dfe58d66d9bf8fd4fa9"
YEARS = ("2023", "2024", "2025")
SOURCES = (
    (
        first,
        "0d0fa897cf8bd4bf125f5172bca8158d751d5992c3b2cf551b735c18685f2c78",
        "9f201f4c55fcc7aaefef76f5b59800e2aaf1809763b1ff79a34a299e4f992f9a",
    ),
    (
        second,
        "221c9db16af4bc964fc5911efcbf5f1d23c71fdb184b91b6e2e6d35f752022e8",
        "58faf0094b9afa83e5539166284afac04d0b2245fb2c1100bbac5c192efe00c4",
    ),
)
WRITE_OFF = "delisting_zero_recovery"


def write_off(account: SwingAccount, code: str, prior: dict, ending: str) -> None:
    """Remove the last marked claim on its verified end date, with no fill or proceeds."""
    qty = account.quantity(code)
    if (
        account.day != ending
        or prior["vendor_code"] != code
        or prior["session_date"] >= ending
        or qty <= 0
        or number(prior["close"]) <= 0
        or any(c["action"].code == code and not c["paid"] for c in account.claims.values())
        or any(f["code"] == code for f in account.fractions)
    ):
        raise ValueError("Unexpected delisting, unsettled rights, or bad mark")
    cycle = account.cycles[account.active_cycles.pop(code)]
    cycle["closed"] = ending
    del account.lots[code]
    account.journal.append(
        dict(
            kind=WRITE_OFF,
            date=ending,
            code=code,
            quantity=qty,
            last_value=str(qty * number(prior["close"])),
            cash=0,
            fee=0,
            recovery=0,
        )
    )


def stage(year: str, mode: str) -> None:
    if year not in YEARS or mode not in ("lock", "run", "verify"):
        raise ValueError("Year and lock/run/verify required")
    h.verify_reference()
    checked(ROOT / SCENARIO, PIN)
    with tempfile.TemporaryDirectory(prefix="elastic_combined_") as td:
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
            [sys.executable, "-B", "-m", "scripts.study_elastic_combined", year, mode, "offline"],
            cwd=ROOT,
            env=env,
            check=True,
        )
    h.verify_reference()


def history(year: str) -> tuple:
    """Load separately audited data, not the prior account holdings or aggregate returns."""
    if year == "2025":
        sources = []
        for reader, pin, digest in SOURCES:
            evidence = json.loads(checked(reader.OUT / "readiness.json", pin))
            folder = reader.OUT / "run"
            locked = json.loads(checked(folder / "summary.json", digest))["signals"]
            src, trading, audit = reader.data()
            if evidence["audit"] != audit or evidence["engine"] != PATCH or evidence["refit"]:
                raise ValueError("Holdout inputs changed")
            sources.append((src, trading, folder, locked))
        return tuple(sources)
    proof = json.loads(checked(h.OUT / "ready.json", READY_HASH))
    if h.cross.fingerprint(h.CODE) != proof["settings"]["files"]:
        raise ValueError("Historical loader drift")
    folder = h.OUT.parent / h.ARCHIVES[year]
    old_file, old_hash = {
        "2023": (
            "prediction.json",
            "f904aa93accf880a3595acd16389b4123dc15ab32ddefdf297ee8a8e7d8a18fe",
        ),
        "2024": (
            "summary.json",
            "22e110266e414d3aafca679e18bddeaa8422016b219755c788f110c1474b790d",
        ),
    }[year]
    old_digest = json.loads(checked(folder / old_file, old_hash))["signals"]
    original, _ = h.cross.source_data()
    trading = [d for d in original[0] if d[:4] == year]
    start = original[0].index(trading[0]) - 240
    # Trim before opening the second feed. No daily data beyond the current year is scored.
    days = original[0][start : start + 240 + len(trading)]
    _, caps, tape, _, active, ends, draw = original
    old = (
        days,
        {d: cap for d, cap in caps.items() if d[:4] == year},
        {d: tape[d] for d in days},
        None,
        {k: v for k, v in active.items() if days[0] <= k[1] <= days[-1]},
        {c: d for c, d in ends.items() if d <= days[-1]},
        draw,
    )
    del original, tape
    new, clock, audit = h.load(year)
    ev = proof["proof"][year]
    if audit != ev["audit"]:
        raise ValueError("New cohort inputs changed")
    return (old, trading, folder, old_digest), (new, clock, h.OUT / year, ev["signals"])


def scores(src: tuple, days: list[str], dates: list[str], w: pd.Series) -> dict:
    _, caps, tape, _, active, _, _ = src
    result = {}
    for d in dates[:-1:2]:
        i = days.index(d)
        if i < 240:
            raise ValueError("Insufficient trailing observations")
        x, _ = h.base.prior._matrix(days[i - 240 : i + 1], caps[d], tape, active)
        x = x[list(h.base.COLUMNS)]
        if (
            not x.index.is_unique
            or not np.isfinite(x.to_numpy()).all()
            or not np.allclose(x.mean(), 0, atol=1e-10)
            or not np.allclose(x.std(ddof=0), 1, atol=1e-10, rtol=0)
        ):
            raise ValueError("Unusable design")
        result[d] = x @ w
    return result


def names(src: tuple) -> set:
    return set(src[2][src[0][0]]) | set(src[5])


def disjoint(left: set, right: set) -> None:
    if len(left) != 200 or len(right) != 200 or left & right:
        raise ValueError("Expected disjoint 200-stock rosters")


def merged(year: str, reproduce: bool) -> tuple:
    weights, _ = h.cross.locks()
    w = weights["elastic"]
    pools = history(year)
    (a, trading, _, _), (b, other, _, _) = pools
    left, right = names(a), names(b)
    disjoint(left, right)
    days = a[0]
    if (
        trading != other
        or days[240:] != trading
        or b[0][-len(days) :] != days
        or days != sorted(set(days))
        or len(trading) != (243 if year == "2025" else 242)
    ):
        raise ValueError("Calendar mismatch")
    i = days.index({"2023": "2023-01-10", "2024": "2024-01-02", "2025": "2025-01-02"}[year])
    dates = days[i : i + 221 : 10]
    verified = []
    for src, _, folder, digest in pools:
        archived = json.loads(gzip.decompress(checked(folder / "signals.json.gz", digest)))
        if list(archived["plans"]["elastic"]) != dates or list(archived["scores"]) != dates[:-1:2]:
            raise ValueError("Reference ranking clock changed")
        reference = {d: pd.Series(v["elastic"]) for d, v in archived["scores"].items()}
        if reproduce:
            for d, s in scores(src, days, dates, w).items():
                if (
                    set(s.index) != set(reference[d].index)
                    or not np.allclose(s, reference[d].loc[s.index], rtol=0, atol=1e-10)
                    or h.base.top(s) != archived["plans"]["elastic"][d]
                ):
                    raise ValueError(f"Cannot reproduce {folder.name} {d}")
        verified.append(reference)
    for src, cohort in [(a, left), (b, right)]:
        if (
            any(not set(src[2][d]) <= cohort for d in days)
            or any(not set(src[1][d]) <= cohort for d in dates)
            or any(c not in cohort for c, _ in src[4])
        ):
            raise ValueError("Unexpected ticker")
    caps = {d: a[1][d] | b[1][d] for d in dates}
    tape = {d: a[2][d] | b[2][d] for d in days}
    actions = {k: v for k, v in (a[4] | b[4]).items() if days[0] <= k[1] <= days[-1]}
    src = (days, caps, tape, None, actions, a[5] | b[5], left)
    return src, trading, dates, verified, w


def freeze(
    src: tuple, trading: list, dates: list, refs: list, w: pd.Series, folder: Path, meta: dict
) -> None:
    days, _, tape, _, _, _, left = src
    joint = scores(src, days, dates, w)
    blocks = {}
    for d, s in joint.items():
        if set(s.index) != set(refs[0][d].index) | set(refs[1][d].index):
            raise ValueError("Changed eligible universe at " + d)
        blocks[d] = s.to_frame("elastic")
    plan = h.base.basket(dates, blocks, "elastic")
    if (
        list(plan) != dates
        or len(dates) != 23
        or plan[dates[-1]]
        or any(h.base.top(s) != plan[d] for d, s in joint.items())
        or h.base.reserve_exit(trading, plan) != plan
    ):
        raise ValueError("Unexpected basket or clock")
    h.cross.rights_check({"combined": {"elastic": plan}})
    folder.mkdir(parents=True, exist_ok=False)
    digest = h.base.archive(
        folder / "signals.json.gz",
        dict(plan=plan, scores={d: s.to_dict() for d, s in joint.items()}),
    )
    coverage = {d: dict(n=len(s), original=len(set(plan[d]) & left)) for d, s in joint.items()}
    counts = [v["n"] for v in coverage.values()]
    _write_new(
        folder / "registration.json",
        meta
        | dict(
            signals=digest,
            coverage=coverage,
            observed=len(set().union(*(tape[d].keys() for d in trading))),
            annual_bars=sum(len(tape[d]) for d in trading),
        ),
    )
    print(
        "Verified 22 reference score sets; locked 11 joint rankings:",
        min(counts),
        max(counts),
        digest,
    )


def settle(obj: dict, src: tuple, trading: list[str], plan: dict) -> dict:
    days, _, tape, _, actions, ends, _ = src
    ledger = obj["ledger"]
    if ledger["schedule"] != plan or "invalid" in obj["stats"]:
        raise ValueError(obj["stats"].get("invalid", "Schedule drift"))
    h.confirm_flat(trading[0][:4], ledger, json.loads((h.OUT / "review.json").read_bytes()))
    losses = []
    for e in ledger["journal"]:
        c, d = e["code"], e["date"]
        if e["kind"] == WRITE_OFF:
            prior = days[days.index(d) - 1]
            if (
                ends.get(c) != d
                or e["recovery"]
                or number(e["last_value"]) != e["quantity"] * number(tape[prior][c]["close"])
            ):
                raise ValueError("Unverified write-off")
            losses.append(e)
        elif e["kind"] == "fill" and c in ends and d >= ends[c]:
            raise ValueError("Post-delisting fill")
    result = h.base.settle_year(obj, trading, tape, set(actions))
    result["audit"].pop("concentration")
    result["writeoffs"] = losses
    return result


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
        files=h.cross.fingerprint(["scripts/study_elastic_combined.py", SCENARIO]),
    )
    src, trading, dates, refs, w = merged(year, mode == "lock")
    if mode == "lock":
        freeze(src, trading, dates, refs, w, folder, meta)
    else:
        reg = json.loads((folder / "registration.json").read_bytes())
        if any(reg[k] != v for k, v in meta.items()):
            raise ValueError("Changed registration")
        signals = json.loads(gzip.decompress(checked(folder / "signals.json.gz", reg["signals"])))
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
