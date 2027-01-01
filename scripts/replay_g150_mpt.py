"""Stage only the budget/rebalance patch, then check or run nine historical cells."""

from __future__ import annotations

import gc
import importlib
import json
import os
import subprocess
import time
from pathlib import Path

from scripts.study_g150_mpt import (
    BOOKS,
    PIN,
    PLAN,
    RISK,
    checked,
    fingerprint,
    r,
    risk,
    save,
    usage,
)

ESTIMATES = "3162d18cfbe75eca1630a48b51bfc47b5b676d56608b1490885cd91b614f7c61"
PATCH = PLAN.with_name("rebalance.patch")
PATCHED = {
    "batch_swing.py": "724f66a9a5ed2ebafaeed1c8483f158165759619c547c570edd3a08d1b5650cd",
    "size_diversification.py": "3e56015c48d3d392c5b40badd4faea3b5bc5bdf90b591a011ca00a2198b1958e",
}


def engine() -> dict:
    from qtrade.backtest import batch_swing, g150_rebalance, size_diversification

    work = Path(os.environ["HOLDOUT_ROOT"]).resolve()
    sources = r.ledger.engine_proof()
    if work == PLAN.parents[2].resolve() or not Path(
        g150_rebalance.__file__
    ).resolve().is_relative_to(work):
        raise ValueError("Only in a staged historical workspace")
    subprocess.run(["git", "apply", str(PATCH)], cwd=work, check=True)
    for module in (batch_swing, size_diversification):
        p = Path(module.__file__)
        checked(p, PATCHED[p.name])
        importlib.reload(module)
    return dict(
        original=sources,
        patched=PATCHED,
        extra={
            p.name: fingerprint(p)
            for p in (
                PATCH,
                Path(__file__),
                Path(g150_rebalance.__file__),
                Path(r.__file__),
                Path(r.old.rh.__file__),
            )
        },
    )


def inputs() -> dict:
    checked(PLAN, PIN)
    proof = json.loads(checked(RISK / "audit.json", ESTIMATES).read_text())
    if proof["plan"] != PIN or proof["source"] != r.PREDICTION:
        raise ValueError("Incorrect scope")
    for name, h in proof["files"].items():
        checked(RISK / name, h)
    for mod in (risk, importlib.import_module("scripts.study_g150_mpt")):
        path = Path(mod.__file__)
        checked(path, proof["code"][path.name])
    data = json.loads((RISK / "targets.json").read_text())
    if data["plans"] != {y: item["G150"] for y, item in r.plans().items()}:
        raise ValueError("Roster mismatch")
    return data


def replay(year: str, arm: str, lock: str, prepared: tuple, weights: dict) -> str:
    from qtrade.backtest import batch_swing as b
    from qtrade.backtest import size_diversification as a

    args, unknown, proof = prepared
    tape, events, _, _, days, plan = args
    dest = BOOKS / year / arm
    dest.mkdir(parents=True, exist_ok=False)
    start = save(dest / "start.json", dict(year=year, arm=arm, lock=lock, proof=proof))
    try:
        stats, book = b.batch_replay(*args, caps={d: 0.8 for d in weights}, weights=weights)
        ledger = save(dest / "ledger.json", book)
        if "invalid" in stats or book["schedule"] != plan or book["weights"] != weights:
            raise ValueError(str(stats.get("invalid", "Schedule mismatch")))
        unpaid, alerts = r.old.rh.base.reconcile(book, events, unknown)
        if alerts:
            raise ValueError(f"Unverified distribution {alerts}")
        stats.update(
            unpaid=unpaid, alerts=alerts, total_cost=round(sum(stats["costs"].values()), 2)
        )
        ex = {(e["code"], e["ex_date"]) for e in events}
        stats["audit"] = a.audit(book, stats, tape, ex, 20)
        r.old.metrics.check_metrics(book["marks"], days, stats)
        stats["status"] = "reconciled"
        summary = save(dest / "summary.json", stats)
        print(year, arm, stats["return"], stats["drawdown"], flush=True)
        return save(dest / "receipt.json", dict(start=start, ledger=ledger, summary=summary))
    except Exception as exc:
        save(dest / "failed.json", dict(start=start, error=repr(exc)))
        raise


def run(preflight: bool = True) -> None:
    from qtrade.backtest import batch_swing as b
    from qtrade.backtest import g150_rebalance as reb

    r.old.limits()
    start = time.monotonic()
    if BOOKS.exists():
        raise FileExistsError(BOOKS)
    data = inputs()
    sources = engine()
    if not preflight:
        BOOKS.mkdir(exist_ok=False)
        lock = save(BOOKS / "lock.json", dict(plan=PIN, risk=ESTIMATES, sources=sources))
    receipts = {}
    for year, plan in data["plans"].items():
        panel, events, listed, proof = r.annual(year)
        prepared = r.old.rh.prepare(panel, events, listed, plan, year)
        args, unknown, detail = prepared
        detail["rights_proof"] = proof
        days = args[-2]
        if len(days) != r.old.COUNTS[year] or b.reserve_exit(days, plan) != plan:
            raise ValueError("Not the original year")
        print(year, len(days), len(args[1]), len(unknown), usage(start), flush=True)
        for arm in risk.ARMS:
            weights = data["weights"][year][arm]
            reb.validate(plan, weights)
            if not preflight:
                receipts[year + "/" + arm] = replay(year, arm, lock, prepared, weights)
        del panel, events, listed, prepared, args, unknown, detail
        gc.collect()
    if not preflight:
        if len(receipts) != 9:
            raise ValueError("Incomplete")
        print(save(BOOKS / "audit.json", dict(lock=lock, receipts=receipts, usage=usage(start))))
