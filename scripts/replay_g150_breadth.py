"""Budget-only replay against the verified Phase 21A/B isolated engine."""

from __future__ import annotations

import gc
import importlib
import json
import os
import subprocess
import time
from decimal import Decimal
from pathlib import Path

from scripts import seal_g150_breadth as sealed
from scripts.attribute_g150_common import (
    OUT,
    PIN,
    PLAN,
    base,
    checked,
    fingerprint,
    prev,
    r,
    save,
    usage,
)

TARGET = "fe069d565f2953ef5f66936f58153ddd7935566290f6c503260a67ff5db24849"
BOOKS = OUT / "replay"
PATCH = PLAN.with_name("budget.patch")
ARM = "breadth"


def inputs() -> tuple:
    sealed.gate()
    lock = json.loads(checked(sealed.SEALED / "targets.json", TARGET).read_text())
    if (
        lock["scope"] != base.ESTIMATES
        or lock["episode"] != sealed.EPISODE_SHA
        or lock["plan"] != PIN
    ):
        raise ValueError("Wrong signal archive")
    checked(sealed.SEALED / "breadth.csv", lock["csv"])
    for mod in (sealed, sealed.breadth):
        path = Path(mod.__file__)
        checked(path, lock["code"][path.name])
    audit = json.loads(checked(base.BOOKS / "audit.json", prev.AUDIT).read_text())
    prior = json.loads(checked(base.BOOKS / "lock.json", audit["lock"]).read_text())
    return base.inputs(), lock["weights"], prior["sources"]


def engine(expected: dict) -> dict:
    from qtrade.backtest import g150_rebalance as adjust

    if base.engine() != expected:
        raise ValueError("Baseline sources changed")
    work = Path(os.environ["HOLDOUT_ROOT"]).resolve()
    subprocess.run(["git", "apply", str(PATCH)], cwd=work, check=True)
    importlib.reload(adjust)
    return {p.name: fingerprint(p) for p in (PATCH, Path(adjust.__file__), Path(__file__))}


def validate(plan: dict, targets: dict) -> None:
    from qtrade.backtest.g150_rebalance import validate as validate_schedule

    validate_schedule(plan, targets["weights"])
    if set(targets["caps"]) != set(targets["weights"]):
        raise ValueError("Wrong budget dates")
    for day, cap in targets["caps"].items():
        row = targets["weights"][day]
        if cap not in (0.6, 0.8) or any(
            Decimal(str(x)) * 20 != Decimal(str(cap)) for x in row.values()
        ):
            raise ValueError("Budget not consistent with weights")


def replay(year: str, lock: str, targets: dict, prepared: tuple) -> str:
    from qtrade.backtest import batch_swing, size_diversification

    args, unknown, proof = prepared
    tape, events, _, _, days, plan = args
    dest = BOOKS / year
    dest.mkdir(exist_ok=False)
    start = save(dest / "start.json", dict(year=year, arm=ARM, lock=lock, proof=proof))
    try:
        stats, book = batch_swing.batch_replay(*args, **targets)
        ledger = save(dest / "ledger.json", book)
        if (
            "invalid" in stats
            or book["schedule"] != plan
            or book["weights"] != targets["weights"]
            or book["caps"] != {k: str(v) for k, v in targets["caps"].items()}
        ):
            raise ValueError(str(stats.get("invalid", "Unexpected target schedule")))
        unpaid, alerts = r.old.rh.base.reconcile(book, events, unknown)
        if alerts:
            raise ValueError(f"Unverified distribution: {alerts}")
        stats.update(
            unpaid=unpaid, alerts=alerts, total_cost=round(sum(stats["costs"].values()), 2)
        )
        ex = {(e["code"], e["ex_date"]) for e in events}
        stats["audit"] = size_diversification.audit(book, stats, tape, ex, 20)
        r.old.metrics.check_metrics(book["marks"], days, stats)
        stats["status"] = "reconciled"
        summary = save(dest / "summary.json", stats)
        print(year, stats["return"], stats["drawdown"], stats["exposure"], flush=True)
        return save(dest / "receipt.json", dict(start=start, ledger=ledger, summary=summary))
    except Exception as exc:
        save(dest / "failed.json", dict(start=start, error=repr(exc)))
        raise


def run(preflight: bool = True) -> None:
    from qtrade.backtest import batch_swing

    r.old.limits()
    if BOOKS.exists():
        raise FileExistsError(BOOKS)
    start = time.monotonic()
    data, signals, sources = inputs()
    update = engine(sources)
    for y, plan in data["plans"].items():
        validate(plan, signals[y])
    if not any(0.6 in t["caps"].values() for t in signals.values()):
        raise ValueError("Identical to baseline")
    if not preflight:
        BOOKS.mkdir(exist_ok=False)
        lock = save(
            BOOKS / "lock.json", dict(baseline=prev.AUDIT, signals=TARGET, plan=PIN, engine=update)
        )
    receipts = {}
    for y, plan in data["plans"].items():
        panel, events, listed, proof = r.annual(y)
        prepared = r.old.rh.prepare(panel, events, listed, plan, y)
        prepared[2]["rights_proof"] = proof
        days = prepared[0][-2]
        if len(days) != r.old.COUNTS[y] or batch_swing.reserve_exit(days, plan) != plan:
            raise ValueError("Rebalance calendar changed")
        print(y, len(days), usage(start), flush=True)
        if not preflight:
            receipts[y] = replay(y, lock, signals[y], prepared)
        del panel, events, listed, prepared
        gc.collect()
    if not preflight:
        print(save(BOOKS / "audit.json", dict(lock=lock, receipts=receipts, usage=usage(start))))
