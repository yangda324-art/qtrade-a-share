"""Phase 24 sealed replay batches. A launch never overwrites an existing account."""

from __future__ import annotations

import csv
import gc
import json
import time
from pathlib import Path

from qtrade.data import research_differential_rights as rights
from scripts import evaluate_g150_interaction as ev
from scripts.replay_g150_exposure import base, equal_weights, prev
from scripts.study_g150_interaction import (
    OUT,
    PIN,
    PLAN,
    checked,
    fingerprint,
    model,
    r,
    save,
    usage,
)

PREDICTION = "0f453756c063a4e2372bcab4436e943e2750acd48d20759898eb4335348ea566"
BOOKS = OUT / "replay"
NOTICE = "1af3564fb49c1a81d5d9bd8e42e93232ed52610cc579df820a041625e19ec2e5"
WAITING = {"2026/main", "2026/cross"}
READY = {f"{y}/{a}" for y in ("2024", "2025", "2026") for a in model.ARMS[1:]} - WAITING


def inputs() -> tuple:
    targets = ev.inputs()
    prediction = json.loads(checked(ev.PRED / "audit.json", PREDICTION).read_text())
    if prediction["source"] != ev.LOCK:
        raise ValueError("Wrong forecast")
    for n, h in prediction["files"].items():
        checked(ev.PRED / n, h)
    data = base.inputs()
    if data["plans"] != {y: arms["G150"] for y, arms in targets["plans"].items()}:
        raise ValueError("G150 base mismatch")
    receipt = json.loads(checked(base.BOOKS / "audit.json", prev.AUDIT).read_text())
    sources = json.loads(checked(base.BOOKS / "lock.json", receipt["lock"]).read_text())["sources"]
    return targets["plans"], data, receipt, sources


def account(key: str, prepared: tuple, lock: dict) -> str:
    from qtrade.backtest import batch_swing, size_diversification

    args, unknown, proof = prepared
    tape, actions, _, _, days, plan = args
    w = equal_weights(plan)
    folder = BOOKS / key
    folder.mkdir(parents=True, exist_ok=False)
    start = save(folder / "start.json", dict(key=key, inputs=proof, lock=lock))
    try:
        stats, book = batch_swing.batch_replay(*args, caps=dict.fromkeys(w, 0.8), weights=w)
        ledger = save(folder / "ledger.json", book)
        if (
            "invalid" in stats
            or book["schedule"] != plan
            or book["weights"] != w
            or book["caps"] != dict.fromkeys(w, "0.8")
        ):
            raise ValueError(str(stats.get("invalid", "Changed plan")))
        recv, alerts = r.old.rh.base.reconcile(book, actions, unknown)
        if alerts:
            raise ValueError(f"Unverified action {alerts}")
        stats.update(unpaid=recv, alerts=alerts, total_cost=round(sum(stats["costs"].values()), 2))
        ex = {(e["code"], e["ex_date"]) for e in actions}
        stats["audit"] = size_diversification.audit(book, stats, tape, ex, 20)
        r.old.metrics.check_metrics(book["marks"], days, stats)
        stats["status"] = "reconciled"
        summary = save(folder / "summary.json", stats)
        print(key, stats["return"], stats["drawdown"], flush=True)
        return save(folder / "receipt.json", dict(start=start, ledger=ledger, summary=summary))
    except Exception as exc:
        save(folder / "failed.json", dict(start=start, error=repr(exc)))
        raise


def run(cells: set[str], *, launch: bool = False) -> None:
    from qtrade.backtest import batch_swing, g150_rebalance

    r.old.limits()
    start = time.monotonic()
    plans, _, _, sources = inputs()
    if cells not in (READY, WAITING) or base.engine() != sources:
        raise ValueError("Unapproved cells or execution source")
    batch = "first" if cells == READY else "second"
    if launch and any((BOOKS / key).exists() for key in cells):
        raise FileExistsError("Refusing duplicate launch")
    lock = dict(
        plan=PIN,
        baseline=prev.AUDIT,
        targets=ev.LOCK,
        engine=sources,
        prediction=PREDICTION,
        runner=fingerprint(Path(__file__)),
    )
    receipts = {}
    for year, arms in plans.items():
        if not any(k.startswith(year + "/") for k in cells):
            continue
        panel, events, listed, proof = r.annual(year)
        if cells == WAITING:
            with checked(PLAN.with_name("notice.csv"), NOTICE).open(encoding="utf-8") as stream:
                (row,) = csv.DictReader(stream)
            if row["listing"] != row["ex"] or listed.get((row["code"], row["ex"])) != row["notice"]:
                raise ValueError("Transfer listing not verified")
            panel, extra = rights.verified(panel, events, [row])
            proof = [*proof, *extra]
            lock["notice"] = NOTICE
            print(extra, flush=True)
        for a in model.ARMS[1:]:
            key = year + "/" + a
            if key not in cells:
                continue
            plan = arms[a]
            g150_rebalance.validate(plan, equal_weights(plan))
            prepared = r.old.rh.prepare(panel, events, listed, plan, year)
            prepared[2]["rights_proof"] = proof
            days = prepared[0][-2]
            if (
                list(plan) != list(arms["G150"])
                or len(days) != r.old.COUNTS[year]
                or batch_swing.reserve_exit(days, plan) != plan
            ):
                raise ValueError("Calendar mismatch")
            print(key, len(prepared[0][1]), usage(start), flush=True)
            if launch:
                try:
                    receipts[key] = account(key, prepared, lock)
                except ValueError as exc:
                    print(key, repr(exc), flush=True)
                    receipts[key] = fingerprint(BOOKS / key / "failed.json")
            del prepared
        del panel, events, listed
        gc.collect()
    if launch:
        print(
            save(BOOKS / (batch + ".json"), dict(lock=lock, receipts=receipts, usage=usage(start)))
        )
