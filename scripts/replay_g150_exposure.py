"""Run each Phase 23 account once, in the isolated Phase 21 rebalance workspace."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

from scripts import seal_g150_exposure as sealed
from scripts import verify_g150_exposure as evidence
from scripts.seal_g150_exposure import (
    OUT,
    PIN,
    PLAN,
    SEALED,
    base,
    checked,
    fingerprint,
    prev,
    r,
    rule,
    save,
    usage,
)

TARGET = "064b3fc6e76c4cb75f73519f55dda36699ea489b33a0ad2be9d1cc90ecb9d935"
BOOKS = OUT / "replay"
CELLS = {f"{y}/{a}" for y in ("2024", "2025", "2026") for a in rule.ARMS[1:]}


def inputs() -> tuple:
    checked(PLAN, PIN)
    targets = json.loads(checked(SEALED / "targets.json", TARGET).read_text())
    for p in (Path(sealed.__file__), Path(rule.__file__)):
        checked(p, targets["code"][p.name])
    for name, h in targets["files"].items():
        checked(SEALED / name, h)
    old = base.inputs()
    plans = targets["plans"]
    if (
        targets["plan"] != PIN
        or targets["origin"] != base.ESTIMATES
        or targets["baseline"] != prev.AUDIT
        or {y: v["equal"] for y, v in plans.items()} != old["plans"]
    ):
        raise ValueError("Different study")
    audit = json.loads(checked(base.BOOKS / "audit.json", prev.AUDIT).read_text())
    sources = json.loads(checked(base.BOOKS / "lock.json", audit["lock"]).read_text())["sources"]
    return plans, old, audit, sources


def equal_weights(plan: dict) -> dict:
    return {d: dict.fromkeys(names, 0.04) for d, names in plan.items() if names}


def replay(y: str, arm: str, prepared: tuple, weights: dict, proof: dict) -> str:
    from qtrade.backtest import batch_swing, size_diversification

    args, unknown, detail = prepared
    tape, actions, _, _, days, plan = args
    dest = BOOKS / y / arm
    dest.mkdir(parents=True, exist_ok=False)
    start = save(dest / "start.json", dict(year=y, arm=arm, lock=proof, inputs=detail))
    try:
        stats, book = batch_swing.batch_replay(
            *args, caps=dict.fromkeys(weights, 0.8), weights=weights
        )
        ledger = save(dest / "ledger.json", book)
        if (
            "invalid" in stats
            or book["schedule"] != plan
            or book["weights"] != weights
            or book["caps"] != dict.fromkeys(weights, "0.8")
        ):
            raise ValueError(str(stats.get("invalid", "Schedule mismatch")))
        unpaid, alerts = r.old.rh.base.reconcile(book, actions, unknown)
        if alerts:
            raise ValueError(f"Unverified distribution: {alerts}")
        stats.update(
            unpaid=unpaid, alerts=alerts, total_cost=round(sum(stats["costs"].values()), 2)
        )
        ex = {(e["code"], e["ex_date"]) for e in actions}
        stats["audit"] = size_diversification.audit(book, stats, tape, ex, 20)
        r.old.metrics.check_metrics(book["marks"], days, stats)
        stats["status"] = "reconciled"
        summary = save(dest / "summary.json", stats)
        print(y, arm, stats["return"], stats["drawdown"], stats["exposure"], flush=True)
        return save(dest / "receipt.json", dict(start=start, ledger=ledger, summary=summary))
    except Exception as exc:
        save(dest / "failed.json", dict(start=start, error=repr(exc)))
        raise


def prepare(data: tuple, plan: dict, y: str, arm: str) -> tuple:
    row = None
    if arm == "dual" and y in ("2025", "2026"):
        data = evidence.verify(data, y)
        row = evidence.dividend(y)
    panel, events, listed, proof = data
    args, unknown, detail = r.old.rh.prepare(panel, events, listed, plan, y)
    if row:
        (action,) = (e for e in args[1] if (e["code"], e["ex_date"]) == (row["code"], row["ex"]))
        if action["cash_pay_date"] not in (None, row["payment"]) or row["payment"] not in args[-2]:
            raise ValueError("Inconsistent payment")
        action["cash_pay_date"] = row["payment"]
        detail["distributions"][row["code"] + ":" + row["ex"]]["payment"] = row["payment"]
    detail["rights_proof"] = proof
    return args, unknown, detail


def run(cells: set[str], *, launch: bool = False) -> None:
    from qtrade.backtest import batch_swing, g150_rebalance

    r.old.limits()
    start = time.monotonic()
    plans, _, _, sources = inputs()
    if not cells or not cells <= CELLS or base.engine() != sources:
        raise ValueError("Wrong study, cell or engine")
    if launch and any((BOOKS / c).exists() for c in cells):
        raise FileExistsError("No rerun allowed")
    proof = dict(
        plan=PIN,
        baseline=prev.AUDIT,
        targets=TARGET,
        engine=sources,
        runner=fingerprint(Path(__file__)),
        notices=evidence.NOTICES,
        evidence=fingerprint(Path(evidence.__file__)),
    )
    for y, arms in plans.items():
        if not any(c.startswith(y + "/") for c in cells):
            continue
        data = r.annual(y)
        for arm in rule.ARMS[1:]:
            key = y + "/" + arm
            if key not in cells:
                continue
            plan = arms[arm]
            weights = equal_weights(plan)
            g150_rebalance.validate(plan, weights)
            if list(plan) != list(arms["equal"]):
                raise ValueError("New calendar")
            prepared = prepare(data, plan, y, arm)
            days = prepared[0][-2]
            if len(days) != r.old.COUNTS[y] or batch_swing.reserve_exit(days, plan) != plan:
                raise ValueError("Exit or trading days changed")
            print("ready", key, len(prepared[0][1]), usage(start), flush=True)
            if launch:
                print(
                    "receipt",
                    key,
                    replay(y, arm, prepared, weights, proof),
                    usage(start),
                    flush=True,
                )
            del prepared
        del data
        gc.collect()
