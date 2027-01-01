"""Replay only the archived Phase 14 heads, inside the existing isolated ledger."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from scripts import replay_funding_review as old
from scripts import study_risk_application as rights
from scripts import study_software_sector as sector
from scripts import verify_software_actions as transfers
from scripts.replay_funding_review import f, rh

ROOT = sector.OUT.parent / "ashare_software_classifier_v1"
OUT = ROOT / "replay"
AUDIT = "ba5d82ed41cd236a5ec6aa3726ca2dd79b4c795cc41b8221ac41408392d53343"


def schedules() -> dict:
    audit = json.loads(f.checked(ROOT / "audit.json", AUDIT).read_text())
    if audit["result"]["passed"] is not True or not all(audit["result"]["checks"].values()):
        raise ValueError("Prediction gate failed")
    f.checked(sector.PLAN.parent.parent / ROOT.name / "PLAN.md", audit["plan"])
    scores = json.loads(f.checked(ROOT / "lock.json", audit["lock"]).read_text())
    if scores["columns"] != ["ridge", "logistic"] or scores["plan"] != audit["plan"]:
        raise ValueError("Changed classifier arms")
    dates = sector.calendar()
    clock = json.loads(f.checked(old.OUT / "audit.json", sector.prev.prior.AUDIT).read_text())
    schedules = {}
    for year in old.COUNTS:
        record = old.OUT / year / "ridge"
        receipt = json.loads(
            f.checked(
                record / "receipt.json", clock["receipts"][year + "/ridge/receipt.json"]
            ).read_text()
        )
        start = json.loads(f.checked(record / "start.json", receipt["start"]).read_text())
        plan = start["inputs"]["schedule"]
        signals = dates.loc[dates.scheduled & dates.signal.str.startswith(year), "signal"].tolist()
        if sorted(plan)[:-1] != signals or plan[max(plan)]:
            raise ValueError("Previous schedule mismatch")
        pair = {m: {} for m in scores["columns"]}
        for day in signals:
            info = scores["signals"][day]
            with np.load(
                f.checked(ROOT / "predictions" / (day + ".npz"), info["file"]), allow_pickle=False
            ) as saved:
                codes, values = saved["codes"], saved["scores"]
            for j, m in enumerate(pair):
                names = codes[sector.nt.membership(codes, values[:, j])].tolist()
                if len(set(names)) != 20 or names != info["heads"][j]:
                    raise ValueError("Unsealed basket")
                pair[m][day] = names
        for schedule in pair.values():
            schedule[max(plan)] = []
        schedules[year] = pair
    return schedules


def engine_proof() -> dict:
    from qtrade.backtest import batch_swing, funding_retry, size_diversification
    from qtrade.execution import historical_account
    from qtrade.risk import research_rules

    temp = Path(os.environ["HOLDOUT_ROOT"]).resolve()
    audit = json.loads(f.checked(old.OUT / "audit.json", sector.prev.prior.AUDIT).read_text())
    sources = json.loads(f.checked(old.OUT / "lock.json", audit["lock"]).read_text())["sources"]
    proof = {}
    for module in (
        batch_swing,
        funding_retry,
        size_diversification,
        historical_account,
        research_rules,
    ):
        path = Path(module.__file__).resolve()
        if not path.is_relative_to(temp):
            raise ValueError("Requires isolated execution code")
        proof[path.name] = f.raw.fingerprint(path)
    for path in (
        old.vw.PATCH,
        rh.base.PATCH,
        rh.YTD,
        Path(old.__file__),
        Path(__file__),
        Path(rights.__file__),
        Path(transfers.__file__),
    ):
        proof[path.name] = f.raw.fingerprint(path)
    if (
        not sources.items() <= proof.items()
        or batch_swing.START != 3500000
        or float(batch_swing.CAP) != 0.8
    ):
        raise ValueError("Changed Phase 8 ledger")
    return proof


def prepare(year: str, pair: dict) -> dict:
    from qtrade.backtest.batch_swing import reserve_exit

    panel, events, listed, extra = rights.annual_data(year)
    panel, checks = transfers.verified_view(year, panel, events, listed)
    result = {}
    for arm, plan in pair.items():
        args, unknown, proof = rh.prepare(panel, events, listed, plan, year)
        days = args[-2]
        if len(days) != old.COUNTS[year] or reserve_exit(days, plan) != plan:
            raise ValueError("Changed trade schedule")
        proof["reference_checks"] = extra
        proof["transfer_checks"] = checks
        result[arm] = (args, unknown, proof)
    return result


def replay(year: str, arm: str, lock: str, prepared: tuple, *, root: Path = OUT) -> str:
    from qtrade.backtest import batch_swing, size_diversification

    args, unknown, proof = prepared
    tape, events, _, _, days, plan = args
    dest = root / year / arm
    dest.mkdir(parents=True, exist_ok=False)
    start = rh.save(dest / "start.json", dict(lock=lock, year=year, arm=arm, proof=proof))
    try:
        stats, book = batch_swing.batch_replay(
            *args, caps={d: 0.8 for d, names in plan.items() if names}
        )
        ledger = rh.save(dest / "ledger.json", book)
        if "invalid" in stats or book["schedule"] != plan:
            raise ValueError(str(stats.get("invalid", "Invalid schedule")))
        unpaid, alerts = rh.base.reconcile(book, events, unknown)
        if alerts:
            raise ValueError("Unverified distribution: " + str(alerts))
        stats.update(
            unpaid=unpaid, alerts=alerts, total_cost=round(sum(stats["costs"].values()), 2)
        )
        ex = {(e["code"], e["ex_date"]) for e in events}
        stats["audit"] = size_diversification.audit(book, stats, tape, ex, 20)
        old.metrics.check_metrics(book["marks"], days, stats)
        stats["status"] = "reconciled"
        summary = rh.save(dest / "summary.json", stats)
        print(year, arm, stats["return"], stats["drawdown"], flush=True)
        return rh.save(dest / "receipt.json", dict(start=start, ledger=ledger, summary=summary))
    except Exception as exc:
        print(year, arm, "not reconciled", repr(exc), flush=True)
        return rh.save(dest / "failed.json", dict(start=start, error=repr(exc)))


def run(preflight: bool = False) -> None:
    old.limits()
    started = time.monotonic()
    sources = engine_proof()
    plans = schedules()
    if not preflight:
        OUT.mkdir(exist_ok=False)
        lock = rh.save(OUT / "lock.json", dict(verification=AUDIT, plans=plans, sources=sources))
    receipts = {}
    for year, pair in plans.items():
        prepared = prepare(year, pair)
        print("Verified", year, f.stage.usage(started), flush=True)
        if not preflight:
            for arm in pair:
                receipts[year + "/" + arm] = replay(year, arm, lock, prepared.pop(arm))
        del prepared
    if not preflight:
        rh.save(
            OUT / "audit.json", dict(lock=lock, receipts=receipts, usage=f.stage.usage(started))
        )


def check() -> None:
    run(preflight=True)


if __name__ == "__main__":
    old.vw.experiment("from scripts.replay_software_classifier import run; run()")
