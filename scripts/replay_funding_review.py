"""Phase 8. Nine append-only historical rotations using Phase 7's isolated engine."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pyarrow as pa

from scripts import report_fixed_holdout as metrics
from scripts import vol_workspace as vw
from scripts.study_ashare_vol import bt, ex, f, rh, rosters

NAME = "ashare_funding_review_v1"
PLAN = f.raw.ROOT / "research" / NAME / "PLAN.md"
PIN = "ef33b5f55237eebc624bb78b4e064f389df9ffb16bd3c341cec18e2117c7fa26"
OUT = vw.OUT.parent / NAME
COUNTS = {"2024": 242, "2025": 243, "2026": 178}
EXTRA = "2479c344e6a246a7456dc804d1bda0ad2a4c42f9835ef3a37a9d5f74485de262"


def limits() -> None:
    sys.addaudithook(f.stage._no_network)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    f.checked(PLAN, PIN)
    if any(
        os.environ.get(k) != "1"
        for k in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
    ):
        raise ValueError("Require single-thread numeric libraries")


def baseline(year: str, model: str) -> tuple:
    if year == "2024" and model == "ols":
        root = f.OUT / "replay"
        hashes = dict(zip(("ols_ledger.json", "ols_summary.json"), ex.ORIGINAL["ols"], strict=True))
    elif year == "2024":
        root = ex.OUT
        hashes = json.loads(f.checked(root / "audit.json", EXTRA).read_text())["outputs"]
    else:
        root = rh.h.OUT / year / "replay"
        hashes = json.loads(f.checked(root / "audit.json", metrics.AUDITS[year]).read_text())[
            "files"
        ]
    names = [model + "_" + k + ".json" for k in ("ledger", "summary")]
    ledger, stats = [json.loads(f.checked(root / k, hashes[k]).read_text()) for k in names]
    if stats["status"] != "reconciled":
        raise ValueError("Invalid old account")
    return ledger, stats, {k: hashes[k] for k in names}


def open_slot(root: Path, year: str, model: str, info: dict) -> Path:
    if year not in COUNTS or model not in bt.MODELS:
        raise ValueError("Outside the nine frozen cells")
    dest = root / year / model
    dest.mkdir(parents=True, exist_ok=False)
    rh.save(dest / "start.json", dict(plan=PIN, year=year, model=model, inputs=info))
    return dest


def annual(year: str, start: float) -> None:
    from qtrade.backtest import batch_swing as engine
    from qtrade.backtest import size_diversification as auditor

    if year == "2024":
        manifest = f.protocol()[0]
        plans = rosters(year)
    else:
        panel, events, listed, plans = rh.inputs(year)
    for model in bt.MODELS:
        plan = plans[model]
        old, original, hashes = baseline(year, model)
        if year == "2024":
            args, unknown, evidence = rh.base.prepare(manifest, plan)
        else:
            args, unknown, evidence = rh.prepare(panel, events, listed, plan, year)
        tape, actions, _, _, days, _ = args
        if (
            len(days) != COUNTS[year]
            or engine.reserve_exit(days, plan) != plan
            or engine.START != 3500000
            or float(engine.CAP) != 0.8
            or old["schedule"] != plan
            or len(plan) != (9 if year == "2026" else 12)
            or any(len(v) != 20 for v in plan.values() if v)
        ):
            raise ValueError("Changed calendar, bankroll or targets")
        metrics.check_metrics(old["marks"], days, original)
        caps = {k: 0.8 for k, v in plan.items() if v}
        dest = open_slot(
            OUT, year, model, dict(schedule=plan, old=hashes, proof=evidence, caps=caps)
        )
        try:
            stats, book = engine.batch_replay(*args, caps=caps)
            log = rh.save(dest / "ledger.json", book)
            if "invalid" in stats:
                raise ValueError(str(stats["invalid"]))
            unpaid, alerts = rh.base.reconcile(book, actions, unknown)
            stats.update(
                unpaid=unpaid, alerts=alerts, total_cost=round(sum(stats["costs"].values()), 2)
            )
            if alerts:
                raise ValueError("Unverified rights " + str(alerts))
            ents = {(e["code"], e["ex_date"]) for e in actions}
            stats["audit"] = auditor.audit(book, stats, tape, ents, 20)
            metrics.check_metrics(book["marks"], days, stats)
            stats["status"] = "reconciled"
            digest = rh.save(dest / "summary.json", stats)
            rh.save(
                dest / "receipt.json",
                dict(start=f.raw.fingerprint(dest / "start.json"), ledger=log, summary=digest),
            )
            print(year, model, "reconciled", stats["exposure"], f.stage.usage(start), flush=True)
        except (
            ArithmeticError,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            RuntimeError,
            AssertionError,
        ) as exc:
            rh.save(dest / "failed.json", dict(error=repr(exc)))
            print(year, model, "failed", repr(exc), flush=True)


def run() -> None:
    from qtrade.backtest import batch_swing, funding_retry, size_diversification

    limits()
    temp = Path(os.environ["HOLDOUT_ROOT"]).resolve()
    for mod in (batch_swing, size_diversification, funding_retry):
        if not Path(mod.__file__).resolve().is_relative_to(temp):
            raise RuntimeError("Requires an isolated ledger")
    f.checked(vw.PATCH, "3f7133ed6af7d48c5ddc1824fde7d236b3264c90cccf4f458412d4450e8e8fac")
    f.checked(
        Path(funding_retry.__file__),
        "e9bce5e7a9ca56df3fcf9e7cc309d89ee03616954c4ddb9b9b19c4cd451293e2",
    )
    started = time.monotonic()
    OUT.mkdir(exist_ok=False)
    files = [
        Path(__file__),
        vw.PATCH,
        rh.base.PATCH,
        rh.YTD,
        Path(batch_swing.__file__),
        Path(size_diversification.__file__),
        Path(funding_retry.__file__),
    ]
    rh.save(
        OUT / "lock.json", dict(plan=PIN, sources={s.name: f.raw.fingerprint(s) for s in files})
    )
    for year in COUNTS:
        annual(year, started)
    receipts = {
        str(s.relative_to(OUT)): f.raw.fingerprint(s)
        for s in sorted(OUT.glob("*/*/*.json"))
        if s.name in ("receipt.json", "failed.json")
    }
    rh.save(
        OUT / "audit.json",
        dict(
            plan=PIN,
            lock=f.raw.fingerprint(OUT / "lock.json"),
            receipts=receipts,
            usage=f.stage.usage(started),
        ),
    )


if __name__ == "__main__":
    vw.experiment("from scripts.replay_funding_review import run; run()")
