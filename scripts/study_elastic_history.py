"""Two historical cross-security checks, four starts total. No training or strategy edits."""

from __future__ import annotations

import gc
import gzip
import json
import sys
import time
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pyarrow as pa

from scripts import study_elastic_crossyear as cross
from scripts.collect_elastic_history import OUT, old
from scripts.prepare_elastic_history import ARCHIVES, load, schedule
from scripts.study_core_screen import _write_new, limits, usage
from scripts.study_elastic_transfer import verify_reference

CODE = [
    "src/qtrade/data/research_elastic_history.py",
    "scripts/collect_elastic_history.py",
    "scripts/audit_elastic_history.py",
    "scripts/prepare_elastic_history.py",
    "scripts/study_elastic_history.py",
]
base = cross.baseline
RUN = OUT / "accounts"


def validate_plans(plans: dict, dates: list[str], trading: list[str]) -> None:
    if tuple(plans) != tuple(cross.MODELS):
        raise ValueError("Missing or extra model")
    for plan in plans.values():
        if (
            list(plan) != dates
            or plan[dates[-1]]
            or len(dates) != 23
            or base.reserve_exit(trading, plan) != plan
        ):
            raise ValueError("Unaligned clock or liquidation")
        for d, t in zip(dates[:-1:2], dates[1::2], strict=True):
            if len(set(plan[d])) != 20 or len(plan[d]) != 20 or plan[t] != plan[d]:
                raise ValueError("Target size or repeat mismatch")
    cross.rights_check({"history": plans})


def preflight(year: str, weights: pd.DataFrame, target: Path) -> dict:
    source, trading, audit = load(year)
    xs, scores, sizes, windows, plans = cross.panels(source, weights, year)
    validate_plans(plans, schedule(year, source[0]), trading)
    if any(base.top(f[m]) != plans[m][d] for d, f in scores.items() for m in cross.MODELS):
        raise ValueError("Top 20 mismatch")
    target.mkdir(exist_ok=False)
    frozen = dict(plans=plans, scores={d: f.to_dict() for d, f in scores.items()})
    digest = base.archive(target / "signals.json.gz", frozen)
    if json.loads(gzip.decompress(old.checked(target / "signals.json.gz", digest))) != frozen:
        raise ValueError("Score archive mismatch")
    labels = base.labels(source, xs, windows)
    stats = []
    for m in cross.MODELS:
        for d, f in scores.items():
            y = labels[d]
            row = base.evaluate(sizes[d].assign(score=f[m], outcome=y), source[-1])["all"]
            stats.append(
                dict(
                    day=d,
                    model=m,
                    scope="all",
                    top20=float(y.loc[plans[m][d]].mean() - y.mean()),
                    **row,
                )
            )
    frame = pd.DataFrame(stats)
    if not frame[["ic", "partial", "top20"]].notna().all().all():
        raise ValueError("Undefined prediction statistic")
    cross._save(target, "periods", frame)
    print(year, audit["annual_rows"], len(audit["codes"]), audit["rank_sizes"], flush=True)
    return dict(
        audit=audit,
        signals=digest,
        periods=sha256((target / "periods.csv").read_bytes()).hexdigest(),
    )


def confirm_flat(year: str, ledger: dict, review: dict) -> None:
    for event in review.get("restructuring", []):
        if not event["record"].startswith(year + "-"):
            continue
        if event["record"] <= max(ledger["schedule"]) or any(
            row["market_value"] or row["receivables"]
            for row in ledger["marks"]
            if row["date"] >= event["record"]
        ):
            raise ValueError("Unsettled portfolio during restructuring")
        if any(e["kind"] == "fill" and e["date"] >= event["record"] for e in ledger["journal"]):
            raise ValueError("Late execution during restructuring")


def execute(year: str, evidence: dict, folder: Path) -> None:
    source, trading, audit = load(year)
    if audit != evidence["audit"]:
        raise ValueError("Input drift")
    days, _, tape, _, active, endings, _ = source
    inputs = OUT / year
    old.checked(inputs / "periods.csv", evidence["periods"])
    locked = json.loads(
        gzip.decompress(old.checked(inputs / "signals.json.gz", evidence["signals"]))
    )
    validate_plans(locked["plans"], schedule(year, days), trading)
    folder.mkdir(exist_ok=False)
    for m, plan in locked["plans"].items():
        _write_new(
            folder / f"{m}.started.json", dict(year=year, model=m, signals=evidence["signals"])
        )
        stats, ledger = base.batch_replay(tape, list(active.values()), endings, days, trading, plan)
        digest = base.archive(folder / f"{m}.json.gz", dict(stats=stats, ledger=ledger))
        _write_new(folder / f"{m}.receipt.json", dict(sha256=digest))
        if "invalid" in stats or ledger["schedule"] != plan:
            raise ValueError(f"Unresolved ledger {m}: {stats.get('invalid')}")
        confirm_flat(year, ledger, json.loads((OUT / "review.json").read_bytes()))
        print(year, m, "archived", digest, flush=True)


def settle(year: str, evidence: dict, folder: Path) -> dict:
    source, trading, audit = load(year)
    if audit != evidence["audit"]:
        raise ValueError("Input drift")
    _, _, tape, _, active, endings, _ = source
    locked = json.loads(
        gzip.decompress(old.checked(OUT / year / "signals.json.gz", evidence["signals"]))
    )
    annual, hashes = {}, {}
    for m, plan in locked["plans"].items():
        hashes[m] = json.loads((folder / f"{m}.receipt.json").read_bytes())["sha256"]
        obj = json.loads(gzip.decompress(old.checked(folder / f"{m}.json.gz", hashes[m])))
        if obj["ledger"]["schedule"] != plan or "invalid" in obj["stats"]:
            raise ValueError("Unsettled account")
        a = base.settle_year(obj, trading, tape, set(active))
        confirm_flat(year, obj["ledger"], json.loads((OUT / "review.json").read_bytes()))
        eligible = {d: list(t[m]) for d, t in locked["scores"].items()}
        matched = base.matched_path(
            obj["ledger"] | dict(schedule={d: plan[d] for d in sorted(plan)[::2]}),
            eligible,
            tape,
            active,
            endings,
        )
        base.fees.reconcile(a, matched)
        a["benchmark"] = base.performance([p["benchmark"] for p in matched])
        annual[m] = a
    return dict(
        annual=annual,
        sha256=hashes,
        signals=evidence["signals"],
        scope="cross_security_replay",
        previous="NO_GO",
    )


def main(mode: str) -> None:
    limits()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    start = time.monotonic()
    verify_reference()
    weights, _ = cross.locks()
    settings = dict(
        weights=cross.WEIGHTS,
        refit=False,
        files=cross.fingerprint(CODE),
        roster=old.ROSTER,
        previous="NO_GO",
        models=list(cross.MODELS),
        years=list(ARCHIVES),
    )
    path = OUT / "ready.json"
    if mode == "prepare":
        proof = {}
        for year in ARCHIVES:
            proof[year] = preflight(year, weights, OUT / year)
            gc.collect()
        _write_new(path, dict(settings=settings, proof=proof))
    elif mode in ("run", "settle"):
        registration = sha256(path.read_bytes()).hexdigest()
        inputs = json.loads(path.read_bytes())
        if inputs["settings"] != settings:
            raise ValueError("Study changed after locking")
        if mode == "run":
            RUN.mkdir(exist_ok=False)
            _write_new(RUN / "registration.json", dict(sha256=registration, max_starts=4))
        if json.loads((RUN / "registration.json").read_bytes())["sha256"] != registration:
            raise ValueError("Registration changed")
        for year in ARCHIVES:
            folder = RUN / year
            if mode == "run":
                execute(year, inputs["proof"][year], folder)
            else:
                result = settle(year, inputs["proof"][year], folder)
                if not (folder / "summary.json").exists():
                    _write_new(folder / "summary.json", result)
                if json.loads((folder / "summary.json").read_bytes()) != result:
                    raise ValueError("Existing summary mismatch")
                print(year, {m: round(a["return"], 6) for m, a in result["annual"].items()})
            gc.collect()
    else:
        raise ValueError("prepare, run, or settle")
    verify_reference()
    print(mode, usage(start))


if __name__ == "__main__":
    main(sys.argv[1])
