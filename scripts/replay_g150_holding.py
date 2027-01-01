"""Conditional capacity retry, exclusively inside the staged historical workspace."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from scripts import audit_g150_holding as diag
from scripts.audit_g150_holding import BASE, OUT

study = BASE.study
PLAN = diag.prior.PLAN.parents[1] / diag.NAME / "PLAN.md"
PIN = "436ddb2c844b945984339b76b6866eb04f84c8d7075bfba309fc8643c24f0033"
PATCH = PLAN.with_name("capacity.patch")
PATCH_SHA = "7f933a97bc02bc3b0fb1d1577b551b8bfbe45ba05acbe91ef7de7afeaab0f2e0"


def stage() -> dict:
    from qtrade.backtest import batch_swing, g150_capacity, size_diversification

    work = Path(os.environ["HOLDOUT_ROOT"]).resolve()
    modules = (batch_swing, size_diversification, g150_capacity)
    if work == PLAN.parents[2] or not all(
        Path(m.__file__).resolve().is_relative_to(work) for m in modules
    ):
        raise ValueError("Isolated engine required")
    study.checked(PATCH, PATCH_SHA)
    subprocess.run(["git", "apply", str(PATCH)], cwd=work, check=True)
    for module in (batch_swing, size_diversification):
        importlib.reload(module)
    return {m.__name__: study.fingerprint(Path(m.__file__)) for m in modules}


def compare(new: dict, old: dict) -> dict:
    if new["sessions"] != old["sessions"] or new["annual"].keys() != old["annual"].keys():
        raise ValueError("Mismatched evaluation")
    better = sum(new["annual"][y] >= v for y, v in old["annual"].items())
    checks = dict(
        normal=new["later"] >= old["later"] + 0.01,
        exposure=new["exposure"] >= old["exposure"],
        cagr=new["cagr"] >= old["cagr"],
        sharpe=new["sharpe"] >= old["sharpe"],
        drawdown=new["drawdown"] <= old["drawdown"] + 0.01,
        years=better >= len(old["annual"]) - 1,
    )
    return dict(
        checks={k: bool(v) for k, v in checks.items()},
        better=int(better),
        passed=all(checks.values()),
    )


def evaluate(books: list) -> tuple:
    total, years, path = BASE.summarize(books)
    book = books[0][0]
    total.update(annual={item["year"]: item["sharpe"] for item in years})
    dates = set(path.index[path.session == 3])
    orders = [a for a in book["attempts"] if a.get("topup") and a["date"] in dates]
    if any(a.get("delayed_entry") or not a["retained"] for a in orders):
        raise ValueError("Unexpected D3 entry")
    total.update(
        attempts_d3=len(orders),
        fills_d3=sum(o["quantity"] > 0 for o in orders),
        days_d3=len({o["date"] for o in orders if o["quantity"]}),
        turnover_d3=sum(
            float(e["notional"])
            for e in book["journal"]
            if e["date"] in dates and e["kind"] == "fill" and e["side"] == "buy"
        ),
    )
    for y in years:
        f = path[path.index.str.startswith(y["year"]) & path.session.ge(3)]
        y["later"] = f.exposure.mean()
    return total, years, path


def run(dev_receipt: str | None = None) -> None:
    study.r.old.limits()
    start = time.monotonic()
    validation = dev_receipt is not None
    phase = "validation" if validation else "development"
    root = OUT / phase
    if root.exists():
        raise FileExistsError("No repeat launches")
    study.checked(PLAN, PIN)
    engine = dict(previous=study.mpt.engine(), window=study.extend(), conditional=stage())
    rules = dict(
        plan=PIN,
        patch=PATCH_SHA,
        engine=engine,
        scripts={
            p.name: study.fingerprint(p)
            for p in (
                Path(__file__),
                Path(diag.__file__),
                Path(diag.prior.__file__),
                Path(study.__file__),
                Path(BASE.__file__),
                Path(study.feed.__file__),
            )
        },
    )
    if validation:
        devdir = OUT / "development"
        dev = json.loads(study.checked(devdir / "receipt.json", dev_receipt).read_text())
        frozen = json.loads(study.checked(devdir / "lock.json", dev["lock"]).read_text())
        if frozen["rules"] != rules or dev["decision"] != compare(
            dev["conditional"], dev["baseline"]
        ):
            raise ValueError("Development lock mismatch")
    ref = BASE.TEST if validation else BASE.DEV
    original = BASE.accounts(phase, ref)["2"]
    base, years, path = evaluate(original)
    if not validation:
        data = diag.diagnose()
        fields = [
            "volume",
            "shared",
            "unbudgeted",
            "rounding",
            "blocked",
            "offset",
            "opening_to_close",
            "holding_drift",
        ]
        np.testing.assert_allclose(data[fields].sum(axis=1), 0.8 - data.normal, atol=1e-12)
        OUT.mkdir()
        data.to_csv(OUT / "diagnosis.csv", index=False, mode="x")
    prepared = study.feed.prepare(validation)
    args, _, proof = prepared
    if args[-1] != original[0][0]["schedule"] or args[-2] != path.index.tolist():
        raise ValueError("Baseline calendar or selection changed")
    print("verified historical schedule", phase, study.mpt.usage(start), flush=True)
    root.mkdir()
    lock = study.save(
        root / "lock.json",
        dict(
            rules=rules,
            base=ref,
            dev=dev_receipt,
            inputs=proof,
            targets=args[-1],
            diagnosis=study.fingerprint(OUT / "diagnosis.csv"),
        ),
    )
    folder = root / "conditional"
    hashes, metrics = study.replay(folder, 3, prepared, lock)
    ledger, stats = [
        json.loads(study.checked(folder / (k + ".json"), hashes[k]).read_text())
        for k in ("ledger", "summary")
    ]
    new, slices, series = evaluate([(ledger, stats)])
    if not series.index.equals(path.index) or not series.session.equals(path.session):
        raise ValueError("Unpaired paths")
    if metrics != study.metrics(series):
        raise ValueError("Unverified metrics")
    paired = path.add_prefix("base_").join(series.add_prefix("conditional_"))
    paired.to_csv(root / "daily.csv", mode="x")
    result = compare(new, base)
    summary = dict(
        phase=phase,
        lock=lock,
        baseline=base,
        conditional=new,
        years=dict(baseline=years, conditional=slices),
        decision=result,
        account=hashes,
        daily=study.fingerprint(root / "daily.csv"),
        resources=study.mpt.usage(start),
    )
    print("decision", result, "later", base["later"], new["later"], flush=True)
    print(study.save(root / "receipt.json", summary), flush=True)
