"""Finish the attribution of the two archived accounts. No training or order execution."""

from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from scripts.collect_elastic_transfer import OUT, ROOT, checked
from scripts.study_elastic_transfer import PATCH, PLAN, verify_reference

REPAIR = "1f96e98c837c17d8afac943c5fedf56af32cc27b14055bdc5e020e8adfd11091"
RECEIPT = "9664baafef469e455182f02e8356d400764742186ad63ae7c643db519ac15085"


def rounding(qty: int, amount: float, recorded: str) -> Decimal:
    claim = Decimal(str(amount)) * qty
    if claim.quantize(Decimal(".01"), rounding=ROUND_HALF_UP) != Decimal(recorded):
        raise ValueError("Dividend amount inconsistent with original ledger rounding")
    return Decimal(recorded) - claim


def finish() -> None:
    import pandas as pd
    import pyarrow as pa

    from scripts import study_elastic_crossyear as prior
    from scripts import study_elastic_holdout as ref
    from scripts.audit_elastic_transfer import data
    from scripts.study_core_screen import _write_new, limits

    limits()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    out = OUT / "run"
    error = json.loads(checked(OUT / "postprocess_error.json", RECEIPT))
    reg = json.loads(
        checked(
            out / "registration.json",
            "9c2b15f18307c70b4ad2461e7284488bf65938dfc12424edcc3230aa9498c060",
        )
    )
    manifest = json.loads(checked(OUT / "readiness.json", reg["preflight"]))
    source, trading, audit = data()
    if (
        manifest["audit"] != audit
        or prior.fingerprint(list(manifest["files"])) != manifest["files"]
    ):
        raise ValueError("Changed source")
    days, _, tape, _, active, _, _ = source
    xs, scores, _, _, plans = prior.panels(source, ref.weights(), "2025")
    digest = error["signals_sha256"]
    original = json.loads(gzip.decompress(checked(out / "signals.json.gz", digest)))
    if original != dict(plans=plans, scores={d: f.to_dict() for d, f in scores.items()}):
        raise ValueError("Forecast mismatch")
    result = json.loads(
        checked(
            out / "prediction.json",
            "2ce9c9f37965372539bb9c9bd139309ae6d48e1698d40ea73eb64f661fbe8edb",
        )
    )
    checked(out / "periods.csv", "fa25c68c3fac04406f82c27d2ec26d74e09f1dd13f5499919301668e8cca2372")
    frame = pd.read_csv(out / "periods.csv")
    hashes = error["ledgers_sha256"] | dict(
        paths="00c1b446e334ac72633ab0a80238fb0f658ad50bec814826b24979abeec0be81"
    )
    paths = json.loads(gzip.decompress(checked(out / "paths.json.gz", hashes["paths"])))
    annual, periods, flows, adjustments = {}, {}, [], []
    for m in prior.MODELS:
        obj = json.loads(gzip.decompress(checked(out / (m + ".json.gz"), hashes[m])))
        ledger = obj["ledger"]
        if ledger["schedule"] != original["plans"][m] or result["signals"] != digest:
            raise ValueError("Changed schedule")
        a = prior.baseline.settle_year(obj, trading, tape, set(active))
        prior.baseline.fees.reconcile(a, paths[m])
        a["benchmark"] = prior.baseline.performance([v["benchmark"] for v in paths[m]])
        annual[m] = a
        periods[m] = frame.loc[(frame.model == m) & (frame.scope == "all")].copy()
        legs = prior.attribution.ledger_rows(ledger, trading, list(xs), tape)
        legs["cash_rounding"] = 0.0
        for e in ledger["journal"]:
            if e["kind"] != "ex_entitlement":
                continue
            key = e["code"], e["date"]
            diff = rounding(
                e["recorded_quantity"],
                active[key]["cash_per_share_before_tax"],
                e["cash_receivable"],
            )
            if not diff:
                continue
            where = (legs.leg == "night") & (legs.code == key[0]) & (legs.date == key[1])
            if where.sum() != 1:
                raise ValueError("Ambiguous dividend leg")
            legs.loc[where, "cash_rounding"] = float(diff)
            adjustments.append(dict(model=m, code=key[0], day=key[1], difference=str(diff)))
        flows.append(legs.assign(model=m))
    combined = pd.concat(flows, ignore_index=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        stresses = prior.explain(source, combined, xs, periods, plans, folder)
        selection = ref.equal_exposure(source, combined, xs, plans, annual, folder)
        for path in folder.iterdir():
            with (out / path.name).open("xb") as target:
                target.write(path.read_bytes())
    decision = prior.decide(result["verdicts"], annual, stresses)
    _write_new(
        out / "summary.json",
        dict(
            annual=annual,
            sha256=hashes,
            signals=digest,
            stresses=stresses,
            comparison=decision,
            equal_exposure=selection,
            previous="NO_GO",
            scope="2025_disjoint_stock_replication",
            original_error=RECEIPT,
            attribution_patch=REPAIR,
            cash_rounding=adjustments,
        ),
    )
    print(adjustments, decision)


def isolated_report() -> None:
    verify_reference()
    initial = PLAN / "engine_2025.patch"
    extra = ROOT / "research/ashare_elastic_transfer_v1/attribution.patch"
    checked(initial, PATCH)
    checked(extra, REPAIR)
    with tempfile.TemporaryDirectory(prefix="qtrade_report_") as d:
        folder = Path(d)
        for dirname in ("scripts", "src"):
            for p in (ROOT / dirname).rglob("*.py"):
                dest = folder / p.relative_to(ROOT)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, dest)
        subprocess.run(["git", "apply", str(initial), str(extra)], cwd=d, check=True)
        for dirname in ("data", "research"):
            (folder / dirname).symlink_to(ROOT / dirname, target_is_directory=True)
        env = os.environ.copy()
        env.update(PYTHONPATH="src:.")
        subprocess.run(
            [sys.executable, "-B", "-m", "scripts.finish_elastic_transfer", "offline"],
            env=env,
            cwd=d,
            check=True,
        )
    verify_reference()


if __name__ == "__main__":
    if sys.argv[1:] == ["offline"]:
        finish()
    else:
        isolated_report()
