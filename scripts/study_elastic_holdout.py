"""One descriptive 2025 holdout. Run via scripts.holdout_workspace, not the parent runner."""

from __future__ import annotations

import json
import os
import sys
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from qtrade.backtest.elastic_selection import assess_year, match, targets
from scripts import study_elastic_crossyear as prior
from scripts.audit_elastic_holdout import data
from scripts.collect_elastic_holdout import OUT, REQUEST, ROOT, checked, inventory
from scripts.holdout_workspace import PATCH
from scripts.study_core_screen import _write_new, limits, usage


def weights() -> pd.DataFrame:
    request, parent, _ = inventory()
    if (
        parent["decision"]["status"] != "NO_GO"
        or parent["decision"]["final_candidates"]
        or [a["model"] for a in request["accounts_in_order"]] != list(prior.MODELS)
        or any(
            a["max_starts"] != 1 or a["initial_cash_cny"] != 3500000
            for a in request["accounts_in_order"]
        )
    ):
        raise ValueError("Not a one-off exception")
    file = parent["source_model"]
    snapshot = json.loads(checked(ROOT / file["path"], file["sha256"]))
    frame = pd.DataFrame({model: snapshot["weights"][model] for model in prior.MODELS})
    if (
        tuple(frame.index) != prior.baseline.COLUMNS
        or not np.isfinite(frame.to_numpy()).all()
        or (frame != 0).sum().tolist() != [18, 11]
        or max(snapshot["exits"].values()) > "2022-12-31"
    ):
        raise ValueError("Frozen feature mismatch")
    return frame


def equal_exposure(
    source: tuple, flows: pd.DataFrame, xs: dict, plans: dict, annual: dict, out: Path
) -> dict:
    days, _, tape, _, active, _, _ = source
    windows = {d: days[days.index(d) : days.index(d) + 22] for d in xs}
    outcomes = prior.baseline.labels(source, xs, windows)
    records = []
    for day, x in xs.items():
        row, _ = targets(x, outcomes[day], {m: plans[m][day] for m in prior.MODELS})
        records.append(dict(signal=day, **row))
    detail, _ = prior.attribution.decompose(flows, xs, days, tape, active)
    legs, _ = match(detail)
    pnl = legs.groupby("signal").sum(numeric_only=True)
    baskets = pd.DataFrame(records).set_index("signal")
    if not pnl.index.equals(baskets.index):
        raise ValueError("Unpaired periods")
    periods = baskets.join(
        pnl.rename(columns={k: "held_" + k for k in ("size", "reversal", "residual")})
    )
    tests = assess_year(periods, "2025")
    delta = annual["elastic"]["net"] - annual["ols"]["net"]
    if not np.isclose(pnl.matched.sum() + pnl.unmatched.sum(), delta, rtol=0, atol=1e-5):
        raise ValueError("Exposure attribution did not reconcile")
    prior._save(out, "paired", periods.reset_index())
    return tests | dict(
        matched=float(pnl.matched.sum()),
        unmatched=float(pnl.unmatched.sum()),
        target=baskets.mean(numeric_only=True).to_dict(),
    )


def run(mode: str) -> None:
    if mode not in {"check", "run"} or os.environ.get("QTRADE_HOLDOUT_PATCH") != PATCH:
        raise ValueError("Use the isolated holdout workspace")
    limits()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    start = time.monotonic()
    out = OUT / "run"
    if out.exists():
        raise FileExistsError("Review existing receipt; no restart allowed")
    w = weights()
    source, trading, audit = data()
    print(
        "Validated",
        len(audit["codes"]),
        audit["rows"],
        len(audit["events"]),
        audit["prior_shares"],
        audit["prior_masks"],
        usage(start),
        flush=True,
    )
    # Bind every input and the temporary year adapter before generating any score.
    scripts = [
        "scripts/" + name + ".py"
        for name in (
            "audit_elastic_holdout",
            "study_elastic_holdout",
            "collect_elastic_holdout",
            "holdout_workspace",
        )
    ]
    files = prior.fingerprint(
        [
            *scripts,
            "src/qtrade/data/research_holdout_inputs.py",
            "src/qtrade/data/research_elastic_holdout.py",
        ]
    )
    receipt = dict(
        audit=audit, request=REQUEST, engine=PATCH, files=files, previous="NO_GO", refit=False
    )
    path = OUT / "readiness.json"
    if mode == "check":
        if not path.exists():
            _write_new(path, receipt)
        if json.loads(path.read_bytes()) != receipt:
            raise ValueError("Changed after preflight")
        return
    if json.loads(path.read_bytes()) != receipt:
        raise ValueError("No matching preflight")
    out.mkdir(exist_ok=False)
    _write_new(
        out / "registration.json",
        dict(
            preflight=sha256(path.read_bytes()).hexdigest(),
            previous="NO_GO",
            models=prior.MODELS,
            year=2025,
        ),
    )
    xs, plans, periods, prediction, digest = prior.predict(source, trading, w, out)
    print("Signals locked and diagnostics saved", usage(start), flush=True)
    annual, hashes, flows = prior.accounts(source, trading, xs, plans, digest, out)
    stresses = prior.explain(source, flows, xs, periods, plans, out)
    decision = prior.decide(prediction, annual, stresses)
    selection = equal_exposure(source, flows, xs, plans, annual, out)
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
            scope="descriptive_only",
            **usage(start),
        ),
    )
    print("Accounts and matched contributions reconciled", decision, usage(start))


if __name__ == "__main__":
    run(sys.argv[1])
