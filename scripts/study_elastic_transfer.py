"""Disjoint replication using the original isolated 2025 adapter, without refitting."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from hashlib import sha256
from pathlib import Path

from scripts.collect_elastic_transfer import OUT, PIN, ROOT, checked
from scripts.holdout_workspace import PATCH, PLAN, verify_parent

MANIFEST = "b733ee80d84dd978d6cb764d2a3fc069dbba4d2998001238a90b4a03ceb37309"
FILES = [
    "scripts/collect_elastic_transfer.py",
    "scripts/audit_elastic_transfer.py",
    "scripts/study_elastic_transfer.py",
    "src/qtrade/data/research_elastic_transfer.py",
]


def verify_reference() -> None:
    verify_parent()
    for line in checked(PLAN / "SHA256SUMS", MANIFEST).decode().splitlines():
        digest, rel = line.split("  ", 1)
        checked(ROOT / rel, digest)


def offline(mode: str) -> None:
    import pyarrow as pa

    from scripts import study_elastic_crossyear as prior
    from scripts import study_elastic_holdout as ref
    from scripts.audit_elastic_transfer import data
    from scripts.study_core_screen import _write_new, limits, usage

    if os.environ.get("QTRADE_TRANSFER_PATCH") != PATCH or mode not in ("check", "run"):
        raise ValueError("Isolated transfer workspace only")
    limits()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    start = time.monotonic()
    out = OUT / "run"
    if out.exists():
        raise FileExistsError("Replication already reserved; do not rerun")
    weights = ref.weights()
    source, trading, audit = data()
    metadata = dict(
        request=PIN,
        reference=MANIFEST,
        engine=PATCH,
        files=prior.fingerprint(FILES),
        audit=audit,
        refit=False,
        previous="NO_GO",
    )
    path = OUT / "readiness.json"
    if mode == "check" and not path.exists():
        _write_new(path, metadata)
    if json.loads(path.read_bytes()) != metadata:
        raise ValueError("Input verification changed")
    print(
        "Validated",
        len(audit["codes"]),
        audit["rows"],
        audit["events"],
        audit["sizes"],
        usage(start),
        flush=True,
    )
    if mode == "check":
        return
    out.mkdir(exist_ok=False)
    _write_new(
        out / "registration.json",
        dict(
            preflight=sha256(path.read_bytes()).hexdigest(),
            request=PIN,
            year=2025,
            models=prior.MODELS,
            previous="NO_GO",
        ),
    )
    xs, plans, periods, prediction, digest = prior.predict(source, trading, weights, out)
    print("Locked scores and schedules", digest, usage(start), flush=True)
    annual, hashes, flows = prior.accounts(source, trading, xs, plans, digest, out)
    stresses = prior.explain(source, flows, xs, periods, plans, out)
    decision = prior.decide(prediction, annual, stresses)
    selection = ref.equal_exposure(source, flows, xs, plans, annual, out)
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
            **usage(start),
        ),
    )
    print("Reconciled both ledgers", decision, usage(start))


def stage(mode: str) -> None:
    if mode not in {"check", "run"}:
        raise ValueError("check or run")
    verify_reference()
    patch = PLAN / "engine_2025.patch"
    checked(patch, PATCH)
    with tempfile.TemporaryDirectory(prefix="qtrade_replication_") as tmp:
        base = Path(tmp)
        for folder in ("src", "scripts"):
            for path in (ROOT / folder).rglob("*.py"):
                dest = base / path.relative_to(ROOT)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)
        subprocess.run(["git", "apply", "--whitespace=nowarn", str(patch)], cwd=base, check=True)
        for folder in ("data", "research"):
            (base / folder).symlink_to(ROOT / folder, target_is_directory=True)
        env = os.environ.copy()
        for key in (
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OMP_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "BLIS_NUM_THREADS",
        ):
            env[key] = "1"
        env.update(PYTHONPATH="src:.", QTRADE_TRANSFER_PATCH=PATCH)
        subprocess.run(
            [sys.executable, "-B", "-m", "scripts.study_elastic_transfer", "offline", mode],
            env=env,
            cwd=base,
            check=True,
        )
    verify_reference()


if __name__ == "__main__":
    if sys.argv[1] == "offline":
        offline(sys.argv[2])
    else:
        stage(sys.argv[1])
