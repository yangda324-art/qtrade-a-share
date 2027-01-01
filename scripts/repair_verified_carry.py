"""One authorized accounting retry, isolated from the six Phase 18 originals."""

from __future__ import annotations

import json
import time
from pathlib import Path

from qtrade.data import research_carry_rights as carry
from scripts import replay_verified_transfer as r
from scripts.study_verified_transfer import checked, fingerprint, save

YEAR, ARM = "2024", "ILLIQ_20D"
CELL = f"{YEAR}/{ARM}"
ROOT = r.OUT / "carry"
NOTICE = "190a520e01df9a3d801ae1312b9edd6f3fee198de268f6b787e0451da24b192a"
ORIGINAL = "7e6399e778f54ff21f0bc90f5a3465b59cd259abda26ca288990ae0d8b38c5a4"
FAILED_BOOK = "4c8d2ba0d7c171259943f77bc305f92c7070c131c919a7abbd9bacae92c43db8"
ANALYSIS = "d6a2a14748f06871581dc9c5dbf5c0afdb9f03d1d9aebfa6c1173c01fdbddce3"


def notice() -> dict:
    return json.loads(checked(r.study.PLAN.with_name("carry_notice.json"), NOTICE).read_text())


def original() -> tuple:
    audit = json.loads(checked(r.BOOKS / "audit.json", ORIGINAL).read_text())
    lock = json.loads(checked(r.BOOKS / "lock.json", audit["lock"]).read_text())
    folder = r.BOOKS / CELL
    failed = json.loads(checked(folder / "failed.json", audit["receipts"][CELL]).read_text())
    start = json.loads(checked(folder / "start.json", failed["start"]).read_text())
    book = json.loads(checked(folder / "ledger.json", FAILED_BOOK).read_text())
    if (
        start["lock"] != audit["lock"]
        or failed["error"] != "ValueError('Unresolved reference on a fill')"
        or lock["verification"] != r.PREDICTION
        or lock["plan"] != r.study.PIN
        or lock["plans"] != r.plans()
        or book["schedule"] != lock["plans"][YEAR][ARM]
    ):
        raise ValueError("Original failure or frozen prediction changed")
    return lock, start["proof"], book


def prepare() -> tuple:
    from qtrade.backtest import batch_swing

    lock, proof, book = original()
    sources = r.ledger.engine_proof()
    sources[Path(r.__file__).name] = fingerprint(Path(r.__file__))
    if sources != lock["sources"]:
        raise ValueError("Engine differs from the original six runs")
    checked(
        Path(r.old.rh.__file__), "f29fd377b51e997f5a366f910d075932fe559c0b7001752e2a5fc70d386c2f4c"
    )
    plan = book["schedule"]
    panel, events, listed, rights = r.annual(YEAR)
    args, unknown, detail = r.old.rh.prepare(panel, events, listed, plan, YEAR)
    detail["rights_proof"] = rights
    if (
        detail != proof
        or len(args[-2]) != r.old.COUNTS[YEAR]
        or batch_swing.reserve_exit(args[-2], plan) != plan
    ):
        raise ValueError("Original rights, sessions or schedule changed")
    # Verify the failure identity without using old fills as orders or retry quantities.
    row = notice()
    touched = {(e["code"], e["date"]) for e in book["journal"] if e["kind"] == "fill"}
    if touched.intersection(unknown) != {(row["code"], row["ex"])}:
        raise ValueError("Unexpected unresolved fill")
    return carry.extend_coverage((args, unknown, detail), panel, events, listed, row)


def check() -> None:
    r.old.limits()
    (tape, actions, *_), unresolved, _ = prepare()
    print("Preflight only:", len(tape), len(actions), len(unresolved), actions[-1])


def run() -> None:
    r.old.limits()
    if ROOT.exists():
        raise FileExistsError("One authorized retry only")
    start = time.monotonic()
    prepared = prepare()
    ROOT.mkdir(exist_ok=False)
    lock = save(
        ROOT / "lock.json",
        dict(
            cell=CELL,
            original=ORIGINAL,
            failed_ledger=FAILED_BOOK,
            notice=NOTICE,
            script=fingerprint(Path(__file__)),
            coverage=fingerprint(Path(carry.__file__)),
            plan=r.study.PIN,
            verification=r.PREDICTION,
        ),
    )
    receipt = r.ledger.replay(YEAR, ARM, lock, prepared, root=ROOT)
    valid = (ROOT / CELL / "receipt.json").is_file()
    save(
        ROOT / "audit.json",
        dict(
            lock=lock,
            receipt=receipt,
            reconciled=valid,
            usage=r.study.old.prior.guard(start),
        ),
    )
    if not valid:
        raise ValueError("Retry stopped; no further starts allowed")
