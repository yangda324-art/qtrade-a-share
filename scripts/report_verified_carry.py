"""Join the single reconciled retry to the five frozen historical results. No trades."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import pandas as pd

from scripts import repair_verified_carry as fix
from scripts.repair_verified_carry import ARM, CELL, ROOT, YEAR, checked, fingerprint, r, save

RETRY = "a0df5367b49e43681976f48ff5c38acdc14083148adab46de94d1aa8347a7963"
FINAL = r.OUT / "final"


def read_retry() -> tuple:
    _, _, old = fix.original()
    meta = json.loads(checked(ROOT / "audit.json", RETRY).read_text())
    lock = json.loads(checked(ROOT / "lock.json", meta["lock"]).read_text())
    checked(Path(fix.__file__), lock["script"])
    checked(Path(fix.carry.__file__), lock["coverage"])
    dest = ROOT / CELL
    receipt = json.loads(checked(dest / "receipt.json", meta["receipt"]).read_text())
    start, book, stats = [
        json.loads(checked(dest / f"{key}.json", receipt[key]).read_text())
        for key in ("start", "ledger", "summary")
    ]
    row = fix.notice()
    if (
        not meta["reconciled"]
        or stats["status"] != "reconciled"
        or lock["original"] != fix.ORIGINAL
        or lock["cell"] != CELL
        or start["lock"] != meta["lock"]
        or start["proof"]["carry_notice"] != row
        or book["schedule"] != old["schedule"]
        or book["caps"] != old["caps"]
    ):
        raise ValueError("Invalid replacement ledger")
    for section in ("attempts", "marks"):
        if [e for e in book[section] if e["date"] < row["ex"]] != [
            e for e in old[section] if e["date"] < row["ex"]
        ]:
            raise ValueError("Accounting change affected earlier sessions")
    journal = [
        e
        for e in book["journal"]
        if e["code"] == row["code"] and row["record"] <= e["date"] <= row["ex"]
    ]
    return book, stats, journal


def report() -> None:
    r.old.limits()
    start = time.monotonic()
    if FINAL.exists():
        raise FileExistsError(FINAL)
    base = r.OUT / "analysis"
    prior = json.loads(checked(base / "audit.json", fix.ANALYSIS).read_text())
    if prior["ledger"] != fix.ORIGINAL or set(prior["failures"]) != {CELL}:
        raise ValueError("Expected exactly one failed account")
    previous, daily = [
        pd.read_csv(
            checked(base / name, prior["files"][name]),
            dtype={"year": str},
            float_precision="round_trip",
        )
        for name in ("annual.csv", "daily.csv")
    ]
    book, stats, journal = read_retry()
    checked(
        Path(r.funding.__file__), "47135347069ae5c0ac64fc9213356dc15185ff2f6f8a4539521d10c315906330"
    )
    checked(
        Path(r.funding.review.__file__),
        "8a3bb15dc5b4af08b0f07d267b9c091bee2933fafa876dde042dfae62f4040cf",
    )
    dates, stamps = r.study.frozen()
    inputs = {
        w.signal: dict(digest=stamps[w.signal]["sha"], exit=w.exit) for w in dates.itertuples()
    }
    panel = r.annual(YEAR)[0]
    last = max(e["date"] for e in book["journal"] if e["kind"] == "fill")
    peers, counts = r.funding.references(
        panel, book["schedule"], inputs, r.funding.continued(), last, panel_root=r.OUT / "scores"
    )
    curve, row = r.funding.account(panel, YEAR, book, stats, peers)
    data = pd.concat([previous, pd.DataFrame([dict(year=YEAR, model=ARM, version="new", **row)])])
    curves = pd.concat(
        [daily, curve.rename_axis("date").reset_index().assign(year=YEAR, model=ARM)]
    )
    results = {k: r.funding.review.verdict(part) for k, part in data.groupby("model")}
    if (
        set(results) != set(r.FACTORS)
        or results["G150"] != prior["results"]["G150"]
        or curves.duplicated(["year", "model", "date"]).any()
    ):
        raise ValueError("Unchanged accounts do not reconcile")
    with tempfile.TemporaryDirectory(dir=r.OUT) as tmp:
        folder = Path(tmp)
        data.sort_values(["year", "model"]).to_csv(folder / "annual.csv", index=False)
        curves.sort_values(["year", "model", "date"]).to_csv(folder / "daily.csv", index=False)
        save(
            folder / "audit.json",
            dict(
                prior=fix.ANALYSIS,
                retry=RETRY,
                replaced=CELL,
                journal=journal,
                results=results,
                benchmark=prior["benchmark"] | {CELL: counts},
                usage=r.study.old.prior.guard(start),
                files={f.name: fingerprint(f) for f in folder.glob("*.csv")},
            ),
        )
        folder.rename(FINAL)
    print(results)


if __name__ == "__main__":
    report()
