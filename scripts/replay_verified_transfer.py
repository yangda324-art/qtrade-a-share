"""Phase 18: one serial replay per eligible year and factor, then Phase 8 attribution."""

from __future__ import annotations

import csv
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import replay_software_classifier as ledger
from scripts import report_funding_review as funding
from scripts import study_verified_transfer as study
from scripts.study_verified_transfer import FACTORS, OUT, checked, fingerprint, save

PREDICTION = "b2c27bd621e1c5d2628573ae4110e4ac05a70079bf511428bdcaa87112c77a75"
EXTRA = "4ec591d2bf8d5141501cc2f6964ff9756523aa351900a2b73ea4083b150686e5"
BOOKS = OUT / "replay"
old = ledger.old


def eligible(results: dict) -> list[str]:
    if set(results) != set(FACTORS):
        raise ValueError("Changed factor list")
    return [
        k
        for k in FACTORS
        if results[k]["passed"] is True
        and results[k]["checks"]
        and all(v is True for v in results[k]["checks"].values())
    ]


def plans() -> dict:
    root = OUT / "prediction"
    audit = json.loads(checked(root / "audit.json", PREDICTION).read_text())
    checked(OUT / "scores/lock.json", audit["lock"])
    dates, stamps = study.frozen()
    daily = pd.read_csv(
        checked(root / "daily.csv", audit["files"]["daily.csv"]), float_precision="round_trip"
    )
    arms = eligible(audit["results"])
    if not arms or audit["plan"] != study.PIN:
        raise ValueError("Not eligible")
    for k in arms:
        _, result = study.metrics.summarize(daily[daily.factor == k])
        if not result["passed"] or result["checks"] != audit["results"][k]["checks"]:
            raise ValueError("Gate does not reproduce")
    anchor = json.loads(checked(old.OUT / "audit.json", funding.AUDIT).read_text())
    output = {}
    for year in old.COUNTS:
        folder = old.OUT / year / "ridge"
        meta = json.loads(
            checked(
                folder / "receipt.json", anchor["receipts"][year + "/ridge/receipt.json"]
            ).read_text()
        )
        calendar = json.loads(checked(folder / "start.json", meta["start"]).read_text())["inputs"][
            "schedule"
        ]
        targets = {k: {} for k in arms}
        for d in dates.loc[dates.scheduled & dates.signal.str.startswith(year), "signal"]:
            info = stamps[d]
            with np.load(
                checked(OUT / "scores" / (d + ".npz"), info["sha"]), allow_pickle=False
            ) as f:
                codes, scores = f["codes"], f["scores"]
            for k in arms:
                names = codes[study.membership(codes, scores[:, FACTORS.index(k)])].tolist()
                if names != info["heads"][k] or len(set(names)) != 20:
                    raise ValueError("Changed target")
                targets[k][d] = names
        for plan in targets.values():
            if sorted(calendar)[:-1] != list(plan) or calendar[max(calendar)]:
                raise ValueError("Changed calendar")
            plan[max(calendar)] = []
        output[year] = targets
    return output


def annual(year: str) -> tuple:
    panel, events, listed, _ = old.rh.inputs(max(year, "2025"))
    if year == "2024":
        from dataclasses import replace

        stop = panel.dates.index("2024-12-31") + 1
        panel = replace(
            panel,
            dates=panel.dates[:stop],
            bars=panel.bars[:, :stop],
            cash=panel.cash[:, :stop],
            multiplier=panel.multiplier[:, :stop],
            anomalies=panel.anomalies[:, :stop],
        )
        terms = study.protocol()
    else:
        with checked(study.PLAN.with_name("ledger_notices.csv"), EXTRA).open(encoding="utf-8") as f:
            terms = [r for r in csv.DictReader(f) if r["ex"].startswith(year)]
        if len(terms) != 1:
            raise ValueError("Missing ledger evidence")
    view, proof = study.rights.verified(panel, events, terms)
    for r in terms:
        if float(r["transfer"]) and listed.get((r["code"], r["ex"])) != r["notice"]:
            raise ValueError("Transfer listing evidence mismatch: " + r["code"])
    return view, events, listed, proof


def run(preflight: bool = False) -> None:
    from qtrade.backtest import batch_swing

    old.limits()
    start = time.monotonic()
    sources = ledger.engine_proof()
    sources[Path(__file__).name] = fingerprint(Path(__file__))
    targets = plans()
    if not preflight:
        BOOKS.mkdir(exist_ok=False)
        lock = save(
            BOOKS / "lock.json",
            dict(
                plans=targets, sources=sources, extra=EXTRA, verification=PREDICTION, plan=study.PIN
            ),
        )
    receipts = {}
    for year, pair in targets.items():
        panel, events, listed, proof = annual(year)
        for k, plan in pair.items():
            args, unknown, detail = old.rh.prepare(panel, events, listed, plan, year)
            if (
                len(args[-2]) != old.COUNTS[year]
                or batch_swing.reserve_exit(args[-2], plan) != plan
            ):
                raise ValueError("Mismatched rotation dates")
            detail["rights_proof"] = proof
            if not preflight:
                receipts[year + "/" + k] = ledger.replay(
                    year, k, lock, (args, unknown, detail), root=BOOKS
                )
            del args, unknown, detail
        del panel, events, listed
        print(year, "checked", study.old.prior.guard(start), flush=True)
    if not preflight:
        save(
            BOOKS / "audit.json",
            dict(lock=lock, receipts=receipts, usage=study.old.prior.guard(start)),
        )


def check() -> None:
    run(preflight=True)


def report() -> None:
    old.limits()
    start = time.monotonic()
    dest = OUT / "analysis"
    if dest.exists():
        raise FileExistsError(dest)
    audit = json.loads((BOOKS / "audit.json").read_text())
    lock = json.loads(checked(BOOKS / "lock.json", audit["lock"]).read_text())
    if lock["verification"] != PREDICTION or lock["plans"] != plans():
        raise ValueError("Plan not reconciled")
    link = funding.continued()
    dates, stamps = study.frozen()
    inputs = {
        w.signal: dict(digest=stamps[w.signal]["sha"], exit=w.exit) for w in dates.itertuples()
    }
    rows = []
    curves = []
    failures = {}
    counts = {}
    for y, pair in lock["plans"].items():
        panel = annual(y)[0]
        for k, plan in pair.items():
            folder = BOOKS / y / k
            name = y + "/" + k
            if (folder / "failed.json").exists():
                failures[name] = json.loads(
                    checked(folder / "failed.json", audit["receipts"][name]).read_text()
                )
                continue
            receipt = json.loads(
                checked(folder / "receipt.json", audit["receipts"][name]).read_text()
            )
            log = json.loads(checked(folder / "start.json", receipt["start"]).read_text())
            book = json.loads(checked(folder / "ledger.json", receipt["ledger"]).read_text())
            stats = json.loads(checked(folder / "summary.json", receipt["summary"]).read_text())
            if (
                book["schedule"] != plan
                or log["lock"] != audit["lock"]
                or stats["status"] != "reconciled"
            ):
                raise ValueError("Changed ledger")
            last = max(e["date"] for e in book["journal"] if e["kind"] == "fill")
            peers, counts[name] = funding.references(
                panel, plan, inputs, link, last, panel_root=OUT / "scores"
            )
            curve, row = funding.account(panel, y, book, stats, peers)
            rows.append(dict(year=y, model=k, version="new", **row))
            curves.append(curve.rename_axis("date").reset_index().assign(year=y, model=k))
        del panel
        print(y, study.old.prior.guard(start), flush=True)
    table = pd.DataFrame(rows)
    decisions = {
        k: funding.review.verdict(part) if len(part) == 3 else {"decision": "incomplete"}
        for k, part in table.groupby("model")
    }
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        root = Path(tmp)
        table.to_csv(root / "annual.csv", mode="x", index=False)
        pd.concat(curves, ignore_index=True).to_csv(root / "daily.csv", mode="x", index=False)
        save(
            root / "audit.json",
            dict(
                ledger=fingerprint(BOOKS / "audit.json"),
                results=decisions,
                benchmark=counts,
                failures=failures,
                usage=study.old.prior.guard(start),
                files={s.name: fingerprint(s) for s in root.glob("*.csv")},
            ),
        )
        root.rename(dest)
    print(decisions, failures)
