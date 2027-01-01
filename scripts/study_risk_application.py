"""One launch per frozen risk application, strictly inside the historical workspace."""

from __future__ import annotations

import json
import os
import tarfile
import time
from dataclasses import replace
from decimal import Decimal as D
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from qtrade.backtest import risk_application as app
from scripts import replay_funding_review as old
from scripts import study_negative_screen as prior

f, rh = old.f, old.rh
NAME = "ashare_risk_application_v1"
PLAN = prior.PLAN.parent.parent / NAME / "PLAN.md"
PIN = "a8cccb14e936e50df4057d48cb5bf237c95813e65875c53b67e16bfb70986a53"
EVIDENCE = "0bc7fa86e596bf831048f931a388435f0099d23b2d0c1bb745e67fbc2f60cafa"
PARENT = "62bef389ef041ce862f4602386c6cdacbbf40b5234164d8f738e6be67909d7be"
OUT = prior.OUT.parent / NAME


def freeze() -> tuple:
    f.checked(PLAN, PIN)
    f.checked(PLAN.with_name("INPUTS.md"), EVIDENCE)
    audit = json.loads(f.checked(prior.OUT / "audit.json", PARENT).read_text())
    f.checked(Path(prior.ns.__file__), audit["sources"][Path(prior.ns.__file__).name])
    lock = json.loads(f.checked(prior.OUT / "lock.json", audit["lock"]).read_text())
    source = json.loads(f.checked(prior.prev.OUT / "audit.json", prior.PARENT).read_text())
    forecasts = json.loads(f.checked(prior.prev.OUT / "lock.json", source["lock"]).read_text())
    if lock["parent"] != prior.PARENT or lock["model"] != "new_ridge":
        raise ValueError("Changed score source")
    targets, labels = {}, {}
    for year in old.COUNTS:
        plans = lock["plans"][year]
        targets[year] = {m: {} for m in app.MODES}
        labels[year] = {}
        universe = set(sum(plans["base"].values(), []) + sum(plans["screen"].values(), []))
        for day in sorted(plans["base"]):
            if day == max(plans["base"]):
                if plans["base"][day] or plans["screen"][day]:
                    raise ValueError("Missing liquidation")
                for mode in app.MODES:
                    targets[year][mode][day] = {}
                continue
            stamp = forecasts["signals"][day]["file"]
            path = f.checked(prior.prev.OUT / "predictions" / (day + ".npz"), stamp)
            with np.load(path, allow_pickle=False) as data:
                codes = data["codes"]
                scores = data["scores"][:, forecasts["columns"].index(lock["model"])]
                reproduced = prior.ns.portfolios(codes, scores, data["cells"])
            if any(reproduced[k] != plans[k][day] for k in reproduced):
                raise ValueError("Changed historical basket")
            low = set(codes[np.lexsort((codes, scores))[: len(codes) // 5]])
            labels[year][day] = {
                c: "low" if c in low else "other" for c in universe.intersection(codes)
            }
            for mode in app.MODES:
                names = reproduced["base" if mode == "half" else mode]
                weights = app.targets(names, low, mode)
                targets[year][mode][day] = {c: str(v) for c, v in weights.items()}
    return targets, labels


def reference_checks(panel: f.stage.Panel, events: dict, listed: dict) -> dict:
    """Verify ex-reference separately from shareholder entitlement; never adjust a price."""
    rules = {
        ("sz.003038", "2024-05-29"): ("2024-05-23", "2024-05-28", "0.4", "0.4"),
        ("sz.002812", "2024-06-03"): ("2024-05-28", "2024-05-31", "1.5426097", "0"),
    }
    proof = {}
    with tarfile.open(f.checked(f.raw.ARCHIVE, f.raw.PIN), "r:") as archive:
        for (c, day), (notice, record, cash, cap) in rules.items():
            i, j = panel.codes.index(c), panel.dates.index(day)
            action = events[c, day]
            if (
                not panel.anomalies[i, j]
                or panel.dates[j - 1] != record
                or action
                != dict(record=record, notice=notice, cash=D(cash), bonus=D(0), cap=D(cap), rows=1)
            ):
                raise ValueError("Unconfirmed rights " + c)
            stamp = archive.getmember("raw/adj_factors/CN_SZSE_" + c[3:] + ".parquet")
            if not stamp.isfile() or stamp.size > 2**20:
                raise ValueError("Invalid adjustment record")
            src = pa.BufferReader(archive.extractfile(stamp).read())
            table = pq.ParquetFile(src).read(
                columns=["code", "dividOperateDate", "backAdjustFactor"], use_threads=False
            )
            pairs = sorted(
                (r["dividOperateDate"], D(r["backAdjustFactor"]))
                for r in table.to_pylist()
                if r["code"] == c and r["dividOperateDate"] <= day
            )
            if len(pairs) < 2 or pairs[-1][0] != day or not pairs[-2][0] < day:
                raise ValueError("Unverified factor chain")
            before, reference = [D(str(x)) for x in (panel.bars[i, j - 1, 3], panel.bars[i, j, 4])]
            implied = before * pairs[-2][1] / pairs[-1][1]
            if abs(implied - reference) >= D(".001"):
                raise ValueError("Ex-reference mismatch " + c)
            proof[c] = dict(
                original_alert=True,
                day=day,
                reference=str(reference),
                implied=str(implied),
                archived_cash=cash,
                archived_cap=cap,
                notice=notice,
                record=record,
                factors=[(d, str(x)) for d, x in pairs[-2:]],
            )
            if D(cap):
                changes = {
                    r["END_DATE"][:10]: int(r["TOTAL_SHARES"])
                    for r in f.stage.market.m.reports(f.raw.OUT, "equity")
                    if f.stage.market.issuer(r) == c
                    and r["NOTICE_DATE"][:10] <= notice
                    and r["END_DATE"][:10] <= day
                }
                ratio = D(changes[day]) / changes[max(d for d in changes if d < day)]
                adjusted = (before - (ratio - 1) * D(cash) / D(cap)) / ratio
                if listed.get((c, day)) != notice or abs(adjusted - reference) > D(".005"):
                    raise ValueError("Share-listing mismatch")
                proof[c].update(implied_by_shares=str(adjusted))
    return proof


def annual_data(year: str) -> tuple:
    panel, events, listed, _ = rh.inputs(max(year, "2025"))
    extra = {}
    if year == "2024":
        stop = panel.dates.index("2024-12-31") + 1
        extra = reference_checks(panel, events, listed)
        # Local view only. Relax no general tolerance and retain both source flags in proof.
        flags = panel.anomalies[:, :stop].copy()
        for c, v in extra.items():
            flags[panel.codes.index(c), panel.dates.index(v["day"])] = False
        panel = replace(
            panel,
            dates=panel.dates[:stop],
            bars=panel.bars[:, :stop],
            anomalies=flags,
            cash=panel.cash[:, :stop],
            multiplier=panel.multiplier[:, :stop],
        )
    return panel, events, listed, extra


def prepare(year: str, plans: dict) -> tuple:
    from qtrade.backtest.swing_runoff import reserve_exit

    panel, events, listed, extra = annual_data(year)
    prepared = {}
    for mode in ("base", "screen"):
        schedule = {k: list(v) for k, v in plans[mode].items()}
        args, unknown, proof = rh.prepare(panel, events, listed, schedule, year)
        days = args[-2]
        if (
            len(days) != old.COUNTS[year]
            or reserve_exit(days, schedule) != schedule
            or len(schedule) != (9 if year == "2026" else 12)
        ):
            raise ValueError("Changed rebalance calendar")
        proof["reference_checks"] = extra
        prepared[mode] = args, unknown, proof
    if any(list(v) != list(plans["base"][d]) for d, v in plans["half"].items()):
        raise ValueError("Half must preserve the original names")
    prepared["half"] = prepared["base"]
    return prepared


def run(preflight: bool = False) -> None:
    from qtrade.backtest import batch_swing
    from qtrade.execution import historical_account
    from qtrade.risk import research_rules

    old.limits()
    temp = Path(os.environ["HOLDOUT_ROOT"]).resolve()
    sources = [Path(__file__), old.vw.PATCH, rh.base.PATCH, rh.YTD]
    for mod in (app, batch_swing, historical_account, research_rules):
        path = Path(mod.__file__).resolve()
        if not path.is_relative_to(temp):
            raise ValueError("Not the isolated historical engine")
        sources.append(path)
    started = time.monotonic()
    targets, labels = freeze()
    if not preflight:
        OUT.mkdir(exist_ok=False)
        lock = rh.save(
            OUT / "lock.json",
            dict(
                plan=PIN,
                inputs=EVIDENCE,
                parent=PARENT,
                targets=targets,
                labels=labels,
                sources={p.name: f.raw.fingerprint(p) for p in sources},
            ),
        )
    receipts = {}
    for year in old.COUNTS:
        prepared = prepare(year, targets[year])
        print("Inputs verified:", year, f.stage.usage(started), flush=True)
        if preflight:
            continue
        for mode in app.MODES:
            args, unknown, proof = prepared[mode]
            tape, events, _, _, days, _ = args
            key = year + "/" + mode
            dest = OUT / key
            dest.mkdir(parents=True, exist_ok=False)
            start = rh.save(dest / "start.json", dict(lock=lock, year=year, mode=mode, proof=proof))
            try:
                stats, book = app.replay(*args, weights=targets[year][mode], labels=labels[year])
                ledger = rh.save(dest / "ledger.json", book)
                unpaid, alerts = rh.base.reconcile(book, events, unknown)
                if alerts:
                    raise ValueError("Unconfirmed corporate action " + str(alerts))
                app.audit(book, tape, events, stats)
                old.metrics.check_metrics(book["marks"], days, stats)
                stats.update(unpaid=unpaid, status="reconciled")
                digest = rh.save(dest / "summary.json", stats)
                receipts[key] = rh.save(
                    dest / "receipt.json", dict(start=start, ledger=ledger, summary=digest)
                )
                print(key, "reconciled", flush=True)
            except Exception as exc:
                receipts[key] = rh.save(dest / "failed.json", dict(start=start, error=repr(exc)))
                print(key, "failed", repr(exc), flush=True)
    if not preflight:
        rh.save(
            OUT / "audit.json",
            dict(plan=PIN, lock=lock, receipts=receipts, usage=f.stage.usage(started)),
        )
    print("Finished", f.stage.usage(started))


def check() -> None:
    run(preflight=True)


if __name__ == "__main__":
    old.vw.experiment("from scripts.study_risk_application import run; run()")
