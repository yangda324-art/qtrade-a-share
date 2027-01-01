"""Complete the interrupted development audit. Existing orders are immutable."""

from __future__ import annotations

import json
import tarfile
import time
from collections import defaultdict
from decimal import Decimal as D
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from scripts import replay_g150_capital as funds
from scripts import study_g150_blend as trial

engine = funds.study
PREVIOUS = {
    "audit_continuation.json": "ef67fc82ee9993a7522d98ac7161fd2fa753d6605eb477f18a2ba388aee5072f",
    "dividend/failed.json": "2c0b01d2b8e26d53476aa1526376656e0f4f7ad4f5ccf6c7e10449f41f55ab1a",
    "dividend/ledger.json": "8ef0194baa9e7394ee9706293c42e986feea2d54fff8dbd4040db4bebc4d8db9",
    "dividend/start.json": "77dbb4de607c294bec6098bff50b677772e8fd5d4106ec1dca1a0e179280c6db",
    "dividend/summary.json": "5094ef29f2dbca45920ff9304eb8485defeaafa62559b2a1e47ce9e21f05b8bd",
    "dividend_inputs.json": "defe845912045749cc9a3852a3a8428c4a4b2a881d4fabc56b7d35e7731e68ee",
    "lock.json": "ae414ac64f0e14a9f14aff8df2b6793e4a002a45b9c85101190bcc53f0636aa7",
    "lowvol/ledger.json": "b11607de225262662ea47ba76275fe3b41ecd84452dcddea491706a3e6f51cb3",
    "lowvol/start.json": "77dbb4de607c294bec6098bff50b677772e8fd5d4106ec1dca1a0e179280c6db",
    "lowvol/summary.json": "6b73cfdd6c0c82a64e59f0bb26043d24a4c5f00fea49102fe4c0ff82f4dfd98a",
    "lowvol_inputs.json": "74a1d7ec351f24ba3fc6b10d01fda73e89793ca4003e60df617c81352080eafe",
    "momentum/failed.json": "cf77aff61ef460d957e2acfbdf57abe20ea0ac890e6f208359881da0a0624730",
    "momentum/ledger.json": "b47a456e03da60a67a99debcf2fa7c104108522e4d785a6138e16de1823c7f11",
    "momentum/start.json": "77dbb4de607c294bec6098bff50b677772e8fd5d4106ec1dca1a0e179280c6db",
    "momentum_inputs.json": "89ade1499cbd2f5b798635da42a05da5c2a9851328c671e28392772cde836c92",
}
ISSUES = {
    "dividend": ("sh.601916", "2023-06-27", "2023-06-26", "2023-07-06", 6600),
    "momentum": ("sh.601015", "2021-07-08", "2021-07-07", "2021-07-16", 2200),
}


def rights_evidence(tape: dict, unknown: dict, events: dict, mode: str) -> dict:
    early = engine.feed.early
    code, day, halt, listing, qty = ISSUES[mode]
    records, _ = engine.feed.equity(False)
    (row,) = [
        r
        for r in records
        if early.market.issuer(r) == code
        and r["END_DATE"][:10] == day
        and r["CHANGE_REASON"] == "配售A股上市"
    ]
    with tarfile.open(engine.checked(early.raw.ARCHIVE, early.raw.PIN), "r:") as archive:
        f = archive.getmember(f"raw/adj_factors/CN_SSE_{code[3:]}.parquet")
        if not f.isfile() or f.size > 2**20:
            raise ValueError("Invalid evidence")
        with archive.extractfile(f) as stream:
            records = (
                pq.ParquetFile(pa.BufferReader(stream.read())).read(use_threads=False).to_pylist()
            )
    factors = sorted(
        (r["dividOperateDate"], D(r["backAdjustFactor"]))
        for r in records
        if r["code"] == code and r["dividOperateDate"] <= day
    )
    prior, ref = map(lambda x: D(str(x)), unknown[code, day])
    if (
        (code, day) in events
        or row["LISTING_DATE"][:10] != listing
        or not factors[-2][0] < day == factors[-1][0]
        or abs(prior * factors[-2][1] / factors[-1][1] - ref) > D(".005")
        or tape[day][code]["preclose"] != float(ref)
        or tape[halt][code]["vendor_trade_status"] != "0"
    ):
        raise ValueError("Unconfirmed rights issue or halt")
    return dict(
        code=code,
        day=day,
        prior=str(prior),
        reference=str(ref),
        evidence=row["CHANGE_REASON"],
        listing=row["LISTING_DATE"][:10],
        notice=row["NOTICE_DATE"][:10],
        shares=qty,
        subscribe=False,
        factors=[str(v) for _, v in factors[-2:]],
    )


def audit_existing(book: dict, prepared: tuple, events: dict, mode: str) -> tuple:
    from qtrade.backtest import batch_swing as b
    from qtrade.backtest import size_diversification

    args, unknown, _ = prepared
    tape, actions, endings, _, days, plan = args
    recv, alerts = engine.feed.RH.base.reconcile(book, actions, unknown)
    proof = rights_evidence(tape, unknown, events, mode)
    if (
        alerts
        != [
            dict(
                code=proof["code"],
                date=proof["day"],
                shares=proof["shares"],
                close=float(proof["prior"]),
                reference=float(proof["reference"]),
            )
        ]
        or book["schedule"] != plan
        or book["weights"] != engine.equal_weights(plan)
    ):
        raise ValueError("Not the original isolated exception")
    # Re-account the saved fills exactly. No signal or order-generation calls.
    account = b.SwingAccount(b.START, [b.CorporateAction.from_event(e) for e in actions])
    trades = defaultdict(list)
    for e in book["journal"]:
        if e["kind"] == "fill":
            trades[e["date"]].append(e)
    nav, exposure = [float(b.START)], []
    for m, day in zip(book["marks"], days, strict=True):
        account.begin_day(day)
        for f in trades[day]:
            account.trade(f["code"], f["side"], f["quantity"], D(f["price"]))
        account.close_day()
        mark = account.valuation(tape[day], endings)
        if any(
            m[k] != mark[k]
            for k in ("date", "net_assets", "market_value", "cash", "receivables", "tax_reserve")
        ):
            raise ValueError("Existing ledger diverged " + day)
        nav.append(mark["net_assets"])
        exposure.append(mark["market_value"] / nav[-1])
    if account.journal != book["journal"]:
        raise ValueError("Changed fill or entitlement")
    stats = b.summary(account, nav, exposure)
    stats.update(unpaid=recv, total_cost=round(sum(stats["costs"].values()), 2))
    ex = {(a["code"], a["ex_date"]) for a in actions}
    stats["audit"] = size_diversification.audit(book, stats, tape, ex, 20, window=2)
    engine.r.old.metrics.check_metrics(book["marks"], days, stats)
    return stats, proof


def resume() -> None:
    start = time.monotonic()
    engine.r.old.limits()
    root = trial.OUT / "development"
    if (root / "receipt.json").exists():
        raise FileExistsError("No reruns")
    for key, pin in PREVIOUS.items():
        engine.checked(root / key, pin)
    lock = json.loads((root / "lock.json").read_text())
    rules = lock["rules"]
    if rules["engine"] != engine.mpt.engine() or rules["extension"] != engine.extend():
        raise ValueError("Changed execution")
    engine.checked(trial.PLAN, rules["plan"])
    for k, pin in rules["scripts"].items():
        engine.checked(Path(__file__).with_name(k), pin)
    refs, schedule, ref = trial.source.references(False)
    panel, events, days, plans = trial.source.inputs(False, schedule, trial.source.NAMES)
    verified = trial.rights.local(panel, events)
    if ref != lock["reference"] or plans != lock["plans"]:
        raise ValueError("Changed inputs")
    hashes, inputs, books, proofs = {}, {}, {}, {}
    for mode in trial.source.NAMES:
        hashes[mode] = {key: PREVIOUS[mode + "/" + key + ".json"] for key in ("start", "ledger")}
        inputs[mode] = PREVIOUS[mode + "_inputs.json"]
        book = json.loads((root / mode / "ledger.json").read_text())
        if mode in ISSUES:
            prep = trial.rights.prepare(panel, events, days, plans[mode], False, verified)
            if json.loads(json.dumps(prep[-1])) != json.loads(
                (root / (mode + "_inputs.json")).read_text()
            ):
                raise ValueError("Tape proofs changed")
            with funds.principal(trial.HALF):
                stats, proofs[mode] = audit_existing(book, prep, events, mode)
            print(mode, proofs[mode], engine.mpt.usage(start), flush=True)
            del prep
        if mode != "momentum":
            archived = json.loads((root / mode / "summary.json").read_text())
            if mode == "dividend" and stats != archived:
                raise ValueError("Original audit differs")
            stats = archived
            hashes[mode]["summary"] = PREVIOUS[mode + "/summary.json"]
        books[mode] = book, stats
    result, path = trial.analyze(refs, books)
    hashes["momentum"]["summary"] = engine.save(
        root / "momentum/summary.json", books["momentum"][1]
    )
    supplement = engine.save(
        root / "final_audit.json",
        dict(previous=PREVIOUS, proofs=proofs, script=engine.fingerprint(Path(__file__))),
    )
    path.to_csv(root / "daily.csv", mode="x")
    name = trial.pick(result["screen"])
    result.update(
        lock=PREVIOUS["lock.json"],
        chosen=name,
        passed=result["pairs"][name]["decision"]["passed"],
        accounts=hashes,
        inputs=inputs,
        supplement=supplement,
        daily=engine.fingerprint(root / "daily.csv"),
        resources=engine.mpt.usage(start),
    )
    print(result["screen"], name, flush=True)
    print(engine.save(root / "receipt.json", result), flush=True)
