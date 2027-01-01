"""Single 2024 batch per eligible model; apply research-only changes in a temporary tree."""

from __future__ import annotations

import gzip
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from decimal import Decimal as D
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import ashare_workspace as workspace
from scripts import study_fixed_validation as v

f = v.frozen
PATCH = f.PLAN.with_name("replay.patch")
GATE = "82b6ebae06360fad4f09ef5012aa2f77c9fc4080eaa9207e3ad2fe6313b01ad8"


def launch(command: list[str]) -> None:
    with tempfile.TemporaryDirectory(prefix="validation_") as tmp:
        work = Path(tmp)
        workspace.stage_engine(work)
        subprocess.run(["git", "apply", str(PATCH)], cwd=work, check=True)
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join([str(work / "src"), str(workspace.ROOT)]),
            VALIDATION_TEMP=tmp,
        )
        subprocess.run([sys.executable, "-B", *command], env=env, cwd=workspace.ROOT, check=True)


def schedules(out: Path, clock: pd.DataFrame, dates: list[str]) -> dict:
    audit = json.loads(f.checked(out / "validation.json", GATE).read_text())
    f.checked(out / "predictions.json", audit["predictions"])
    f.checked(out / "summary.csv", audit["files"]["summary.csv"])
    tab = pd.read_csv(out / "summary.csv", float_precision="round_trip")
    plans = {r.model: {} for _, r in tab.iterrows() if all(v.gates(r).values())}
    if list(plans) != audit["eligible"]:
        raise ValueError("Gate mismatch")
    v.locked(out, clock)
    for row in clock.iloc[::4].itertuples():
        j = dates.index(row.signal)
        if dates[j + 21] != row.exit or j + 26 >= len(dates):
            raise ValueError("No full holding period and five retry sessions")
        with np.load(out / (row.signal + ".npz")) as block:
            codes, scores = block["codes"], block["scores"]
        for name, plan in plans.items():
            order = np.lexsort((codes, -scores[:, f.MODELS.index(name)]))
            plan[row.signal] = codes[order[:20]].tolist()
    for plan in plans.values():
        plan[dates[dates.index(max(plan)) + 20]] = []
    return plans


def delistings(sources: dict, codes: list[str]) -> dict:
    ends = {}
    for market in ["sh", "sz"]:
        key = market + "_ends.json.gz"
        with gzip.open(f.checked(f.raw.OUT / key, sources[key]), "rb") as stream:
            for match in re.finditer(
                rb'\["[0-9]{6}", "[^"]*", "[^"]*", "2024-\d\d-\d\d"\]', stream.read()
            ):
                num, _, _, end = json.loads(match.group())
                c = market + "." + num
                if c in codes:
                    ends[c] = end
    return ends


def distributions(
    sources: dict, codes: list[str], relevant: set, days: list[str], bad: np.ndarray
) -> tuple:
    from scripts.study_elastic_market import payment

    actions, proof, hashes = {}, {}, {}
    listed = {}
    for r in f.dated_rows(sources, "equity", "END_DATE"):
        if "转增股上市" in (r["CHANGE_REASON"] or "") and r["LISTING_DATE"]:
            listed[f.stage.market.issuer(r), r["LISTING_DATE"][:10]] = r["NOTICE_DATE"][:10]
    for r in f.dated_rows(sources, "actions", "EX_DIVIDEND_DATE"):
        key = c, d = f.stage.market.issuer(r), r["EX_DIVIDEND_DATE"][:10]
        if key not in relevant:
            continue
        j = days.index(d)
        notice, record = r["NOTICE_DATE"][:10], r["EQUITY_RECORD_DATE"][:10]
        if key in actions or bad[codes.index(c), j] or not notice <= record == days[j - 1]:
            raise ValueError("Ambiguous distribution: " + str(key))
        cash, bonus, cap = [
            D(str(r[k] or 0)) / 10 for k in ("PRETAX_BONUS_RMB", "BONUS_RATIO", "IT_RATIO")
        ]
        if (f.raw.OUT / "payments" / f"{c}_2024.json.gz").exists():
            e = payment(
                c, d, dict(record=record, notice=notice, cash=cash, bonus=bonus, cap=cap), hashes
            )
            if cash and e["cash_pay_date"] not in days:
                raise ValueError("Invalid payment date")
        else:
            # Mechanical listing only: the share ratio was announced before the record.
            # The register confirms the actual listing day, not a forecast feature.
            if bonus or (cap and key not in listed):
                raise ValueError("Missing listing evidence: " + str(key))
            e = dict(
                event_id=c + ":" + d,
                code=c,
                record_date=record,
                ex_date=d,
                cash_pay_date=None,
                bonus_listing_date=d if cap else None,
                cash_per_share_before_tax=str(cash),
                bonus_per_share=str(bonus),
                capitalization_per_share=str(cap),
            )
        actions[key] = e
        proof[c + ":" + d] = dict(
            announcement=notice,
            listing_record_notice=listed.get(key),
            cash_pay_date=e["cash_pay_date"],
        )
    return actions, proof, hashes


def prepare(manifest: dict, plan: dict) -> tuple:
    codes = sorted(set(sum(plan.values(), [])))
    dates, bars, digest, _, events = f.history(manifest, codes)
    trading = [d for d in dates if d.startswith("2024")]
    sources = manifest["market_sources"]
    ends = delistings(sources, codes)
    cash, mult, bad, _ = f.bd.rights(codes, dates, bars, events)
    relevant = {
        (c, d)
        for t, ls in plan.items()
        for c in ls
        for d in dates[dates.index(t) + 1 : dates.index(t) + 22]
    }
    actions, proof, hashes = distributions(sources, codes, relevant, dates, bad)
    tape = {}
    unresolved = {}
    for j in range(dates.index(trading[0]) - 1, len(dates)):
        d = dates[j]
        rows = tape[d] = {}
        for i, c in enumerate(codes):
            x = bars[i, j]
            if d >= ends.get(c, "9999") or not np.isfinite(x[7]):
                if (c, d) in relevant:
                    raise ValueError("Missing target quotation " + str((c, d)))
                continue
            if not np.isfinite(x[[0, 3, 4, 7, 8]]).all() or min(x[0], x[3], x[4]) <= 0:
                raise ValueError("Invalid quotation " + str((c, d)))
            if x[7] == 0:
                x = x.copy()
                x[5:7] = 0
            elif x[7] != 1 or not np.isfinite(x).all() or min(x[5:7]) <= 0:
                raise ValueError("Ambiguous activity")
            rows[c] = f.stage.market.row(c, d, x)
            if (c, d) not in actions and (bad[i, j] or cash[i, j] or mult[i, j] != 1):
                unresolved[c, d] = (float(bars[i, j - 1, 3]), float(x[4]))
    evidence = dict(tape=digest, payments=hashes, distributions=proof, endings=ends)
    return (tape, list(actions.values()), ends, dates, trading, plan), unresolved, evidence


def reconcile(ledger: dict, actions: list, unresolved: dict) -> tuple:
    by_day = defaultdict(list)
    for e in ledger["journal"]:
        by_day[e["date"]].append(e)
    unpaid = {e["event_id"] for e in actions if e["cash_pay_date"] is None}
    held = Counter()
    alerts = []
    recv = D(0)
    for mark in ledger["marks"]:
        d = mark["date"]
        for c, q in held.items():
            if q and (c, d) in unresolved:
                close, ref = unresolved[c, d]
                alerts.append(dict(code=c, date=d, shares=q, close=close, reference=ref))
        for e in by_day[d]:
            c = e["code"]
            if e["kind"] == "fill":
                if (c, d) in unresolved:
                    raise ValueError("Unresolved reference on a fill")
                held[c] += e["quantity"] * (1 if e["side"] == "buy" else -1)
            elif e["kind"] == "ex_entitlement":
                held[c] += e["whole_shares"]
                if e["event_id"] in unpaid:
                    recv += D(e["cash_receivable"])
            elif e["kind"] == "dividend_paid" and e["event_id"] in unpaid:
                raise ValueError("Unverified cash was credited")
            elif e["kind"] == "delisting_valuation":
                held[c] = 0
    if recv != D(str(ledger["marks"][-1]["receivables"])):
        raise ValueError("Open cash claim not supported")
    return float(recv), alerts


def run() -> None:
    from qtrade.backtest import batch_swing, size_diversification
    from qtrade.execution import historical_account

    sys.addaudithook(f.stage._no_network)
    temp = Path(os.environ["VALIDATION_TEMP"]).resolve()
    for mod in (batch_swing, size_diversification, historical_account):
        if not Path(mod.__file__).resolve().is_relative_to(temp):
            raise RuntimeError("Requires isolated historical ledger")
    start = time.monotonic()
    manifest, clock, _ = f.protocol()
    dates = json.loads((f.PANEL / "calendar.json").read_text())["sessions"]
    plans = schedules(f.OUT, clock, dates)
    prepared = {model: prepare(manifest, plan) for model, plan in plans.items()}
    out = f.OUT / "replay"
    out.mkdir()
    for model, (args, unresolved, evidence) in prepared.items():
        tape, actions, _, _, _, plan = args
        with (out / (model + "_start.json")).open("x") as stream:
            json.dump(
                dict(
                    gate=GATE,
                    model=model,
                    plan=plan,
                    inputs=evidence,
                    script=f.raw.fingerprint(Path(__file__)),
                    patch=f.raw.fingerprint(PATCH),
                ),
                stream,
                indent=2,
            )
        stats, ledger = batch_swing.batch_replay(*args)
        with (out / (model + "_ledger.json")).open("x") as stream:
            json.dump(ledger, stream)
        if "invalid" not in stats:
            recv, alerts = reconcile(ledger, actions, unresolved)
            stats.update(
                unpaid=recv, alerts=alerts, total_cost=round(sum(stats["costs"].values()), 2)
            )
            ex = {(e["code"], e["ex_date"]) for e in actions}
            stats["audit"] = size_diversification.audit(ledger, stats, tape, ex, 20)
            stats["status"] = "unverified_reference" if alerts else "reconciled"
        with (out / (model + "_summary.json")).open("x") as stream:
            json.dump(stats, stream, indent=2)
        print(model, stats, flush=True)
    print(f.stage.usage(start))


if __name__ == "__main__":
    launch(["-c", "from scripts.replay_fixed_validation import run; run()"])
