"""Phase 28: pair four starting balances on the isolated Phase 25 two-day engine."""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import ROUND_HALF_UP
from decimal import Decimal as D
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import audit_g150_holding as diag
from scripts import explore_fixed_validation as curves
from scripts import report_g150_continuous as base
from scripts.replay_g150_continuous import checked, fingerprint, save

study = base.study
NAME = "ashare_g150_capital_v1"
OUT = study.OUT.parent / NAME
PLAN = study.PLAN.parents[1] / NAME / "PLAN.md"
PIN = "ffc7ff667fdc66f0224adf07214f3ff03b3bbf14699bd65aaaabfb282551556f"
REFERENCE = 3_500_000
CAPITALS = (500_000, 1_000_000, 2_000_000, REFERENCE)


@contextmanager
def principal(amount: int) -> Iterator[None]:
    """The original engine imports START by value. Rebind only in the staged worker."""
    from qtrade.backtest import batch_swing, size_diversification, swing_study

    work = Path(os.environ["HOLDOUT_ROOT"]).resolve()
    modules = (batch_swing, size_diversification, swing_study)
    if (
        work == PLAN.parents[2]
        or amount not in CAPITALS
        or not all(Path(m.__file__).resolve().is_relative_to(work) for m in modules)
    ):
        raise ValueError("Must use the isolated historical engine and a frozen balance")
    original = {m: m.START for m in (*modules, study, base, study.r.old.metrics, curves)}
    if any(v != REFERENCE for v in original.values()):
        raise ValueError("Unexpected or nested account balance")
    try:
        for module, old in original.items():
            module.START = type(old)(amount)
        yield
    finally:
        for module, old in original.items():
            module.START = old


def execution(book: dict, tape: dict) -> pd.DataFrame:
    """Reconcile the D1 budget just once; D2 can only use its own remainder."""
    bought = defaultdict(D)
    sell_orders = defaultdict(list)
    for e in book["journal"]:
        if e["kind"] == "fill" and e["side"] == "buy":
            bought[e["date"], e["code"]] += D(e["notional"])
    for a in book["attempts"]:
        if a["side"] == "sell":
            sell_orders[a["date"]].append(a)
    rows = []
    for snapshot in diag.snapshots(book):
        target, first, second, held, _, initial, retries, _ = snapshot
        d1, d2 = first["date"], second["date"]
        if not retries.keys() <= initial.keys() <= set(target):
            raise ValueError("Unpaired purchase")
        requested, first_value, second_value = D(0), D(0), D(0)
        for c, a in initial.items():
            original = D(a["budget"])
            one, two = bought.pop((d1, c), D(0)), bought.pop((d2, c), D(0))
            if one + two > original or (
                two and (c not in retries or two > D(retries[c]["budget"]))
            ):
                raise ValueError("Purchase exceeds original budget")
            requested += original
            first_value += one
            second_value += two
        # Adapt only the required read-only tape fields to Phase 27's raw-row interface.
        q = {}
        for c in set(target).union(held):
            prev = tape[d1][c]
            now = tape[d2][c]
            q[c, d1] = dict(
                volume=str(prev["volume"]),
                amount=str(prev["amount"]),
                tradestatus=prev["vendor_trade_status"],
            )
            q[c, d2] = dict(open=str(now["open"]), close=str(now["close"]))
        bridge = diag.attribute(q, *snapshot)
        sells = sell_orders[d1]
        rows.append(
            dict(
                **bridge,
                first_date=d1,
                requested=float(requested),
                d1_amount=float(first_value),
                d2_amount=float(second_value),
                sell_requests=len(sells),
                pending_sells=sum(x["pending"] for x in sells),
            )
        )
    if bought:
        raise ValueError("Purchase outside two-day window")
    return pd.DataFrame(rows)


def summarize(books: list, tape: dict, amount: int) -> tuple:
    book, stats = books[0]
    total, years, path = base.summarize(books)
    if book["marks"][0]["net_assets"] != amount or book["marks"][0]["cash"] != amount:
        raise ValueError("Opening capital mismatch")
    deals = [e for e in book["journal"] if e["kind"] == "fill"]
    turnover = sum(D(e["notional"]) for e in deals)
    value = sum(D(e["notional"]) for e in deals if e["side"] == "buy")
    extra = sum(
        D(e["costs"]["commission"])
        - (D(e["notional"]) * D(".0001")).quantize(D(".01"), rounding=ROUND_HALF_UP)
        for e in deals
    )
    rot = execution(book, tape)
    budget = rot.requested.sum()
    net = book["marks"][-1]["net_assets"] - amount
    if budget <= 0 or len(rot) != total["rotations"] or len(deals) != total["fills"]:
        raise ValueError("Invalid execution scope")
    np.testing.assert_allclose(
        [
            rot.normal.mean(),
            rot.d1_amount.sum() + rot.d2_amount.sum(),
            net,
            total["turnover"],
            total["net"],
        ],
        [total["later"], float(value), stats["net"], float(turnover / amount), net / amount],
        rtol=1e-10,
        atol=1e-7,
    )
    total.update(
        principal=amount,
        profit=round(net, 2),
        buy_ratio=float(value) / budget,
        initial_ratio=rot.d1_amount.sum() / budget,
        requested=budget,
        bought=float(value),
        target_count=rot.targets_held.mean(),
        volume_gap=rot.volume.mean(),
        lot_gap=rot.rounding.mean(),
        fee_floor=float(extra),
        sell_requests=int(rot.sell_requests.sum()),
        pending_sells=int(rot.pending_sells.sum()),
        sell_pending_ratio=(
            float(rot.pending_sells.sum() / rot.sell_requests.sum())
            if rot.sell_requests.sum()
            else None
        ),
    )
    return total, years, path, rot


def assess(rows: dict) -> dict:
    big, medium = rows[str(REFERENCE)], rows["2000000"]
    fill = medium["buy_ratio"] - big["buy_ratio"]
    normal = medium["later"] - big["later"]
    gap = big["volume_gap"] - medium["volume_gap"]
    return dict(
        fill_diff=fill,
        normal_diff=normal,
        extra_volume_gap=gap,
        size_issue=bool(fill >= 0.03 and normal >= 0.03 and gap > 0),
        performance_issue=bool(big["cagr"] < medium["cagr"] and big["sharpe"] < medium["sharpe"]),
    )


def run(development: str | None = None) -> None:
    study.r.old.limits()
    start = time.monotonic()
    checked(PLAN, PIN)
    validation = development is not None
    phase = "validation" if validation else "development"
    dest = OUT / phase
    if dest.exists():
        raise FileExistsError("Refusing to repeat a historical account")
    rules = dict(
        plan=PIN,
        amounts=list(CAPITALS),
        window=2,
        engine=study.mpt.engine(),
        extension=study.extend(),
        scripts={
            p.name: fingerprint(p)
            for p in (
                Path(__file__),
                Path(diag.__file__),
                Path(diag.prior.__file__),
                Path(study.__file__),
                Path(base.__file__),
                Path(study.feed.__file__),
                Path(curves.__file__),
                Path(study.r.old.metrics.__file__),
            )
        },
    )
    if validation:
        d = OUT / "development"
        dev = json.loads(checked(d / "receipt.json", development).read_text())
        if json.loads(checked(d / "lock.json", dev["lock"]).read_text())["rules"] != rules or dev[
            "assessment"
        ] != assess(dev["totals"]):
            raise ValueError("Development freeze mismatch")
    ref = base.TEST if validation else base.DEV
    original = base.accounts(phase, ref)["2"]
    prepared = study.feed.prepare(validation)
    args, unknown, proof = prepared
    tape, actions, _, _, days, plan = args
    book, stats = original[0]
    if (
        book["schedule"] != plan
        or [m["date"] for m in book["marks"]] != days
        or book["weights"] != study.equal_weights(plan)
        or any(D(x) != D(".8") for x in book["caps"].values())
    ):
        raise ValueError("Reference selection, dates or weights differ")
    from qtrade.backtest import size_diversification

    ex = {(e["code"], e["ex_date"]) for e in actions}
    recv, alerts = study.feed.RH.base.reconcile(book, actions, unknown)
    if (
        alerts
        or recv != stats["unpaid"]
        or size_diversification.audit(book, stats, tape, ex, 20, window=2) != stats["audit"]
    ):
        raise ValueError("Baseline audit mismatch")
    print("baseline verified", phase, study.mpt.usage(start), flush=True)
    dest.mkdir(parents=True)
    lock = save(
        dest / "lock.json",
        dict(rules=rules, development=development, reference=ref, targets=plan, inputs=proof),
    )
    totals, hashes = {}, {}
    years, paths, rotations = [], [], []
    # Confirm the 350w account before starting any of the three new accounts.
    for amount in (REFERENCE, *CAPITALS[:-1]):
        key = str(amount)
        with principal(amount):
            if amount == REFERENCE:
                books = original
            else:
                directory = dest / key
                hashes[key], _ = study.replay(directory, 2, prepared, lock)
                books = [
                    tuple(
                        json.loads(checked(directory / (k + ".json"), hashes[key][k]).read_text())
                        for k in ("ledger", "summary")
                    )
                ]
            if any(books[0][0][k] != book[k] for k in ("schedule", "caps", "weights")):
                raise ValueError("Portfolio rules differ")
            total, annual, path, rot = summarize(books, tape, amount)
            if path.index.tolist() != days:
                raise ValueError("Unpaired dates")
            print(
                amount,
                {
                    k: round(total[k], 5)
                    for k in ("cagr", "sharpe", "drawdown", "later", "buy_ratio", "volume_gap")
                },
                flush=True,
            )
            totals[key] = total
            years.extend(dict(principal=amount, **r) for r in annual)
            paths.append(path.reset_index().assign(principal=amount))
            rotations.append(rot.assign(principal=amount))
        study.mpt.usage(start)
    files = {}
    for name, frame in (
        ("daily", pd.concat(paths)),
        ("rotations", pd.concat(rotations)),
        ("years", pd.DataFrame(years)),
        ("summary", pd.DataFrame(totals.values())),
    ):
        path = dest / (name + ".csv")
        frame.sort_values("principal", kind="stable").to_csv(path, index=False, mode="x")
        files[name] = fingerprint(path)
    verdict = assess(totals)
    receipt = save(
        dest / "receipt.json",
        dict(
            phase=phase,
            lock=lock,
            accounts=hashes,
            files=files,
            totals=totals,
            assessment=verdict,
            resources=study.mpt.usage(start),
        ),
    )
    print("decision", verdict, receipt, flush=True)
