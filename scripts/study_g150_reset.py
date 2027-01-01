"""Phase 34: synchronize the two historical account clocks and settle internal cash."""

from __future__ import annotations

import gc
import importlib
import json
import os
import subprocess
import time
from collections import defaultdict
from decimal import ROUND_DOWN
from decimal import Decimal as D
from pathlib import Path

import pandas as pd

from scripts import study_g150_allocation as previous

NAME = "ashare_g150_reset_v1"
PLAN = previous.PLAN.parents[1] / NAME / "PLAN.md"
OUT = previous.OUT.parent / NAME
PIN = "74cc46d7a316fb4e1eb7d4189746e74ea2ba60a9f87450d5a7f523fae6ca7181"
PATCH = "7babdb902db489cd9048fdd6d242a3de47120ffcf0b51b498cc451c5402d4e08"
PREVIOUS_SHA = "b545788a47c3c90eab766e5d4cb3fd74269ad2c7dc057e365f0c8fbe3adcbd41"
MODES = ("drift", "d20", "d60", "d120", "band")
LEGS = ("g150", "lowvol")
ZERO = D(0)
CENT = D(".01")


def trigger(mode: str, offset: int, left: D, right: D) -> bool:
    if mode not in MODES or min(left, right) <= 0:
        raise ValueError("Invalid strategy or account value")
    if offset <= 0 or mode == "drift":
        return False
    if mode == "band":
        return 5 * max(left, right) > 3 * (left + right)
    return offset % int(mode[1:]) == 0


def transfer(left: dict, right: dict) -> tuple[D, D]:
    """Positive flow goes to G150. Use only prior close settled cash, never receivables."""
    delta = (D(str(right["net_assets"])) - D(str(left["net_assets"]))) / 2
    delta = delta.quantize(CENT, rounding=ROUND_DOWN)
    donor = right if delta > 0 else left
    free = D(str(donor["cash"])) - D(str(donor["tax_reserve"]))
    paid = min(abs(delta), max(ZERO, free))
    return delta, paid.copy_sign(delta)


def judge(row: dict, base: dict) -> dict:
    if row["years"].keys() != base["years"].keys() or not row["years"]:
        raise ValueError("Unpaired years")
    wins = sum(int(x["sharpe"] > base["years"][y]["sharpe"]) for y, x in row["years"].items())
    growth = row["cagr"] - base["cagr"]
    relief = base["drawdown"] - row["drawdown"]
    checks = dict(
        active=row["count"] > 0,
        improvement=growth >= 0.005 - 1e-12 or relief >= 0.01 - 1e-12,
        floor=min(growth, relief) >= -0.005 - 1e-12,
        sharpe=row["sharpe"] >= base["sharpe"],
        stability=wins * 3 >= 2 * len(row["years"]),
    )
    return dict(
        wins=wins, checks={k: bool(v) for k, v in checks.items()}, passed=all(checks.values())
    )


def choose(results: dict) -> str:
    if set(results) != set(MODES):
        raise ValueError("Missing development result")
    active = [k for k in MODES[1:] if results[k]["count"]]
    valid = [k for k in active if judge(results[k], results["drift"])["passed"]]
    eligible = valid or active
    if not eligible:
        return "drift"
    best = max(results[k]["sharpe"] for k in eligible)
    near = [k for k in eligible if results[k]["sharpe"] >= best - 0.02 - 1e-12]
    return min(near, key=lambda k: (results[k]["count"], results[k]["drawdown"], MODES.index(k)))


def stage() -> dict:
    from qtrade.backtest import batch_swing, size_diversification
    from scripts import replay_g150_continuous as engine

    work = Path(os.environ["HOLDOUT_ROOT"]).resolve()
    modules = {
        batch_swing: "806750701463623f4f22c021d4dcddc82950862de51b59c25983fbba98ac61fa",
        size_diversification: "c69e2e979bc7ab0d6f432443d3914326dab5fe4f1f47fb138562adffdf1e3d1b",
    }
    if work == PLAN.parents[2] or not all(
        Path(m.__file__).resolve().is_relative_to(work) for m in modules
    ):
        raise ValueError("Requires temporary historical engine")
    patch = engine.checked(PLAN.with_name("paired.patch"), PATCH)
    subprocess.run(["git", "apply", str(patch)], cwd=work, check=True)
    for module, sha in modules.items():
        engine.checked(Path(module.__file__), sha)
        importlib.reload(module)
    return {m.__name__: sha for m, sha in modules.items()}


def start(ready: tuple):
    from qtrade.backtest import batch_swing
    from scripts.replay_g150_continuous import equal_weights

    *inputs, plan = ready[0]
    weights = equal_weights(plan)
    return batch_swing.funded_sessions(
        *inputs, dict(plan), caps=dict.fromkeys(weights, 0.8), weights=weights, window=2
    )


def pair(mode: str, tapes: dict) -> tuple:
    """Both engines pause before day t. Decide from paired t-1 marks, then advance both."""
    days, plan = tapes["g150"][0][-2:]
    initial, end = days.index(min(plan)), max(plan)
    engines = [start(tapes[k]) for k in LEGS]
    states = [next(g) for g in engines]
    finished, moves = [], []
    for i, day in enumerate(days):
        if any(d != day or len(b["marks"]) != i for d, b in states):
            raise ValueError("Mismatched clocks")
        flow = ZERO
        if i > initial + 1 and days[i - 1] < end:
            left, right = (book["marks"][-1] for _, book in states)
            x, y = (D(str(r["net_assets"])) for r in (left, right))
            if trigger(mode, i - 1 - initial, x, y):
                request, flow = transfer(left, right)
                moves.append(
                    dict(
                        signal=days[i - 1],
                        date=day,
                        g150_before=float(x / (x + y)),
                        requested=str(request),
                        flow=str(flow),
                        shortfall=str(abs(request - flow)),
                        off_cycle=days[i - 1] not in plan,
                    )
                )
        for side, engine in enumerate(engines):
            try:
                states[side] = engine.send(flow if side == 0 else -flow)
            except StopIteration as stop:
                acct, book = stop.value
                if isinstance(acct, dict) or day != days[-1]:
                    raise ValueError(f"Incomplete {mode} {LEGS[side]} ledger: {acct}") from stop
                finished.append((acct, book))
    if len(finished) != 2:
        raise ValueError("Unclosed portfolios")
    return finished, moves


def audit(acct, book: dict, prepared: tuple, moves: list, sign: int) -> dict:
    from qtrade.backtest import size_diversification as size
    from scripts import prepare_g150_continuous as feed

    args, unknown, _ = prepared
    tape, actions, _, _, days, plan = args
    transfers = [(m["date"], sign * D(m["flow"])) for m in moves if D(m["flow"])]
    if transfers != [
        (e["date"], D(e["amount"])) for e in book["journal"] if e["kind"] == "internal"
    ]:
        raise ValueError("Unpaired cash")
    extra = {m["signal"] for m in moves if m["off_cycle"] and D(m["flow"])}
    if set(book["schedule"]) != set(plan) | extra or [m["date"] for m in book["marks"]] != days:
        raise ValueError("Changed dates")
    for d, names in book["schedule"].items():
        latest = max(x for x in plan if x <= d)
        if names != plan[latest]:
            raise ValueError("Selection changed")
    paid, alerts = feed.RH.base.reconcile(book, actions, unknown)
    if alerts or acct.active_cycles or acct.fractions:
        raise ValueError(f"Unresolved event or holding: {alerts}")
    pnl = acct.completed_pnls()
    frozen = [c for c in acct.cycles if "delisting_mark" in c]
    unrealized = sum(
        (
            c["delisting_mark"] + c["sells"] + c["dividends"] - c["buys"] - c["tax_reserve"]
            for c in frozen
        ),
        ZERO,
    )
    profit = D(str(book["marks"][-1]["net_assets"])) - D(500000) - sum(x for _, x in transfers)
    if abs(sum(pnl) + float(unrealized - profit)) > 1e-5:
        raise ValueError("Cycle P&L does not reconcile")
    fills = [r for r in book["journal"] if r["kind"] == "fill"]
    parts = defaultdict(D)
    for e in fills:
        for key, value in e["costs"].items():
            parts[key] += D(value)
    stats = dict(
        net=float(profit),
        fills=len(fills),
        cycles=len(pnl),
        win_rate=sum(x > 0 for x in pnl) / len(pnl),
        unpaid=paid,
        delisted_value=float(sum(c["delisting_mark"] for c in frozen)),
        costs={k: float(v) for k, v in parts.items()},
        total_cost=float(sum(parts.values())),
    )
    ex = {(e["code"], e["ex_date"]) for e in actions}
    stats["audit"] = size.audit(book, stats, tape, ex, 20, window=2)
    return stats


def measure(books: list, moves: list) -> tuple:
    from scripts import study_g150_blend as blend

    blend.conflicts(books[0][0], books[1][0])
    result, years, frame = blend.account(books, 1_000_000)
    if abs(sum(s["net"] for _, s in books) - result["profit"]) > 1e-5:
        raise ValueError("Transfer counted as profit")
    frame["g150_weight"] = (
        pd.Series({m["date"]: m["net_assets"] for m in books[0][0]["marks"]}) / frame.net_assets
    )
    if not frame.g150_weight.between(0, 1).all():
        raise ValueError("Unpaired sleeves")
    result.update(
        years=years,
        count=sum(D(m["flow"]) != ZERO for m in moves),
        signals=len(moves),
        off_cycle=sum(m["off_cycle"] and D(m["flow"]) != ZERO for m in moves),
        shortfalls=sum(D(m["shortfall"]) > 0 for m in moves),
        transferred=float(sum(abs(D(m["flow"])) for m in moves)),
        deviations=float((frame.g150_weight - 0.5).abs().mean()),
        min_weight=frame.g150_weight.min(),
        max_weight=frame.g150_weight.max(),
        costs_by_type={
            k: round(sum(s["costs"][k] for _, s in books), 2) for k in books[0][1]["costs"]
        },
    )
    return result, frame


def read(phase: str, digest: str) -> tuple:
    from scripts.replay_g150_continuous import checked

    root = OUT / phase
    meta = json.loads(checked(root / "receipt.json", digest).read_text())
    lock = json.loads(checked(root / "lock.json", meta["lock"]).read_text())
    if lock["phase"] != phase or lock["modes"] != list(meta["results"]):
        raise ValueError("Invalid result set")
    for file, sha in meta["files"].items():
        checked(root / file, sha)
    if phase == "development" and (
        lock["development"] or choose(meta["results"]) != meta["chosen"]
    ):
        raise ValueError("Unverified selection")
    return meta, lock


def run(development: str | None = None) -> None:
    from scripts import replay_g150_capital as funds
    from scripts import report_g150_blend as prior

    study = funds.study
    start_time = time.monotonic()
    study.r.old.limits()
    study.feed.early.offline()
    study.checked(PLAN, PIN)
    study.checked(Path(previous.__file__), PREVIOUS_SHA)
    rules = dict(
        plan=PIN,
        script=study.fingerprint(Path(__file__)),
        original=prior.RECEIPTS,
        previous=PREVIOUS_SHA,
        engine=study.mpt.engine(),
        extension=study.extend(),
        patch=PATCH,
        staged=stage(),
    )
    validation = development is not None
    phase = "validation" if validation else "development"
    root = OUT / phase
    if root.exists():
        raise FileExistsError(root)
    selected = None
    modes = MODES
    if validation:
        dev, lock = read("development", development)
        if rules != lock["rules"]:
            raise ValueError("Development code changed")
        selected = dev["chosen"]
        modes = tuple(dict.fromkeys(("drift", selected)))
    refs, plans, proofs, original, meta = previous.original(phase)
    if any(original[k] != rules[k] for k in ("engine", "extension")):
        raise ValueError("Historical engine changed")
    days = [r["date"] for r in refs["g150", 50][0]["marks"]]
    if (days[0][:4], days[-1][:4]) != (("2024", "2026") if validation else ("2020", "2023")):
        raise ValueError("Wrong dates")
    dates = sorted(plans["g150"])
    if dates != sorted(plans["lowvol"]) or dates != study.feed.schedule(days, dates[0]):
        raise ValueError("Signal grid changed")
    tapes = {}
    for leg in reversed(LEGS):
        ready = previous.prepare(leg, validation, plans)
        if ready[0][-2] != days or ready[0][-1] != plans[leg] or ready[-1] != proofs[leg]:
            raise ValueError("Changed inputs: " + leg)
        tapes[leg] = ready
        gc.collect()
        print(phase, leg, study.mpt.usage(start_time), flush=True)
    root.mkdir(parents=True)
    seal = study.save(
        root / "lock.json", dict(phase=phase, development=development, rules=rules, modes=modes)
    )
    results, files, paths = {}, {}, []
    for mode in modes:
        print("starting", mode, flush=True)
        try:
            with funds.principal(500_000):
                finished, moves = pair(mode, tapes)
                accounts = []
                for leg, (acct, book), sign in zip(LEGS, finished, (1, -1), strict=True):
                    stats = audit(acct, book, tapes[leg], moves, sign)
                    if mode == "drift" and book != refs[leg, 50][0]:
                        raise ValueError("Failed to reproduce original " + leg)
                    accounts.append((book, stats))
                row, frame = measure(accounts, moves)
            if mode == "drift" and any(
                row[k] != v for k, v in meta["totals"]["lowvol_blend"].items()
            ):
                raise ValueError("Baseline metrics changed")
            if frame.index.tolist() != days:
                raise ValueError("Mismatched marks")
            results[mode] = row
            paths.append(frame.add_prefix(mode + "_"))
            name = mode + ".json"
            files[name] = study.save(root / name, dict(lock=seal, moves=moves, books=accounts))
            print(
                mode,
                {k: row[k] for k in ("count", "cagr", "drawdown", "sharpe", "costs")},
                study.mpt.usage(start_time),
                flush=True,
            )
        except Exception as exc:
            study.save(root / (mode + "_failure.json"), dict(lock=seal, error=repr(exc)))
            raise
    if selected is None:
        selected = choose(results)
    decisions = {k: judge(row, results["drift"]) for k, row in results.items()}
    passed = decisions[selected]["passed"] and (not validation or dev["passed"])
    pd.concat(paths, axis=1).to_csv(root / "daily.csv", mode="x")
    files["daily.csv"] = study.fingerprint(root / "daily.csv")
    receipt = dict(
        lock=seal,
        files=files,
        results=results,
        chosen=selected,
        decisions=decisions,
        passed=passed,
        resources=study.mpt.usage(start_time),
    )
    print(phase, selected, passed, study.save(root / "receipt.json", receipt), flush=True)
