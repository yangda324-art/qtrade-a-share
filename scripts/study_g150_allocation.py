"""Phase 33: allocate initial cash, never interpolate fills or rebalance the two sleeves."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from scripts import study_g150_blend as blend

NAME = "ashare_g150_allocation_v1"
PLAN = blend.PLAN.parents[1] / NAME / "PLAN.md"
PIN = "e7fc765003ff390d369b1ef04113c686d1f75438fe922cc112b36effadbdf763"
OUT = blend.OUT.parent / NAME
TOTAL = 1_000_000
GRID = (20, 30, 40, 50, 60, 70, 80)
EDGE = 0.005


def assess(results: dict, weight: str) -> dict:
    base, default, current = (results[k] for k in ("100", "50", weight))
    ceiling = min(base["drawdown"], (base["drawdown"] + default["drawdown"]) / 2)
    years = default["annual"]
    if not years or any(r["annual"].keys() != years.keys() for r in (base, current)):
        raise ValueError("Unpaired years")
    wins = sum(int(current["annual"][y] > years[y]) for y in years)
    checks = dict(
        risk=current["drawdown"] <= ceiling + 1e-12,
        growth=current["cagr"] >= default["cagr"] + EDGE - 1e-12,
        sharpe=current["sharpe"] >= default["sharpe"],
        years=wins * 3 >= len(years) * 2,
    )
    checks = {k: bool(v) for k, v in checks.items()}
    return dict(limit=ceiling, wins=wins, checks=checks, passed=all(checks.values()))


def select(results: dict) -> int:
    if set(results) != {str(w) for w in (*GRID, 100)}:
        raise ValueError("Incomplete development grid")
    passed = [w for w in GRID if assess(results, str(w))["passed"]]
    if not passed:
        return 50
    best = max(results[str(w)]["cagr"] for w in passed)
    near = [w for w in passed if results[str(w)]["cagr"] >= best - EDGE - 1e-12]
    return min(near, key=lambda w: (results[str(w)]["drawdown"], abs(w - 50), w))


def balances(w: int) -> tuple[int, int]:
    if w not in GRID:
        raise ValueError("Unregistered allocation")
    first = TOTAL * w // 100
    return first, TOTAL - first


def analyze(books: dict, weights: tuple) -> tuple:
    results, paths = {}, []
    for w in (*weights, 100):
        accounts = [books["g150", w]]
        if w != 100:
            accounts.append(books["lowvol", 100 - w])
            blend.conflicts(accounts[0][0], accounts[1][0])
        for (book, _), amount in zip(accounts, balances(w) if w != 100 else (TOTAL,), strict=True):
            if book["marks"][0]["cash"] != amount:
                raise ValueError("Wrong initial account")
        total, annual, frame = blend.account(accounts, TOTAL)
        part = pd.Series({r["date"]: r["net_assets"] for r in accounts[0][0]["marks"]})
        frame["g150_weight"] = part / frame.net_assets
        if not frame.g150_weight.between(0, 1).all():
            raise ValueError("Unfunded allocation")
        total.update(
            annual={year: row["net"] for year, row in annual.items()},
            avg_g150=frame.g150_weight.mean(),
            end_g150=frame.g150_weight.iloc[-1],
        )
        if w != 100:
            cash, _, _ = blend.account(accounts[:1], TOTAL, balances(w)[1])
            total.update(cash_cagr=cash["cagr"], cash_drawdown=cash["drawdown"])
        results[str(w)] = total
        paths.append(frame.add_prefix(f"w{w}_"))
    path = pd.concat(paths, axis=1)
    if path.isna().any().any():
        raise ValueError("Unpaired daily marks")
    return results, path


def original(phase: str) -> tuple:
    from scripts import replay_g150_capital as funds
    from scripts import report_g150_blend as report

    engine = funds.study
    dev = phase == "development"
    meta, lock = blend.read(phase, report.RECEIPTS[phase])
    rules = lock["rules"]
    if dev:
        rules["scripts"][Path(blend.__file__).name] = meta["reporting_fix"]
    for script, sha in rules["scripts"].items():
        engine.checked(Path(__file__).with_name(script), sha)
    engine.checked(blend.PLAN, rules["plan"])
    engine.checked(blend.rights.ROOT / "evidence.csv", rules["evidence"])
    refs, plan, ref = blend.source.references(not dev)
    if ref != lock["reference"] or meta["chosen"] != "lowvol":
        raise ValueError("Unexpected baseline")
    refdir = funds.OUT / phase
    cap = json.loads(engine.checked(refdir / "receipt.json", ref).read_text())
    base = json.loads(engine.checked(refdir / "lock.json", cap["lock"]).read_text())
    root = blend.OUT / phase
    low = tuple(
        json.loads((root / "lowvol" / f"{k}.json").read_text()) for k in ("ledger", "summary")
    )
    books = {("g150", 100): refs["g150"], ("g150", 50): refs["half"], ("lowvol", 50): low}
    plans = {"g150": plan, "lowvol": lock["plans"]["lowvol"]}
    proofs = {
        "g150": base["inputs"],
        "lowvol": json.loads((root / "lowvol_inputs.json").read_text()),
    }
    return books, plans, proofs, rules, meta


def prepare(mode: str, validation: bool, plans: dict) -> tuple:
    from scripts import prepare_g150_continuous as feed

    if mode == "g150":
        return feed.prepare(validation)
    panel, events, days, targets = blend.source.inputs(validation, plans["g150"], ("lowvol",))
    verified = [] if validation else blend.rights.local(panel, events)
    return blend.rights.prepare(panel, events, days, targets["lowvol"], validation, verified)


def load_accounts(root: Path, seal: str, files: dict, plans: dict, books: dict) -> None:
    from scripts.replay_g150_continuous import checked, equal_weights

    for name, hashes in files.items():
        mode, size = name.split("_")
        start, book, stats = [
            json.loads(checked(root / name / (k + ".json"), hashes[k]).read_text())
            for k in ("start", "ledger", "summary")
        ]
        if (
            start != dict(window=2, lock=seal)
            or book["schedule"] != plans[mode]
            or book["weights"] != equal_weights(plans[mode])
            or (mode, int(size)) in books
        ):
            raise ValueError("Account lock or targets changed")
        books[mode, int(size)] = (book, stats)


def freeze_read(pin: str, rules: dict) -> dict:
    from scripts.replay_g150_continuous import checked

    root = OUT / "development"
    revised = root / "receipt_verified.json"
    dev = json.loads(
        checked(revised if revised.exists() else root / "receipt.json", pin).read_text()
    )
    lock = json.loads(checked(root / "lock.json", dev["lock"]).read_text())
    if revised.exists():
        checked(root / "receipt.json", dev["partial"])
        if lock["rules"]["script"] != dev["before_fix"] or rules["script"] != dev["after_fix"]:
            raise ValueError("Unverified reporting revision")
        lock["rules"]["script"] = dev["after_fix"]
    checked(root / "daily.csv", dev["daily"])
    if (
        lock["rules"] != rules
        or lock["development"] is not None
        or lock["weights"] != list(GRID)
        or dev["chosen"] != select(dev["results"])
    ):
        raise ValueError("Development freeze mismatch")
    return dev


def run(development: str | None = None) -> None:
    from scripts import replay_g150_capital as funds
    from scripts import report_g150_blend as prior

    engine = funds.study
    engine.r.old.limits()
    engine.feed.early.offline()
    start = time.monotonic()
    engine.checked(PLAN, PIN)
    rules = dict(
        plan=PIN,
        script=engine.fingerprint(Path(__file__)),
        sources=prior.RECEIPTS,
        engine=engine.mpt.engine(),
        extension=engine.extend(),
        grid=list(GRID),
        principal=TOTAL,
    )
    validation = development is not None
    phase = "validation" if validation else "development"
    root = OUT / phase
    if root.exists():
        raise FileExistsError(root)
    chosen = freeze_read(development, rules)["chosen"] if validation else None
    weights = tuple(sorted({50, chosen})) if validation else GRID
    books, plans, proofs, old, meta = original(phase)
    if old["engine"] != rules["engine"] or old["extension"] != rules["extension"]:
        raise ValueError("Changed historical engine")
    days = [row["date"] for row in books["g150", 50][0]["marks"]]
    if (days[0][:4], days[-1][:4]) != (("2024", "2026") if validation else ("2020", "2023")):
        raise ValueError("Unexpected calendar")
    root.mkdir(parents=True)
    seal = engine.save(
        root / "lock.json",
        dict(rules=rules, development=development, weights=list(weights), phase=phase),
    )
    files = {}
    new = [w for w in weights if w != 50]
    for side, mode in enumerate(("g150", "lowvol")):
        if not new:
            break
        ready = prepare(mode, validation, plans)
        if ready[0][-2] != days or ready[0][-1] != plans[mode] or ready[-1] != proofs[mode]:
            raise ValueError("Execution inputs differ from original " + mode)
        print("inputs verified", phase, mode, engine.mpt.usage(start), flush=True)
        for w in new:
            amount = balances(w)[side]
            name = f"{mode}_{amount // 10000}"
            # Only extend the capital allowlist in the isolated worker for this single replay.
            with patch.object(funds, "CAPITALS", (amount,)), funds.principal(amount):
                files[name], _ = engine.replay(root / name, 2, ready, seal)
            print(name, engine.mpt.usage(start), flush=True)
        del ready
        gc.collect()
    load_accounts(root, seal, files, plans, books)
    results, daily = analyze(books, weights)
    for key, base in (("100", "g150"), ("50", "lowvol_blend")):
        if any(results[key][k] != value for k, value in meta["totals"][base].items()):
            raise ValueError("Original results changed")
    if chosen is None:
        chosen = select(results)
    decisions = {str(w): assess(results, str(w)) for w in weights}
    daily.to_csv(root / "daily.csv", mode="x")
    receipt = dict(
        lock=seal,
        daily=engine.fingerprint(root / "daily.csv"),
        accounts=files,
        results=results,
        decisions=decisions,
        chosen=chosen,
        passed=decisions[str(chosen)]["passed"],
        resources=engine.mpt.usage(start),
    )
    print(phase, chosen, receipt["passed"], engine.save(root / "receipt.json", receipt), flush=True)
