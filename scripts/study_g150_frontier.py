"""Phase 35. Freeze estimates before using either leg's validation history."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from qtrade.strategies import research_sleeve_mpt as model
from scripts import study_g150_allocation as prev

NAME = "ashare_g150_frontier_v1"
PLAN = prev.PLAN.parents[1] / NAME / "PLAN.md"
OUT = prev.OUT.parent / NAME
PIN = "93fc1efacb41a9ecf68e7b4829a2e560b52f3a933073e337d949de744b613314"
PRIOR = "b545788a47c3c90eab766e5d4cb3fd74269ad2c7dc057e365f0c8fbe3adcbd41"
TOTAL = prev.TOTAL
LEGS = ("g150", "lowvol")


def split(w: float) -> tuple[int, int]:
    if not model.LOW <= w <= model.HIGH:
        raise ValueError("Unregistered allocation")
    g = round(w * TOTAL)
    return g, TOTAL - g


def development_pair(refs: dict) -> pd.DataFrame:
    sleeves = []
    for leg in LEGS:
        marks = refs[leg, 50][0]["marks"]
        nav = pd.DataFrame(marks).set_index("date").net_assets
        if (
            nav.iloc[0] != TOTAL / 2
            or not nav.index.is_monotonic_increasing
            or not nav.index.is_unique
        ):
            raise ValueError("Bad opening account")
        sleeves.append((nav / nav.shift(fill_value=TOTAL / 2) - 1).rename(leg))
    pair = pd.concat(sleeves, axis=1)
    if (
        len(pair) != 970
        or set(pair.index.str[:4]) != {"2020", "2021", "2022", "2023"}
        or pair.isna().any().any()
    ):
        raise ValueError("Not aligned development accounts")
    return pair


def expanding(pair: pd.DataFrame) -> list:
    # Stability diagnostic only. Use drift-adjusted wealth, not constant daily weights.
    years = pair.index.str[:4]
    rows = []
    for y in ("2021", "2022", "2023"):
        past = pair[years < y]
        future = pair[years == y]
        if not len(future) or past.index[-1] >= future.index[0]:
            raise ValueError("Invalid expanding split")
        _, mu, cov = model.moments(past.to_numpy())
        curves = np.cumprod(1 + future.to_numpy(), axis=0)
        for k, w in model.solve(mu, cov).items():
            nav = curves @ np.array([w, 1 - w])
            r = nav / np.r_[1, nav[:-1]] - 1
            rows.append(
                dict(
                    train_end=past.index[-1],
                    start=future.index[0],
                    year=y,
                    method=k,
                    weight=w,
                    net=float(nav[-1] - 1),
                    sharpe=float(252**0.5 * r.mean() / r.std(ddof=1)),
                )
            )
    return rows


def estimate(pair: pd.DataFrame) -> dict:
    if pair.index.max() > "2023-12-31" or list(pair) != list(LEGS):
        raise ValueError("Development only")
    x = pair.to_numpy()
    raw, mu, cov = model.moments(x)
    w = model.solve(mu, cov)
    return dict(
        raw=raw.tolist(),
        mu=mu.tolist(),
        cov=cov.tolist(),
        days=len(x),
        corr=float(np.corrcoef(x.T)[0, 1]),
        raw_weights=model.solve(raw, cov),
        unrestricted=model.solve(mu, cov, (0, 1)),
        weights=w,
        theoretical={k: model.point(v, mu, cov) for k, v in w.items()},
        amounts={k: list(split(v)) for k, v in w.items()},
        folds=expanding(pair),
        bootstrap=model.bootstrap(x),
    )


def judge(row: dict, base: dict) -> dict:
    annual = row["years"]
    if annual.keys() != base["years"].keys() or not annual:
        raise ValueError("Unpaired annual metrics")
    wins = sum(int(r["sharpe"] > base["years"][y]["sharpe"]) for y, r in annual.items())
    change = row["cagr"] - base["cagr"]
    reduction = base["drawdown"] - row["drawdown"]
    checks = dict(
        improvement=change >= 0.005 - 1e-12 or reduction >= 0.01 - 1e-12,
        floor=min(change, reduction) >= -0.005 - 1e-12,
        sharpe=row["sharpe"] >= base["sharpe"],
        years=wins * 3 >= 2 * len(annual),
    )
    return dict(
        wins=wins, checks={k: bool(v) for k, v in checks.items()}, passed=all(checks.values())
    )


def read(phase: str, digest: str) -> tuple:
    from scripts.replay_g150_continuous import checked

    folder = OUT / phase
    record = json.loads(checked(folder / "receipt.json", digest).read_text())
    lock = json.loads(checked(folder / "lock.json", record["lock"]).read_text())
    checked(folder / "daily.csv", record["daily"])
    for name, hashes in record["accounts"].items():
        for kind, pin in hashes.items():
            checked(folder / name / (kind + ".json"), pin)
    if lock["phase"] != phase or list(record["results"]) != list(model.METHODS):
        raise ValueError("Unexpected comparison")
    decisions = {k: judge(v, record["results"]["equal"]) for k, v in record["results"].items()}
    if record["decisions"] != decisions:
        raise ValueError("Gate mismatch")
    return record, lock


def analyze(
    folder: Path, seal: str, hashes: dict, refs: dict, plans: dict, fit: dict, baseline: dict
) -> tuple:
    from scripts.replay_g150_continuous import checked, equal_weights

    books = {(leg, 500000): refs[leg, 50] for leg in LEGS}
    for name, files in hashes.items():
        leg, size = name.split("_")
        start, book, stats = [
            json.loads(checked(folder / name / (k + ".json"), files[k]).read_text())
            for k in ("start", "ledger", "summary")
        ]
        if (
            start != {"window": 2, "lock": seal}
            or book["schedule"] != plans[leg]
            or book["weights"] != equal_weights(plans[leg])
            or (leg, int(size)) in books
        ):
            raise ValueError("Wrong execution record")
        books[leg, int(size)] = (book, stats)
    results, paths = {}, []
    for key in model.METHODS:
        amounts = split(fit["weights"][key])
        if list(amounts) != fit["amounts"][key]:
            raise ValueError("Cash split differs")
        pair = [books[leg, value] for leg, value in zip(LEGS, amounts, strict=True)]
        for (book, _), amount in zip(pair, amounts, strict=True):
            if book["marks"][0]["cash"] != amount:
                raise ValueError("Initial cash mismatch")
        prev.blend.conflicts(pair[0][0], pair[1][0])
        row, years, frame = prev.blend.account(pair, TOTAL)
        if key == "equal" and row != baseline:
            raise ValueError("Historical reference changed")
        if abs(row["profit"] - sum(stats["net"] for _, stats in pair)) > 1e-5:
            raise ValueError("Unpaired income")
        frame["g150_weight"] = (
            pd.Series({m["date"]: m["net_assets"] for m in pair[0][0]["marks"]}) / frame.net_assets
        )
        if not frame.g150_weight.between(0, 1).all():
            raise ValueError("Unfunded sleeve")
        row.update(
            years=years,
            g150=amounts[0],
            lowvol=amounts[1],
            avg_weight=float(frame.g150_weight.mean()),
            end_weight=float(frame.g150_weight.iloc[-1]),
            costs_by_type={
                k: round(sum(stats["costs"][k] for _, stats in pair), 2)
                for k in pair[0][1]["costs"]
            },
        )
        results[key] = row
        paths.append(frame.add_prefix(key + "_"))
    full = pd.concat(paths, axis=1)
    if full.isna().any().any():
        raise ValueError("Mismatched days")
    return results, full


def run(development: str | None = None) -> None:
    from scripts import replay_g150_capital as funds
    from scripts import report_g150_blend as prior

    engine = funds.study
    engine.r.old.limits()
    engine.feed.early.offline()
    start = time.monotonic()
    engine.checked(PLAN, PIN)
    engine.checked(Path(prev.__file__), PRIOR)
    rules = dict(
        plan=PIN,
        previous=PRIOR,
        source=prior.RECEIPTS,
        script=engine.fingerprint(Path(__file__)),
        formula=engine.fingerprint(Path(model.__file__)),
        engine=engine.mpt.engine(),
        extension=engine.extend(),
        primary="msr",
    )
    validation = development is not None
    phase = "validation" if validation else "development"
    folder = OUT / phase
    if folder.exists():
        raise FileExistsError(folder)
    if validation:
        dev, locked = read("development", development)
        if locked["rules"] != rules or locked["development"] is not None:
            raise ValueError("Development rules changed")
        fit = locked["fit"]
    refs, plans, proofs, old, meta = prev.original(phase)
    if rules["engine"] != old["engine"] or rules["extension"] != old["extension"]:
        raise ValueError("Modified history engine")
    days = [m["date"] for m in refs["g150", 50][0]["marks"]]
    if not validation:
        fit = estimate(development_pair(refs))
    elif days[0][:4] != "2024" or days[-1] != "2026-09-24" or len(days) != 663:
        raise ValueError("Validation dates changed")
    folder.mkdir(parents=True)
    seal = engine.save(
        folder / "lock.json", dict(phase=phase, development=development, rules=rules, fit=fit)
    )
    print(phase, seal, fit["amounts"], flush=True)
    files = {}
    for side, leg in enumerate(LEGS):
        ready = prev.prepare(leg, validation, plans)
        if ready[0][-2] != days or ready[0][-1] != plans[leg] or ready[-1] != proofs[leg]:
            raise ValueError("Historical roster or inputs changed")
        print(phase, leg, engine.mpt.usage(start), flush=True)
        for amount in sorted({v[side] for v in fit["amounts"].values()} - {500000}):
            name = f"{leg}_{amount}"
            with patch.object(funds, "CAPITALS", (amount,)), funds.principal(amount):
                files[name], _ = engine.replay(folder / name, 2, ready, seal)
            engine.mpt.usage(start)
        del ready
        gc.collect()
    results, daily = analyze(folder, seal, files, refs, plans, fit, meta["totals"]["lowvol_blend"])
    decisions = {k: judge(row, results["equal"]) for k, row in results.items()}
    passed = decisions["msr"]["passed"] and (not validation or dev["passed"])
    daily.to_csv(folder / "daily.csv", mode="x")
    record = dict(
        lock=seal,
        daily=engine.fingerprint(folder / "daily.csv"),
        accounts=files,
        results=results,
        decisions=decisions,
        passed=passed,
        resources=engine.mpt.usage(start),
    )
    print(phase, passed, engine.save(folder / "receipt.json", record), flush=True)
