"""Phase 32: frozen, unlevered pairs of separately funded historical portfolios."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import prepare_g150_blend as source
from scripts import verify_g150_blend as rights

PIN = "7f7f1a3b3d984be2c8f8236609faec93ed6d0c2c1ef3ab990e98b39419a2e3ef"
PLAN = rights.ROOT / "PLAN.md"
OUT = rights.ROOT.parents[1] / "data" / "research" / rights.ROOT.name
HALF = 500_000


def gates(total: dict, annual: dict, corr: float) -> dict:
    r = list(annual.values())
    if not np.isfinite([*r, corr]).all() or len(r) < 2:
        raise ValueError("Insufficient annual history")
    remaining = float(math.prod(1 + x for x in sorted(r)[:-1]) - 1)
    wins = int(sum(x > 0 for x in r))
    profitable = total["cagr"] > 0 and wins * 3 >= 2 * len(r) and remaining > 0
    return dict(
        corr=corr,
        positive_years=wins,
        without_best=remaining,
        profitable=bool(profitable),
        eligible=bool(profitable and corr <= 0.50),
        net=total["net"],
    )


def pick(rows: dict) -> str:
    def priority(k):
        v = rows[k]
        group = 0 if v["eligible"] else 1 if v["profitable"] else 2 if v["net"] > 0 else 3
        return group, v["corr"], source.NAMES.index(k)

    return min(rows, key=priority)


def decision(gate: dict, base: dict, mixed: dict, cash: dict) -> dict:
    checks = dict(
        sleeve=gate["eligible"],
        retention=mixed["cagr"] >= 0.90 * base["cagr"],
        protection=base["drawdown"] - mixed["drawdown"] >= 0.02 - 1e-12,
        sharpe=mixed["sharpe"] >= base["sharpe"],
        cash=mixed["cagr"] > cash["cagr"],
    )
    return dict(checks={k: bool(v) for k, v in checks.items()}, passed=all(checks.values()))


def aggregate(frames: list[pd.DataFrame], initial: int, cash: int = 0) -> pd.DataFrame:
    """Add marked assets, not percentage returns; allow the two sleeves to drift."""
    f = frames[0][["net_assets", "market_value"]].copy()
    for other in frames[1:]:
        if not f.index.equals(other.index):
            raise ValueError("Unpaired dates")
        f += other[f.columns]
    f["net_assets"] += cash
    nav = f.net_assets
    if (
        nav.iloc[0] != initial
        or (nav <= 0).any()
        or not f.index.is_unique
        or not f.index.is_monotonic_increasing
        or not np.isfinite(f.to_numpy()).all()
    ):
        raise ValueError("Invalid funded history")
    return f.assign(
        net_return=nav / nav.shift(fill_value=initial) - 1,
        exposure=f.market_value / nav,
        wealth=nav / initial,
        drawdown=nav / nav.cummax().clip(lower=initial) - 1,
    )


def account(books: list, initial: int, cash: int = 0) -> tuple:
    from scripts import replay_g150_continuous as engine

    frames = []
    costs = notional = cycles = fills = wins = recv = 0
    for book, stats in books:
        m = pd.DataFrame(book["marks"]).set_index("date")
        np.testing.assert_allclose(
            m.net_assets,
            m.cash + m.market_value + m.receivables - m.tax_reserve + m.delisted_value,
            rtol=0,
            atol=1e-6,
        )
        trades = [x for x in book["journal"] if x["kind"] == "fill"]
        if len(trades) != stats["fills"]:
            raise ValueError("Trade count mismatch")
        notional += sum(float(x["notional"]) for x in trades)
        costs += stats["total_cost"]
        recv += stats["unpaid"]
        fills += len(trades)
        cycles += stats["cycles"]
        wins += stats["cycles"] * stats["win_rate"]
        frames.append(m)
    path = aggregate(frames, initial, cash)
    total = engine.metrics(path)
    total.pop("annual")
    total.update(
        initial=initial,
        profit=round(path.net_assets.iloc[-1] - initial, 2),
        costs=round(costs, 2),
        turnover=notional / initial,
        fills=fills,
        cycles=cycles,
        win_rate=wins / cycles,
        receivable=round(recv, 2),
        worst_day=path.drawdown.idxmin(),
    )
    annual = {}
    for y, block in path.groupby(path.index.str[:4]):
        annual[y] = {k: v for k, v in engine.metrics(block).items() if k not in {"annual", "cagr"}}
    return total, annual, path


def conflicts(left: dict, right: dict) -> None:
    if left["schedule"].keys() != right["schedule"].keys() or any(
        set(names) & set(right["schedule"][d]) for d, names in left["schedule"].items()
    ):
        raise ValueError("Incompatible target lists")

    def fills(book):
        return {(e["date"], e["code"]) for e in book["journal"] if e["kind"] == "fill"}

    common = fills(left) & fills(right)
    if common:
        raise ValueError(f"Joint capacity or opposing orders require review: {sorted(common)}")


def relation(other: pd.Series, ref: pd.Series) -> dict:
    if not other.index.equals(ref.index):
        raise ValueError("Unpaired returns")
    tail = ref.nsmallest(math.ceil(0.05 * len(ref))).index
    beta = float(other.cov(ref) / ref.var())
    return dict(
        corr=float(other.corr(ref)),
        beta=beta,
        paired_tail=float(other.loc[tail].mean()),
        reference_tail=float(ref.loc[tail].mean()),
        co_loss=float((other.loc[tail] < 0).mean()),
        yearly={y: float(x.corr(ref.loc[x.index])) for y, x in other.groupby(other.index.str[:4])},
    )


def analyze(refs: dict, others: dict) -> tuple:
    from scripts import replay_g150_continuous as engine

    totals, years, paths, screen, pairs = {}, {}, {}, {}, {}

    def add(name, books, amount, cash=0):
        totals[name], years[name], paths[name] = account(books, amount, cash)

    add("g150", [refs["g150"]], 2 * HALF)
    add("half", [refs["half"]], HALF)
    add("cash", [refs["half"]], 2 * HALF, HALF)
    for name, other in others.items():
        conflicts(refs["half"][0], other[0])
        add(name, [other], HALF)
        mixed = name + "_blend"
        add(mixed, [refs["half"], other], 2 * HALF)
        rel = relation(paths[name].net_return, paths["half"].net_return)
        gate = gates(totals[name], {k: v["net"] for k, v in years[name].items()}, rel["corr"])
        screen[name] = gate
        scale = totals[mixed]["exposure"] / totals["g150"]["exposure"]
        scaled = engine.metrics(paths["g150"][["net_return", "exposure"]] * scale)
        scaled.pop("annual")
        pairs[name] = dict(
            relation=rel,
            scale=scale,
            scaled=scaled,
            decision=decision(gate, totals["g150"], totals[mixed], totals["cash"]),
        )
    frame = pd.concat([p.add_prefix(k + "_") for k, p in paths.items()], axis=1)
    if frame.isna().any().any():
        raise ValueError("Unmatched date")
    return dict(totals=totals, years=years, screen=screen, pairs=pairs), frame


def read(phase: str, receipt: str) -> tuple:
    from scripts.replay_g150_continuous import checked

    root = OUT / phase
    amended = root / "receipt_verified.json"
    path = amended if amended.exists() else root / "receipt.json"
    meta = json.loads(checked(path, receipt).read_text())
    if path == amended:
        checked(root / "receipt.json", meta["partial"])
        checked(root / "final_audit.json", meta["supplement"])
    lock = json.loads(checked(root / "lock.json", meta["lock"]).read_text())
    checked(root / "daily.csv", meta["daily"])
    for mode, files in meta["accounts"].items():
        for key, sha in files.items():
            checked(root / mode / (key + ".json"), sha)
        checked(root / (mode + "_inputs.json"), meta["inputs"][mode])
    if meta["chosen"] != pick(meta["screen"]) or lock["phase"] != phase:
        raise ValueError("Unverified selection")
    return meta, lock


def run(development: str | None = None) -> None:
    from scripts import replay_g150_capital as funds

    engine = funds.study
    engine.r.old.limits()
    start = time.monotonic()
    validation = bool(development)
    phase = "validation" if validation else "development"
    root = OUT / phase
    if root.exists():
        raise FileExistsError("No overwriting historical accounts")
    engine.checked(PLAN, PIN)
    engine.checked(rights.ROOT / "evidence.csv", rights.PIN)
    rules = dict(
        plan=PIN,
        evidence=rights.PIN,
        principal=HALF,
        engine=engine.mpt.engine(),
        extension=engine.extend(),
        scripts={
            p.name: engine.fingerprint(p)
            for p in [
                Path(__file__),
                *(Path(m.__file__) for m in (source, rights, engine, engine.feed, funds)),
            ]
        },
    )
    modes = source.NAMES
    if development:
        dev, lock = read("development", development)
        if "reporting_fix" in dev:
            scripts = lock["rules"]["scripts"]
            if (
                scripts[Path(__file__).name]
                != "8fac8d936bcd1641b8cab5b397b4cecb38498e903670d90596482b6e33151180"
            ):
                raise ValueError("Unknown previous serializer")
            scripts[Path(__file__).name] = dev["reporting_fix"]
        if lock["rules"] != rules or lock["development"] is not None:
            raise ValueError("Development rules changed")
        modes = (dev["chosen"],)
    refs, schedule, ref = source.references(validation)
    panel, events, days, plans = source.inputs(validation, schedule, modes)
    if days != [m["date"] for m in refs["half"][0]["marks"]]:
        raise ValueError("Calendar mismatch")
    verified = [] if validation else rights.local(panel, events)
    print(phase, modes, engine.mpt.usage(start), flush=True)
    accounts, hashes, proofs = {}, {}, {}
    for name in modes:
        prepared = rights.prepare(panel, events, days, plans[name], validation, verified)
        if not accounts:
            root.mkdir(parents=True)
            seal = engine.save(
                root / "lock.json",
                dict(phase=phase, development=development, reference=ref, rules=rules, plans=plans),
            )
        proofs[name] = engine.save(root / (name + "_inputs.json"), prepared[-1])
        with funds.principal(HALF):
            hashes[name], _ = engine.replay(root / name, 2, prepared, seal)
        accounts[name] = tuple(
            json.loads(engine.checked(root / name / (k + ".json"), hashes[name][k]).read_text())
            for k in ("ledger", "summary")
        )
        print(name, engine.mpt.usage(start), flush=True)
        del prepared
    result, path = analyze(refs, accounts)
    path.to_csv(root / "daily.csv", mode="x")
    mode = pick(result["screen"])
    ok = result["pairs"][mode]["decision"]["passed"]
    if development:
        ok = ok and dev["pairs"][mode]["decision"]["passed"]
    result.update(
        lock=seal,
        chosen=mode,
        passed=ok,
        accounts=hashes,
        inputs=proofs,
        daily=engine.fingerprint(root / "daily.csv"),
        resources=engine.mpt.usage(start),
    )
    print(result["screen"], mode, ok, flush=True)
    print(engine.save(root / "receipt.json", result), flush=True)
