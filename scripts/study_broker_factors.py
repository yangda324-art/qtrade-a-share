"""Offline development replay of four published daily signals; no data downloads."""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from qtrade.backtest.batch_swing import batch_replay
from qtrade.backtest.low_vol_robustness import matched_path
from qtrade.backtest.swing_runoff import reserve_exit
from qtrade.backtest.turnover_alpha import _labels, evaluate_scores
from qtrade.strategies.research_broker_factors import FACTORS, cross_section
from scripts.audit_size_transfer import RIGHTS
from scripts.study_margin_dev import (
    CAL,
    CAP,
    ROOT,
    _write_new,
    archive,
    checked,
    fingerprint,
    history,
    limits,
    schedule,
    usage,
)
from scripts.study_turnover_alpha import settle_year

PLAN = "146c833af6125fa6bc5fe06f1288630ee4f3d6817d0e2934a100c7ae252e8dea"
YEARS = ("2021", "2022")


def grid(days: list[str], caps: dict, year: str) -> list[str]:
    """Ten-session account clock; every other tick is a new ranking."""
    if year not in YEARS or days != sorted(set(days)) or days[-1] != "2022-12-30":
        raise ValueError("Development calendar only")
    i = days.index(min(t for t in caps if t[:4] == year))
    dates = days[i : i + 221 : 10]
    if len(dates) != 23 or not all(t in caps for t in dates) or days[i + 226][:4] != year:
        raise ValueError("Changed grid or incomplete runoff")
    return dates


def basket(dates: list[str], scores: dict, key: str) -> dict:
    plan = {}
    for i in range(0, len(dates) - 1, 2):
        target = scores[dates[i]][key].sort_index().nlargest(20, keep="first").index.tolist()
        plan[dates[i]] = target
        plan[dates[i + 1]] = list(target)
    return plan | {dates[-1]: []}


def rights_exposed(journal: list[dict]) -> bool:
    # Registration date in research/size_transfer_v1/SOURCES.md. Prior closed trades are safe.
    return bool(
        sum(
            e["quantity"] * (1 if e["side"] == "buy" else -1)
            for e in journal
            if e["kind"] == "fill" and e["code"] == RIGHTS[0] and e["date"] <= "2021-07-26"
        )
    )


def performance(returns: list[float]) -> dict:
    r = np.asarray(returns)
    if not np.isfinite(r).all() or (r <= -1).any():
        raise ValueError("Invalid daily path")
    nav = np.cumprod(np.r_[1.0, 1.0 + r])
    vol = float(r.std(ddof=1))
    down = float(np.sqrt(np.mean(np.minimum(0, r) ** 2)))
    scale = float(np.sqrt(252))
    return dict(
        cumulative=float(nav[-1] - 1),
        drawdown=float(np.max(1 - nav / np.maximum.accumulate(nav))),
        volatility=scale * vol,
        sharpe=scale * float(r.mean()) / vol if vol else None,
        sortino=scale * float(r.mean()) / down if down else None,
    )


def combined(accounts: list[dict], path: list[dict], ic: list[float]) -> dict:
    if len(accounts) != 2 or len(ic) != 22:
        raise ValueError("Incomplete study")
    strategy = performance([p["strategy"] for p in path])
    benchmark = performance([p["benchmark"] for p in path])
    for result in (strategy, benchmark):
        result["annualized"] = float(np.sqrt(1 + result["cumulative"]) - 1)
    cycles = sum(a["cycles"] for a in accounts)
    return dict(
        strategy=strategy,
        benchmark=benchmark,
        annual_gap=strategy["annualized"] - benchmark["annualized"],
        exposure=float(np.mean([p["overnight_weight"] for p in path])),
        cycles=cycles,
        win_rate=sum(round(a["win_rate"] * a["cycles"]) for a in accounts) / cycles,
        cost=round(sum(a["total_cost"] for a in accounts), 2),
        annual_turnover=float(np.mean([a["turnover"] for a in accounts])),
        signed_ic=float(np.mean(ic)),
        positive_ic=sum(x > 0 for x in ic),
        candidate=all(
            a["return"] > max(0, a["benchmark"]["cumulative"]) and a["signed_ic"] > 0
            for a in accounts
        ),
    )


def run(out: Path) -> None:
    limits()
    start = time.monotonic()
    checked(ROOT / "research/ashare_broker_factors_v1/PLAN.md", PLAN)
    out.mkdir(parents=True, exist_ok=False)
    files = [
        "scripts/study_broker_factors.py",
        "scripts/study_margin_dev.py",
        "scripts/study_turnover_alpha.py",
        "src/qtrade/strategies/research_broker_factors.py",
        "src/qtrade/strategies/research_signal_alpha.py",
        "src/qtrade/backtest/batch_swing.py",
        "src/qtrade/backtest/low_vol_robustness.py",
        "src/qtrade/backtest/monthly_selection.py",
        "src/qtrade/execution/historical_swing.py",
        "src/qtrade/risk/research_rules.py",
    ]
    _write_new(
        out / "protocol.json",
        dict(plan=PLAN, calendar=CAL, caps=CAP, code=fingerprint(files), blind=False),
    )
    days, caps, _ = schedule()
    grids = {y: grid(days, caps, y) for y in YEARS}
    tape, events, actions, endings, _, _ = history(days)
    scores, excluded, plans = {}, {}, {}
    for y, dates in grids.items():
        trading = [d for d in days if d[:4] == y]
        for t in dates[:-1:2]:
            i = days.index(t)
            scores[t], excluded[t] = cross_section(days[i - 240 : i + 1], caps[t], tape, actions)
        plans[y] = {k: basket(dates, scores, k) for k in FACTORS}
        if any(reserve_exit(trading, p) != p for p in plans[y].values()):
            raise ValueError("Unreserved exit")
    hashes = {
        "signals": archive(
            out / "signals.json.gz",
            dict(
                scores={t: x.to_dict() for t, x in scores.items()}, excluded=excluded, plans=plans
            ),
        )
    }
    print(
        "Frozen", len(scores), "dates", sum(map(len, scores.values())), "observations", flush=True
    )
    terms = defaultdict(list)
    for e in events:
        terms[e["code"]].append(e)
    periods = {}
    for t, frame in scores.items():
        i = days.index(t)
        horizon = days[i : i + 22]
        future, flags, n = _labels(list(frame.index), horizon, tape, terms, endings)
        stats = {k: evaluate_scores(frame[k], future) for k in FACTORS}
        if any(stats[k]["target"] != plans[t[:4]][k][t] for k in FACTORS):
            raise ValueError("Forecast ranking changed")
        periods[t] = dict(
            entry=horizon[1],
            exit=horizon[-1],
            n=len(frame),
            flags=flags,
            actions=n,
            future=future.to_dict(),
            stats=stats,
        )
    hashes["periods"] = archive(out / "periods.json.gz", periods)
    eligible = {t: list(x.index) for t, x in scores.items()}
    accounts, paths = defaultdict(list), defaultdict(list)
    ex = set(actions)
    for y, dates in grids.items():
        trading = [d for d in days if d[:4] == y]
        active = [e for e in events if e["record_date"] <= trading[-1]]
        prefix = days[: days.index(trading[-1]) + 1]
        for k, plan in plans[y].items():
            name = f"{y}_{k}"
            raw, ledger = batch_replay(tape, active, endings, prefix, trading, plan)
            obj = dict(stats=raw, ledger=ledger)
            if rights_exposed(ledger["journal"]):
                raw["invalid"] = "unmodeled_paid_rights"
            if "invalid" in raw:
                hashes[name] = archive(out / f"{name}.json.gz", obj)
                accounts[k].append(raw)
                print(name, raw["invalid"], flush=True)
                continue
            account = settle_year(obj, trading, tape, ex)
            # The midpoint retries the unchanged list; do not reset the attribution index.
            actual_signals = {t: plan[t] for t in dates[::2]}
            path = matched_path(
                ledger | {"schedule": actual_signals}, eligible, tape, actions, endings
            )
            if not np.isclose(
                performance([p["strategy"] for p in path])["cumulative"],
                account["return"],
                rtol=0,
                atol=1e-10,
            ):
                raise ValueError("Reconstructed NAV differs")
            account["benchmark"] = performance([p["benchmark"] for p in path])
            account["signed_ic"] = float(
                np.mean([periods[t]["stats"][k]["ic"] for t in dates[:-1:2]])
            )
            accounts[k].append(account)
            paths[k].extend(path)
            hashes[name] = archive(out / f"{name}.json.gz", obj | dict(path=path))
            print(name, "settled", flush=True)
    results = {}
    for k in FACTORS:
        series = [p["stats"][k] for p in periods.values()]
        if any("invalid" in a for a in accounts[k]):
            results[k] = {"invalid": True}
            continue
        results[k] = combined(accounts[k], paths[k], [s["ic"] for s in series])
        results[k]["quintiles"] = np.mean([s["quintiles"] for s in series], axis=0).tolist()
    _write_new(
        out / "summary.json",
        dict(
            results=results,
            annual=accounts,
            years=YEARS,
            unique=len(set().union(*eligible.values())),
            n=sum(map(len, eligible.values())),
            excluded=excluded,
            sha256=hashes,
            usage=usage(start),
        ),
    )
    print(usage(start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
