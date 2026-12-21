"""Exploratory annual replays only. Never promote the failed Phase 4 research gate."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qtrade.backtest.batch_swing import batch_replay
from qtrade.backtest.low_vol_robustness import matched_path
from qtrade.backtest.swing_runoff import reserve_exit
from qtrade.backtest.turnover_alpha import _labels
from scripts import study_baseline_diagnosis as prior
from scripts import study_baseline_simplification as phase4
from scripts.run_swing_study import archive
from scripts.study_broker_factors import basket, performance, rights_exposed
from scripts.study_core_screen import ROOT, _write_new, checked, fingerprint, limits, usage
from scripts.study_turnover_alpha import settle_year

STUDY = "ashare_baseline_fees_v1"
PREVIOUS = "ashare_baseline_simplification_v1"
PLAN = "2e599a9c34f52db7c25eb4cfe7ca0860914d0191a0578f10522f00887680b613"
PROTOCOL = "28edc81289d58b78ee9ebd2e21e03919fe811622ac2445a391c7fddb3c875cf8"
RESULT = "f4d373b3fa134fcf2ddd86864ba6c281078ef466f6cbf2131e53ec42cfd0bd2e"
REPORT = "751bcf0e55b21d595759dce4b0836cef2a1e695f95d0929f8f851f61267894c9"
COUNTS = {"2022": 1935, "2023": 2003}
CASES = tuple((year, model) for year in COUNTS for model in ("base", "simple"))
FILES = [
    "scripts/study_baseline_fees.py",
    "scripts/study_broker_factors.py",
    "scripts/study_turnover_alpha.py",
    "src/qtrade/backtest/batch_swing.py",
    "src/qtrade/backtest/swing_study.py",
    "src/qtrade/backtest/swing_runoff.py",
    "src/qtrade/backtest/size_robustness.py",
    "src/qtrade/backtest/size_diversification.py",
    "src/qtrade/backtest/low_vol_robustness.py",
    "src/qtrade/execution/historical_account.py",
    "src/qtrade/execution/historical_swing.py",
    "src/qtrade/execution/historical_batch.py",
    "src/qtrade/risk/research_rules.py",
]


def inputs() -> tuple:
    checked(ROOT / "research" / STUDY / "PLAN.md", PLAN)
    checked(ROOT / "research" / PREVIOUS / "REPORT.md", REPORT)
    folder = ROOT / "data/research" / PREVIOUS
    lock = json.loads(checked(folder / "protocol.json", PROTOCOL))
    result = json.loads(checked(folder / "result.json", RESULT))
    meta, models, _, paired = phase4.inputs()
    if (
        result["fee_backtest_eligible"] is not False
        or lock["plan"] != phase4.PLAN
        or lock["models"] != models
        or lock["files"] != fingerprint(phase4.FILES)
        or lock["refit"] is not False
        or lock["cutoff"] != "2023-12-29"
        or lock["prefix_sha256"] != meta["prefix_sha256"]
    ):
        raise ValueError("Unexpected Phase 4 inputs")
    return lock, paired


def freeze(source: tuple, models: dict) -> tuple:
    days, caps, tape, _, actions, _, _ = source
    if days[-1] != "2023-12-29" or set(models) != {"base", "simple"}:
        raise ValueError("Development only")
    scores, plans = {}, {}
    for year, n in COUNTS.items():
        start = days.index(min(t for t in caps if t[:4] == year))
        clock = days[start : start + 221 : 10]
        if (
            start < 240
            or len(clock) != 23
            or not set(clock) <= set(caps)
            or days[start + 226][:4] != year
        ):
            raise ValueError("Incomplete annual schedule")
        for t in clock[:-1:2]:
            i = days.index(t)
            x, _ = prior._matrix(days[i - 240 : i + 1], caps[t], tape, actions)
            scores[t] = prior.predict(x, models)
        if sum(len(scores[t]) for t in clock[:-1:2]) != n:
            raise ValueError("Changed annual sample")
        trading = [d for d in days if d[:4] == year]
        for k in models:
            plan = basket(clock, scores, k)
            if reserve_exit(trading, plan) != plan:
                raise ValueError("Unsafe liquidation")
            plans[f"{year}_{k}"] = plan
    return scores, plans


def confirm(scores: dict, paired: pd.DataFrame, source: tuple) -> None:
    # Outcomes can veto a mismatched reproduction, never set membership or weights.
    days, _, tape, terms, _, endings, _ = source
    if list(scores) != list(paired.index):
        raise ValueError("Mismatched signal dates")
    for t, frame in scores.items():
        i = days.index(t)
        y, _, _ = _labels(list(frame.index), days[i : i + 22], tape, terms, endings)
        ic = [frame[k].rank().corr(y.rank()) for k in ("base", "simple")]
        ref = paired.loc[t, ["full_ic", "without_ic"]].to_numpy(dtype=float)
        if not frame.index.equals(y.index) or not np.allclose(ic, ref, atol=1e-10, rtol=0):
            raise ValueError(f"Phase 4 score mismatch: {t}")


def reconcile(account: dict, path: list[dict]) -> None:
    derived = performance([p["strategy"] for p in path])
    checks = {
        "return": derived["cumulative"],
        "drawdown": derived["drawdown"],
        "sharpe": derived["sharpe"],
        "exposure": np.mean([p["overnight_weight"] for p in path]),
    }
    for key, value in checks.items():
        if value is None and account[key] is None:
            continue
        if (
            value is None
            or account[key] is None
            or not np.isclose(value, account[key], atol=1e-10, rtol=0)
        ):
            raise ValueError(f"Unreconciled {key}")


def start_case(out: Path, year: str, model: str) -> None:
    completed = len(list(out.glob("*.started.json")))
    if completed >= len(CASES) or CASES[completed] != (year, model):
        raise ValueError("Unexpected or repeated account")
    _write_new(
        out / f"{year}_{model}.started.json", dict(year=year, model=model, number=completed + 1)
    )


def run() -> None:
    limits()
    started = time.monotonic()
    out = ROOT / "data/research" / STUDY
    lock, paired = inputs()
    out.mkdir(parents=True, exist_ok=False)
    _write_new(
        out / "protocol.json",
        dict(
            plan=PLAN,
            phase4_protocol=PROTOCOL,
            phase4_result=RESULT,
            phase4_report=REPORT,
            phase4_passed=False,
            exploratory=True,
            refit=False,
            cases=CASES,
            prefix_sha256=lock["prefix_sha256"],
            cutoff=lock["cutoff"],
            files=fingerprint(FILES),
        ),
    )
    source, digest = prior.load()
    if digest != lock["prefix_sha256"]:
        raise ValueError("Changed historical prefix")
    scores, plans = freeze(source, lock["models"])
    hashes = {
        "signals": archive(
            out / "signals.json.gz",
            dict(
                scores={t: x.to_dict() for t, x in scores.items()},
                plans=plans,
            ),
        )
    }
    confirm(scores, paired, source)
    print("Verified", len(scores), "paired dates; locked", hashes["signals"], flush=True)
    days, _, tape, _, actions, endings, _ = source
    eligible = {t: list(x.index) for t, x in scores.items()}
    annual, rows, paths = {}, [], {}
    for year, model in CASES:
        name = f"{year}_{model}"
        trading = [d for d in days if d[:4] == year]
        active = [e for e in actions.values() if e["record_date"] <= trading[-1]]
        prefix = days[: days.index(trading[-1]) + 1]
        plan = plans[name]
        start_case(out, year, model)
        stats, ledger = batch_replay(tape, active, endings, prefix, trading, plan)
        if rights_exposed(ledger["journal"]):
            stats["invalid"] = "unmodeled_paid_rights"
        obj = dict(stats=stats, ledger=ledger)
        hashes[name] = archive(out / f"{name}.json.gz", obj)
        if "invalid" in stats:
            raise ValueError(f"{name}: {stats['invalid']}")
        account = settle_year(obj, trading, tape, set(actions))
        # Day 10 is a retry, not a new equal-weight benchmark rebalance.
        signals = {d: plan[d] for d in sorted(plan)[::2]}
        path = matched_path(ledger | {"schedule": signals}, eligible, tape, actions, endings)
        reconcile(account, path)
        paths[name] = path
        benchmark = performance([p["benchmark"] for p in path])
        annual[name] = account | dict(benchmark=benchmark)
        rows.append(
            dict(
                year=year,
                model=model,
                **{
                    k: account[k]
                    for k in (
                        "return",
                        "drawdown",
                        "sharpe",
                        "exposure",
                        "net",
                        "annual_vol",
                        "sortino",
                        "total_cost",
                        "turnover",
                        "fills",
                        "cycles",
                        "win_rate",
                        "reserve",
                    )
                },
                **account["costs"],
                matched_gross=benchmark["cumulative"],
            )
        )
        print(name, "reconciled", flush=True)
    hashes["paths"] = archive(out / "paths.json.gz", paths)
    prior._save(out, "annual", pd.DataFrame(rows))
    _write_new(
        out / "summary.json", dict(annual=annual, sha256=hashes, exploratory=True, **usage(started))
    )
    print(usage(started))


if __name__ == "__main__":
    run()
