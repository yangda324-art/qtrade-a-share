"""Phase 25. Only run inside the temporary Phase 21 historical engine."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import prepare_g150_continuous as feed
from scripts.prepare_g150_continuous import OUT, PIN, PLAN, checked, mpt, r
from scripts.replay_g150_exposure import equal_weights
from scripts.study_g150_interaction import fingerprint

PATCH = PLAN.with_name("window.patch")
PATCH_SHA = "4e40a056678d38106c4c3513c476f0a24684e95b3e833619f1c2a5802c7e7887"
WINDOWS = (1, 2, 3, 5)
START = 3_500_000
save = mpt.save


def extend() -> dict:
    from qtrade.backtest import batch_swing, size_diversification

    work = Path(os.environ["HOLDOUT_ROOT"]).resolve()
    checked(PATCH, PATCH_SHA)
    expected = {
        batch_swing: "efd0c8b61d1cdb01a3bc71f0e735a9ea8b75d7866fcbafab085b5d61c3ff448e",
        size_diversification: "7b5bbfff20b82794a3390796daa97b7191024ee81c0bfa048ea95c41c9ef37a4",
    }
    if work == PLAN.parents[2] or any(
        not Path(mod.__file__).resolve().is_relative_to(work) for mod in expected
    ):
        raise ValueError("Isolated engine required")
    subprocess.run(["git", "apply", str(PATCH)], cwd=work, check=True)
    for mod, sha in expected.items():
        checked(Path(mod.__file__), sha)
        importlib.reload(mod)
    return {mod.__name__: sha for mod, sha in expected.items()}


def metrics(daily: pd.DataFrame) -> dict:
    ret = daily.net_return.to_numpy()
    nav = np.cumprod(1 + ret)
    peak = np.maximum.accumulate(np.r_[1.0, nav])[1:]
    vol = ret.std(ddof=1)
    down = np.sqrt(np.minimum(ret, 0) @ np.minimum(ret, 0) / len(ret))
    if not np.isfinite(nav).all() or nav.min() <= 0 or not vol or not down:
        raise ValueError("Invalid returns")
    return dict(
        sessions=len(nav),
        net=nav[-1] - 1,
        cagr=nav[-1] ** (252 / len(nav)) - 1,
        drawdown=float(np.max(1 - nav / peak)),
        sharpe=np.sqrt(252) * ret.mean() / vol,
        sortino=np.sqrt(252) * ret.mean() / down,
        volatility=np.sqrt(252) * vol,
        exposure=daily.exposure.mean(),
        flat=int((daily.exposure == 0).sum()),
        annual={
            y: float(np.sqrt(252) * v.mean() / v.std(ddof=1))
            for y, v in daily.net_return.groupby(daily.index.str[:4])
        },
    )


def compare(new: dict, base: dict) -> dict:
    if new["sessions"] != base["sessions"] or new["annual"].keys() != base["annual"].keys():
        raise ValueError("Unpaired evaluation")
    better = sum(new["annual"][y] > v for y, v in base["annual"].items())
    checks = dict(
        sharpe=new["sharpe"] >= base["sharpe"] + 0.05,
        years=better >= len(base["annual"]) - 1,
        cagr=new["cagr"] >= base["cagr"] - 0.005,
        drawdown=new["drawdown"] <= base["drawdown"] + 0.01,
        exposure=new["exposure"] >= base["exposure"] - 0.01,
    )
    return dict(
        checks={k: bool(v) for k, v in checks.items()},
        better=int(better),
        passed=all(checks.values()),
    )


def select(results: dict) -> dict:
    if set(results) != set(map(str, WINDOWS)):
        raise ValueError("Missing development arm")
    checks = {k: compare(v, results["2"]) for k, v in results.items() if k != "2"}
    passed = [k for k, v in checks.items() if v["passed"]]
    pick = 2
    if passed:
        best = max(results[k]["sharpe"] for k in passed)
        pick = min(int(k) for k in passed if results[k]["sharpe"] >= best - 0.05)
    return dict(checks=checks, pick=pick, validation=[2, 3 if pick == 2 else pick])


def daily_path(book: dict) -> pd.DataFrame:
    marks = pd.DataFrame(book["marks"]).set_index("date")
    if not marks.index.is_monotonic_increasing or not marks.index.is_unique:
        raise ValueError("Unordered ledger")
    nav = marks.net_assets
    return pd.DataFrame(
        dict(net_return=nav / nav.shift(fill_value=START) - 1, exposure=marks.market_value / nav)
    )


def replay(folder: Path, window: int, prepared: tuple, lock: str) -> tuple:
    from qtrade.backtest import batch_swing, size_diversification

    args, unknown, _ = prepared
    tape, actions, _, _, days, plan = args
    weights = equal_weights(plan)
    folder.mkdir()
    start = save(folder / "start.json", dict(window=window, lock=lock))
    try:
        stats, book = batch_swing.batch_replay(
            *args, caps=dict.fromkeys(weights, 0.8), weights=weights, window=window
        )
        ledger = save(folder / "ledger.json", book)
        if "invalid" in stats or book["schedule"] != plan or book["weights"] != weights:
            raise ValueError(stats.get("invalid", "Roster mismatch"))
        recv, alerts = feed.RH.base.reconcile(book, actions, unknown)
        if alerts:
            raise ValueError(f"Unverified reference: {alerts}")
        stats.update(unpaid=recv, total_cost=round(sum(stats["costs"].values()), 2))
        ex = {(e["code"], e["ex_date"]) for e in actions}
        stats["audit"] = size_diversification.audit(book, stats, tape, ex, 20, window=window)
        r.old.metrics.check_metrics(book["marks"], days, stats)
        perf = metrics(daily_path(book))
        np.testing.assert_allclose(
            [perf[k] for k in ("net", "sharpe", "drawdown", "exposure", "volatility", "sortino")],
            [
                stats[k]
                for k in ("return", "sharpe", "drawdown", "exposure", "annual_vol", "sortino")
            ],
            atol=1e-10,
        )
        summary = save(folder / "summary.json", stats)
        print(window, perf, flush=True)
        return dict(start=start, ledger=ledger, summary=summary), perf
    except Exception as exc:
        save(folder / "failed.json", dict(start=start, error=repr(exc)))
        raise


def run(freeze: str | None = None, *, launch: bool = False) -> None:
    r.old.limits()
    from qtrade.backtest import batch_swing

    start = time.monotonic()
    checked(PLAN, PIN)
    engine = dict(original=mpt.engine(), extension=extend(), patch=PATCH_SHA)
    runner = fingerprint(Path(__file__))
    validation = freeze is not None
    windows = WINDOWS
    if validation:
        dev = json.loads(checked(OUT / "development" / "receipt.json", freeze).read_text())
        lock = json.loads(checked(OUT / "development" / "lock.json", dev["lock"]).read_text())
        if (
            lock["engine"] != engine
            or lock["runner"] != runner
            or lock["plan"] != PIN
            or dev["decision"] != select(dev["results"])
        ):
            raise ValueError("Development freeze mismatch")
        windows = dev["decision"]["validation"]
    root = OUT / ("validation" if validation else "development")
    if root.exists():
        raise FileExistsError("No duplicate replay")
    prepared = feed.prepare(validation)
    args, _, proof = prepared
    days, plan = args[-2:]
    if batch_swing.reserve_exit(days, plan) != plan:
        raise ValueError("Calendar mismatch")
    print("preflight", len(days), len(args[1]), mpt.usage(start), flush=True)
    if not launch:
        return
    root.mkdir(parents=True)
    lock_sha = save(
        root / "lock.json",
        dict(
            plan=PIN,
            engine=engine,
            runner=runner,
            feeder=fingerprint(Path(feed.__file__)),
            development=freeze,
            windows=windows,
            targets=plan,
            inputs=proof,
        ),
    )
    receipts, results = {}, {}
    for n in windows:
        receipts[str(n)], results[str(n)] = replay(root / str(n), n, prepared, lock_sha)
    decision = compare(results[str(windows[1])], results["2"]) if validation else select(results)
    print(decision, flush=True)
    print(
        save(
            root / "receipt.json",
            dict(
                lock=lock_sha,
                accounts=receipts,
                results=results,
                decision=decision,
                resources=mpt.usage(start),
            ),
        ),
        flush=True,
    )
