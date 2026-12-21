"""Phase 10: frozen 11-column head models and four new historical accounts."""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from qtrade.backtest import elastic_head as metrics
from qtrade.backtest.elastic_attribution import ledger_rows
from qtrade.strategies import research_elastic_head as head
from scripts import study_baseline_regularization as engine
from scripts import study_elastic_crossyear as phase7
from scripts import study_elastic_selection as phase8
from scripts.study_baseline_diagnosis import _save
from scripts.study_core_screen import ROOT, _write_new, checked, fingerprint, limits, usage

STUDY = "ashare_elastic_head_v1"
PLAN = "b7c160b88cd2ec8767c727c5b198eaf940fd5e04ac20ab04a2e00812dbbf12f6"
PREVIOUS = "507bc1a042f810f81bd65aa6deb57785e3fb2f9a4ddf04607b2b391b4b024de3"
COUNTS = {"2022": 1935, "2023": 2003, "2024": 1991}
YEARS = ("2023", "2024")
CASES = tuple((year, m) for year in YEARS for m in head.CHALLENGERS)


def inputs() -> tuple:
    checked(ROOT / "research" / STUDY / "PLAN.md", PLAN)
    lock = json.loads(checked(phase8.DATA / phase8.STUDY / "protocol.json", PREVIOUS))
    if (
        lock["files"] != fingerprint(list(lock["files"]))
        or lock["previous"] != phase8.PINS
        or lock["plan"] != phase8.PLAN
        or lock["cutoff"] != "2024-12-31"
    ):
        raise ValueError("Historical inputs changed")
    weights, refs = phase8.locked_inputs()
    active = weights.elastic.loc[weights.elastic != 0]
    if tuple(active.index) != head.FEATURES:
        raise ValueError("Active set no longer matches frozen coefficients")
    return active, refs


def panel(source: tuple, year: str) -> tuple:
    if year not in COUNTS:
        raise ValueError("Unregistered sample")
    days, caps, tape, _, actions, _, _ = source
    indices = phase7.history.signal_indices(days, caps, year)
    xs, sizes, windows = {}, {}, {}
    for i in indices:
        d = days[i]
        full, sizes[d] = engine.prior._matrix(days[i - 240 : i + 1], caps[d], tape, actions)
        x = full.loc[:, list(head.FEATURES)]
        if (
            not np.allclose(x.mean(), 0, atol=1e-10)
            or not np.allclose(x.std(ddof=0), 1, rtol=0, atol=1e-10)
            or days[i + 21][:4] != year
            or days[i - 240] < "2021-01-01"
        ):
            raise ValueError("Scaling or window changed")
        xs[d] = x
        windows[d] = days[i : i + 22]
    if sum(map(len, xs.values())) != COUNTS[year] or len(xs) != 11:
        raise ValueError("Changed sample mask")
    return days[indices[0] : indices[0] + 221 : 10], xs, sizes, windows


def train(source: tuple, active: pd.Series, out: Path) -> dict:
    _, xs, _, windows = panel(source, "2022")
    y = engine.labels(source, xs, windows)
    exits = {t: seq[-1] for t, seq in windows.items()}
    # Check the active KKT equations of the original date-balanced elastic objective.
    gradient = np.mean(
        [(x.T @ (x @ active - engine.target(y[d])) / len(x)).to_numpy() for d, x in xs.items()],
        axis=0,
    )
    error = float(
        np.max(np.abs(gradient + 0.40 * active.to_numpy() + 0.02 * np.sign(active.to_numpy())))
    )
    if error > 1e-8 or not np.isfinite(error):
        raise ValueError("The 2022 slice does not reproduce the active solution")
    models = head.fit({d: (x, y[d]) for d, x in xs.items()}, exits, active)
    path = out / "frozen.json"
    _write_new(path, dict(models=models, exits=exits, kkt=error, training_rows=COUNTS["2022"]))
    saved = json.loads(path.read_bytes())
    if saved["models"] != models:
        raise ValueError("Coefficient lock failed")
    return saved["models"]


def freeze(source: tuple, year: str, models: dict, ref: dict, out: Path) -> tuple:
    clock, xs, sizes, windows = panel(source, year)
    scores = {d: head.score(x, models) for d, x in xs.items()}
    if sorted(ref["scores"]) != list(xs):
        raise ValueError("Unequal dates")
    for d, f in scores.items():
        original = pd.Series(ref["scores"][d]["elastic"])
        if set(f.index) != set(original.index) or not np.allclose(
            f.elastic, original.loc[f.index], atol=1e-10, rtol=0
        ):
            raise ValueError(f"Elastic Net replication gap: {d}")
    trading = [d for d in source[0] if d[:4] == year]
    plans = {m: engine.basket(clock, scores, m) for m in head.MODELS}
    if len(trading) != 242 or plans["elastic"] != ref["plans"]["elastic"]:
        raise ValueError("Historical schedule differs")
    for m, p in plans.items():
        if engine.reserve_exit(trading, p) != p or any(
            engine.top(f[m]) != p[t] for t, f in scores.items()
        ):
            raise ValueError("Unsafe schedule")
    phase7.rights_check({year: plans})
    blob = dict(plans=plans, scores={d: f.to_dict() for d, f in scores.items()})
    path = out / f"{year}.signals.json.gz"
    digest = engine.archive(path, blob)
    if json.loads(gzip.decompress(checked(path, digest))) != blob:
        raise ValueError("Forecast lock failed")
    return scores, sizes, windows, plans, trading, digest


def predict(source: tuple, locked: dict, out: Path) -> dict:
    diagnostics, frames, hashes = {}, {}, {}
    for year in YEARS:
        scores, sizes, windows, plans, _, hashes[year] = locked[year]
        y = engine.labels(source, scores, windows)
        frame = pd.concat(
            [
                metrics.evaluate(f, sizes[d], y[d], {m: p[d] for m, p in plans.items()}).assign(
                    signal=d, year=year
                )
                for d, f in scores.items()
            ],
            ignore_index=True,
        )
        diagnostics[year] = metrics.comparisons(frame, year)
        frames[year] = frame
    periods = pd.concat(frames.values(), ignore_index=True)
    _save(out, "periods", periods)
    _save(
        out,
        "forecast",
        periods.groupby(["year", "model"], sort=False).mean(numeric_only=True).reset_index(),
    )
    _write_new(out / "prediction.json", dict(signals=hashes, tests=diagnostics))
    return diagnostics


def reconcile(
    source: tuple, ledger: dict, a: dict, scores: dict, plan: dict, trading: list
) -> tuple:
    _, _, tape, _, actions, endings, _ = source
    if (
        ledger["schedule"] != plan
        or ledger["marks"][-1]["market_value"]
        or ledger["marks"][-1]["receivables"]
    ):
        raise ValueError("Incomplete historical account")
    eligible = {t: list(f.index) for t, f in scores.items()}
    schedule = {t: plan[t] for t in sorted(plan)[::2]}
    path = engine.matched_path(ledger | dict(schedule=schedule), eligible, tape, actions, endings)
    engine.fees.reconcile(a, path)
    a["benchmark"] = engine.performance([p["benchmark"] for p in path])
    rows = ledger_rows(ledger, trading, list(scores), tape)
    if not np.allclose(
        [rows.net.sum(), -rows.cost.sum(), rows.dividend.sum(), -rows.tax.sum()],
        [a["net"], a["total_cost"], a["dividends"], a["reserve"]],
        rtol=0,
        atol=1e-5,
    ):
        raise ValueError("Unreconciled annual totals")
    return rows, path


def accounts(source: tuple, locked: dict, diagnostics: dict, out: Path) -> tuple:
    record = json.loads((out / "prediction.json").read_bytes())
    if record["tests"] != diagnostics:
        raise ValueError("Incomplete prediction assessment")
    days, _, tape, _, actions, endings, _ = source
    annual, paths, hashes, relative, rows, paired = {}, {}, {}, {}, [], []
    for year in YEARS:
        scores, _, _, plans, trading, digest = locked[year]
        signals = checked(out / f"{year}.signals.json.gz", record["signals"][year])
        if (
            json.loads(gzip.decompress(signals))["plans"] != plans
            or record["signals"][year] != digest
        ):
            raise ValueError("Archived plan mismatch")
        saved, _, ledgers = phase8.history(year)
        a = saved["elastic"]
        base, path = reconcile(source, ledgers["elastic"], a, scores, plans["elastic"], trading)
        annual[year] = {"elastic": a}
        paths[year] = {"elastic": path}
        relative[year] = {}
        for m in head.CHALLENGERS:
            i = len(hashes)
            if CASES[i] != (year, m) or len(list(out.glob("*.started.json"))) != i:
                raise ValueError("Unexpected or repeated replay")
            name = f"{year}.{m}"
            _write_new(
                out / f"{name}.started.json", dict(case=i + 1, model=m, year=year, signals=digest)
            )
            stats, ledger = engine.batch_replay(
                tape, list(actions.values()), endings, days, trading, plans[m]
            )
            obj = dict(stats=stats, ledger=ledger)
            hashes[name] = engine.archive(out / f"{name}.json.gz", obj)
            if "invalid" in stats:
                raise ValueError(f"Invalid account {name}: {stats['invalid']}")
            a = engine.settle_year(obj, trading, tape, set(actions))
            flows, paths[year][m] = reconcile(source, ledger, a, scores, plans[m], trading)
            annual[year][m] = a
            legs = metrics.paired_book(base, flows)
            relative[year][m] = metrics.economics(annual[year]["elastic"], a, legs)
            paired.append(legs.assign(year=year, model=m))
            print(name, "settled", flush=True)
        for m, a in annual[year].items():
            fields = (
                "return",
                "net",
                "drawdown",
                "sharpe",
                "sortino",
                "annual_vol",
                "exposure",
                "turnover",
                "cycles",
                "win_rate",
                "fills",
                "total_cost",
                "dividends",
                "reserve",
            )
            rows.append(
                dict(
                    year=year,
                    model=m,
                    **{k: a[k] for k in fields},
                    **a["costs"],
                    matched_gross=a["benchmark"]["cumulative"],
                )
            )
    hashes["paths"] = engine.archive(out / "paths.json.gz", paths)
    _save(out, "annual", pd.DataFrame(rows))
    _save(out, "paired", pd.concat(paired, ignore_index=True))
    return annual, hashes, relative


def run() -> None:
    limits()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    start = time.monotonic()
    import scipy
    import sklearn

    active, refs = inputs()
    out = phase8.DATA / STUDY
    out.mkdir(parents=True, exist_ok=False)
    _write_new(
        out / "protocol.json",
        dict(
            plan=PLAN,
            previous=PREVIOUS,
            features=head.FEATURES,
            weights=phase7.WEIGHTS,
            cutoff="2024-12-31",
            cases=CASES,
            versions=dict(
                sklearn=sklearn.__version__,
                scipy=scipy.__version__,
                pandas=pd.__version__,
                numpy=np.__version__,
            ),
            files=fingerprint(
                [
                    "scripts/study_elastic_head.py",
                    "src/qtrade/backtest/elastic_head.py",
                    "src/qtrade/strategies/research_elastic_head.py",
                ]
            ),
        ),
    )
    source, _ = phase7.source_data()
    models = train(source, active, out)
    print("2022 coefficients locked", usage(start), flush=True)
    locked = {y: freeze(source, y, models, refs[y], out) for y in YEARS}
    diagnostics = predict(source, locked, out)
    print("2023/24 forecasts verified and evaluated", usage(start), flush=True)
    annual, hashes, relative = accounts(source, locked, diagnostics, out)
    supported = {
        m: all(diagnostics[y][m]["passed"] and relative[y][m]["passed"] for y in YEARS)
        for m in head.CHALLENGERS
    }
    _write_new(
        out / "summary.json",
        dict(annual=annual, sha256=hashes, economics=relative, supported=supported, **usage(start)),
    )
    print(supported, usage(start))


if __name__ == "__main__":
    run()
