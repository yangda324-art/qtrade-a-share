"""Phase 7: two strictly frozen historical accounts, no training or network."""

from __future__ import annotations

import gzip
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from qtrade.backtest import elastic_attribution as attribution
from qtrade.backtest.elastic_crossyear import MODELS, assess, compare, concentration, decide
from qtrade.strategies.research_signal_alpha import historical_arrays
from scripts import audit_baseline_history as history
from scripts import study_baseline_regularization as baseline
from scripts import study_elastic_attribution as prior
from scripts.audit_size_transfer import rights_check
from scripts.study_baseline_diagnosis import _save
from scripts.study_core_screen import ROOT, _write_new, checked, fingerprint, limits, usage

STUDY = "ashare_elastic_crossyear_v1"
PLAN = "be76be07c71e84ba2e3c8a1b1a44a9ab0722293948b1106bfb776fb4ca42536b"
WEIGHTS = "56439501eec4c49561a670cfe8dfef18a8e533ac312b97bfaba5660cc2b529fd"
ATTRIBUTION = "9766ceb00963c2a60545c2aaa426522e162b9bd66e2a8dead29f22e45493641a"
READERS = {
    "scripts/audit_baseline_history.py": "4aa664aa3acfd73b2e1070f13c0c8aaca32f8bb0e4fdcd943f402bd72443c065",
    "scripts/audit_size_transfer.py": "cdd13bbdf2c37a0fe19f41b656d1d4ff0758781fcaace0239c9ee844b4ed938e",
    "scripts/collect_size_transfer.py": "0265a89216009b11c1901ecd55d1d17fe10780ae715c2bafb1f811d9871d048d",
    "src/qtrade/data/research_smc_search_inputs.py": "6cc8920843c92841afc835402e8e1bf2eb46a858bbfe5c530c1b4ab38f6475f0",
}


def locks() -> tuple:
    checked(ROOT / "research" / STUDY / "PLAN.md", PLAN)
    folder = ROOT / "data/research" / baseline.STUDY
    old = json.loads(checked(folder / "protocol.json", prior.LOCKS["protocol.json"]))
    audit = json.loads(checked(folder.parent / prior.STUDY / "summary.json", ATTRIBUTION))
    if (
        old["files"] != fingerprint(baseline.FILES)
        or audit["files"] != fingerprint(list(audit["files"]))
        or fingerprint(list(READERS)) != READERS
    ):
        raise ValueError("Historical code changed")
    lock = json.loads(checked(folder / "frozen.json", WEIGHTS))
    w = pd.DataFrame({m: lock["weights"][m] for m in MODELS})
    if (
        tuple(w.index) != baseline.COLUMNS
        or not np.isfinite(w.to_numpy()).all()
        or (w != 0).sum().tolist() != [18, 11]
        or [lock["selected"][m] for m in MODELS] != [[0, 0], [0.02, 0.4]]
        or len(lock["exits"]) != 11
        or max(lock["exits"].values()) > "2022-12-31"
    ):
        raise ValueError("Model lock mismatch")
    h = json.loads(checked(folder / "prediction.json", prior.LOCKS["prediction.json"]))["signals"]
    reference = json.loads(gzip.decompress(checked(folder / "signals.json.gz", h)))
    return w, reference


def source_data() -> tuple:
    days, caps, tape, active, endings, original, extra = history._load()
    trading = [d for d in days if d.startswith("2024-")]
    if (
        len(trading) != 242
        or days[-1] != "2024-12-31"
        or max(caps) > days[-1]
        or sorted(tape) != days
        or len(active) != 671
        or any(d > days[-1] for _, d in active)
        or sum(len(tape[d]) for d in trading) != 46188
    ):
        raise ValueError("Historical coverage changed")
    names = original.union(extra)
    for d in trading:
        if set(tape[d]) != {c for c in names if d <= endings.get(c, days[-1])}:
            raise ValueError(f"Missing or unexpected issuer on {d}")
    terms = defaultdict(list)
    for e in sorted(active.values(), key=lambda r: r["ex_date"]):
        terms[e["code"]].append(e)
    return (days, caps, tape, terms, active, endings, original), trading


def panels(source: tuple, weights: pd.DataFrame, year: str) -> tuple:
    days, caps, tape, _, active, _, _ = source
    indices = history.signal_indices(days, caps, year)
    xs, scores, sizes, windows = {}, {}, {}, {}
    for i in indices:
        d = days[i]
        x, sizes[d] = baseline.prior._matrix(days[i - 240 : i + 1], caps[d], tape, active)
        x = x[list(baseline.COLUMNS)]
        if (
            not np.allclose(x.mean(), 0, atol=1e-10)
            or not np.allclose(x.std(ddof=0), 1, atol=1e-10, rtol=0)
            or not np.isfinite(x.to_numpy()).all()
            or not x.index.is_unique
        ):
            raise ValueError("Invalid features")
        xs[d] = x
        scores[d] = x @ weights
        windows[d] = days[i : i + 22]
    clock = days[indices[0] : indices[0] + 221 : 10]
    plans = {k: baseline.basket(clock, scores, k) for k in MODELS}
    return xs, scores, sizes, windows, plans


def confirm(source: tuple, weights: pd.DataFrame, reference: dict) -> None:
    _, scores, _, _, plans = panels(source, weights, "2023")
    if sorted(reference["scores"]) != list(scores) or any(
        reference["plans"][m] != plans[m] for m in MODELS
    ):
        raise ValueError("2023 membership mismatch")
    for d, f in scores.items():
        ref = pd.DataFrame({m: reference["scores"][d][m] for m in MODELS})
        if set(ref.index) != set(f.index) or not np.allclose(
            ref.loc[f.index], f, rtol=0, atol=1e-10
        ):
            raise ValueError(f"2023 forecast mismatch {d}")


def predict(source: tuple, trading: list, weights: pd.DataFrame, out: Path) -> tuple:
    xs, scores, sizes, windows, plans = panels(source, weights, "2024")
    if sum(map(len, xs.values())) != 1991:
        raise ValueError("Sample mismatch")
    for model, plan in plans.items():
        if baseline.reserve_exit(trading, plan) != plan or any(
            baseline.top(f[model]) != plan[d] for d, f in scores.items()
        ):
            raise ValueError("Unexpected portfolio")
    rights_check({"review": plans})
    path = out / "signals.json.gz"
    frozen = dict(plans=plans, scores={d: x.to_dict() for d, x in scores.items()})
    digest = baseline.archive(path, frozen)
    if json.loads(gzip.decompress(checked(path, digest))) != frozen:
        raise ValueError("Forecast lock mismatch")
    outcomes = baseline.labels(source, xs, windows)
    periods, result, tables, details = {}, {}, [], []
    for m in MODELS:
        rows = defaultdict(list)
        for d, f in scores.items():
            y = outcomes[d]
            per_scope = baseline.evaluate(sizes[d].assign(score=f[m], outcome=y), source[-1])
            per_scope["all"]["top20"] = float(y.loc[plans[m][d]].mean() - y.mean())
            for scope, stats in per_scope.items():
                rows[scope].append(dict(day=d, **stats))
        frames = {s: pd.DataFrame(v) for s, v in rows.items()}
        periods[m] = frames["all"]
        table, result[m] = assess(frames)
        tables.append(table.assign(model=m))
        details.extend(df.assign(model=m, scope=s) for s, df in frames.items())
    result["paired"] = compare(*(periods[m] for m in MODELS))
    _save(out, "periods", pd.concat(details, ignore_index=True))
    _save(out, "diagnostics", pd.concat(tables, ignore_index=True))
    _write_new(out / "prediction.json", dict(signals=digest, verdicts=result))
    return xs, plans, periods, result, digest


def accounts(source: tuple, trading: list, xs: dict, plans: dict, digest: str, out: Path) -> tuple:
    days, _, tape, _, active, endings, _ = source
    saved = json.loads((out / "prediction.json").read_bytes())
    if (
        saved["signals"] != digest
        or json.loads(gzip.decompress(checked(out / "signals.json.gz", digest)))["plans"] != plans
    ):
        raise ValueError("Unverified schedule")
    eligible = {d: list(x.index) for d, x in xs.items()}
    annual, paths, hashes, flows = {}, {}, {}, []
    for i, m in enumerate(MODELS, 1):
        _write_new(out / f"{m}.started.json", dict(model=m, year=2024, number=i, signals=digest))
        plan = plans[m]
        stats, ledger = baseline.batch_replay(
            tape, list(active.values()), endings, days, trading, plan
        )
        obj = dict(stats=stats, ledger=ledger)
        hashes[m] = baseline.archive(out / f"{m}.json.gz", obj)
        if "invalid" in stats or ledger["schedule"] != plan:
            raise ValueError(f"Invalid ledger {m}: {stats.get('invalid')}")
        a = baseline.settle_year(obj, trading, tape, set(active))
        schedule = {t: plan[t] for t in sorted(plan)[::2]}
        path = baseline.matched_path(
            ledger | dict(schedule=schedule), eligible, tape, active, endings
        )
        baseline.fees.reconcile(a, path)
        a["benchmark"] = baseline.performance([p["benchmark"] for p in path])
        paths[m] = path
        frame = attribution.ledger_rows(ledger, trading, list(xs), tape)
        if not np.allclose(
            [frame.net.sum(), -frame.cost.sum(), frame.dividend.sum(), -frame.tax.sum()],
            [a["net"], a["total_cost"], a["dividends"], a["reserve"]],
            rtol=0,
            atol=1e-5,
        ):
            raise ValueError("Unreconciled annual results")
        annual[m] = a
        flows.append(frame.assign(model=m))
        print(m, "ledger reconciled", flush=True)
    hashes["paths"] = baseline.archive(out / "paths.json.gz", paths)
    fields = [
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
        "dividends",
    ]
    _save(
        out,
        "annual",
        pd.DataFrame(
            [
                dict(
                    model=m,
                    **{k: a[k] for k in fields},
                    **a["costs"],
                    matched_gross=a["benchmark"]["cumulative"],
                )
                for m, a in annual.items()
            ]
        ),
    )
    return annual, hashes, pd.concat(flows, ignore_index=True)


def explain(
    source: tuple, flows: pd.DataFrame, xs: dict, periods: dict, plans: dict, out: Path
) -> dict:
    days, _, tape, _, active, _, _ = source
    detail, _ = attribution.decompose(flows, xs, days, tape, active)
    detail.to_csv(
        out / "attribution.csv.gz", mode="x", index=False, float_format="%.12g", compression="gzip"
    )
    styles = detail.groupby("model")[
        ["net", "price", "dividend", *attribution.PARTS, *attribution.ORDER]
    ].sum()
    styles.loc["delta"] = styles.loc["elastic"] - styles.loc["ols"]
    _save(out, "styles", styles.reset_index())
    states = {}
    for d, x in xs.items():
        j = days.index(d)
        hist, _ = historical_arrays(days[j - 240 : j + 1], list(x.index), tape, active)
        states[d] = attribution.state(hist) | dict(
            overlap=len(set(plans["ols"][d]) & set(plans["elastic"][d]))
        )
    tests = {}
    for key in ("date", "signal", "code"):
        result = attribution.contrast(detail, key)
        if not np.isclose(result.net.sum(), styles.at["delta", "net"], rtol=0, atol=1e-5):
            raise ValueError("Attribution gap")
        if key == "signal":
            if list(result.index) != list(xs):
                raise ValueError("Incomplete signal attribution")
            result = result.join(pd.DataFrame.from_dict(states, orient="index"))
            for m in MODELS:
                result[m + "_ic"] = periods[m].set_index("day").ic
        tests[key] = concentration(result)
        _save(out, key, result.reset_index())
    return tests


def run() -> None:
    limits()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    start = time.monotonic()
    weights, reference = locks()
    out = ROOT / "data/research" / STUDY
    out.mkdir(parents=True, exist_ok=False)
    _write_new(
        out / "protocol.json",
        dict(
            plan=PLAN,
            weights=WEIGHTS,
            attribution=ATTRIBUTION,
            previous=prior.LOCKS,
            readers=READERS,
            models=MODELS,
            cutoff="2024-12-31",
            files=fingerprint(
                ["scripts/study_elastic_crossyear.py", "src/qtrade/backtest/elastic_crossyear.py"]
            ),
        ),
    )
    source, trading = source_data()
    confirm(source, weights, reference)
    print("2023 all scores and baskets reproduced", usage(start), flush=True)
    xs, plans, periods, prediction, digest = predict(source, trading, weights, out)
    print("2024 scores locked, prediction assessed", usage(start), flush=True)
    annual, hashes, flows = accounts(source, trading, xs, plans, digest, out)
    stresses = explain(source, flows, xs, periods, plans, out)
    decision = decide(prediction, annual, stresses)
    _write_new(
        out / "summary.json",
        dict(
            annual=annual,
            sha256=hashes,
            signals=digest,
            stresses=stresses,
            decision=decision,
            **usage(start),
        ),
    )
    print(decision, usage(start))


if __name__ == "__main__":
    run()
