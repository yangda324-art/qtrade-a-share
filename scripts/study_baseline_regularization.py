"""Phase 5: purged development folds, frozen 2023 predictions, four offline accounts."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from qtrade.backtest.baseline_simplification import evaluate, yearly
from qtrade.backtest.batch_swing import batch_replay
from qtrade.backtest.factor_screen import block_probabilities, holm
from qtrade.backtest.low_vol_robustness import matched_path
from qtrade.backtest.swing_runoff import reserve_exit
from qtrade.backtest.turnover_alpha import _labels
from qtrade.data.research_regularization import END, START, prices
from qtrade.strategies.research_regularization import COLUMNS, GRID, fit, sensitivity, top, tune
from scripts import study_baseline_diagnosis as prior
from scripts import study_baseline_fees as fees
from scripts.collect_amihud_size import prior as cohort
from scripts.run_swing_study import archive
from scripts.study_broker_factors import basket, performance
from scripts.study_core_screen import ROOT, _write_new, checked, fingerprint, limits, usage
from scripts.study_turnover_alpha import settle_year
from scripts.study_w036_e import target

STUDY = "ashare_baseline_regularization_v1"
PLAN = "feb45e74d3f922514c11a03a596b1b16a8a2949686f68a7aa7536e503fae8283"
ENGINE = "28e7ae9a6f2507f1b57d61f32aeb1437e15123d3d5f19153c8247c21e9637520"
FILES = [
    *fees.FILES,
    *prior.FILES,
    "scripts/study_baseline_regularization.py",
    "scripts/study_w036_e.py",
    "src/qtrade/data/research_regularization.py",
    "src/qtrade/strategies/research_regularization.py",
    "src/qtrade/strategies/research_w036_e.py",
    "src/qtrade/backtest/turnover_alpha.py",
    "src/qtrade/backtest/factor_screen.py",
    "src/qtrade/backtest/baseline_simplification.py",
]


def load() -> tuple:
    original = set(cohort("protocol")["prefix_sha256"])
    extra = json.loads(checked(prior.EXTRA / "cohort.json", prior.LOCK))["collection_order"]
    names = original.union(extra)
    if len(original) != 100 or len(extra) != 100 or len(names) != 200:
        raise ValueError("Changed cohort")
    caps = prior.prefix.snapshots(prior.OUT / "study/snapshots.json.gz")
    endings = prior.delistings(ROOT / prior.EVENT_AUDIT) | {
        "sz.002220": "2020-08-11",
        "sh.600891": "2021-05-12",
    }
    # Membership is fixed before scoring. A pre-window delisting has no bars in scope.
    tape = defaultdict(dict)
    digests = {}
    for c in sorted(names):
        last = endings.get(c, END)
        if last < START:
            continue
        if c in original:
            path = sorted(prior.PRICES.glob(c + ".*.json.gz"))[0]
        else:
            paths = list(prior.EXTRA.glob(f"batch_0[123]/{c}.*.json.gz"))
            if len(paths) > 1:
                raise ValueError("Ambiguous expansion file")
            path = paths[0] if paths else prior.OUT / f"prices/{c}.json.gz"
        rows = prices(path, c, last)
        digests[c] = hashlib.sha256(json.dumps(rows, allow_nan=False).encode()).hexdigest()
        for row in rows:
            tape[row["session_date"]][c] = row
    days = sorted(tape)
    if Counter(d[:4] for d in days) != {"2021": 243, "2022": 242, "2023": 242} or any(
        set(tape[d]) != {c for c in names if d <= endings.get(c, END)} for d in days
    ):
        raise ValueError("Unexplained bar gap")
    # The existing corporate-action readers bound mixed archives at the development cutoff.
    events = [
        e
        for e in prior.actions(ROOT / prior.SOURCES["events"]) + prior._extra_events(extra)
        if START <= e["record_date"] <= e["ex_date"] <= END
    ]
    if Counter(e["ex_date"][:4] for e in events) != {"2021": 133, "2022": 125, "2023": 118}:
        raise ValueError("Corporate event mismatch")
    active = prior.verify_events(events, days)
    terms = defaultdict(list)
    for e in events:
        terms[e["code"]].append(e)
    endings = {c: d for c, d in endings.items() if START <= d <= END}
    digest = hashlib.sha256(
        json.dumps([digests, events, endings, caps], sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    return (days, caps, dict(tape), terms, active, endings, original), digest


def panels(source: tuple, year: str) -> tuple:
    days, caps, tape, _, actions, _, _ = source
    if year not in fees.COUNTS or days[0] != START or days[-1] != END:
        raise ValueError("Invalid study window")
    i = days.index(min(d for d in caps if d[:4] == year))
    clock = days[i : i + 221 : 10]
    if i < 240 or len(clock) != 23 or days[i + 226][:4] != year or not set(clock) <= set(caps):
        raise ValueError("Incomplete schedule")
    xs, sizes, windows = {}, {}, {}
    for d in clock[:-1:2]:
        j = days.index(d)
        x, sizes[d] = prior._matrix(days[j - 240 : j + 1], caps[d], tape, actions)
        xs[d] = x[list(COLUMNS)]
        windows[d] = days[j : j + 22]
        if not np.allclose(xs[d].mean(), 0, atol=1e-10) or not np.allclose(
            xs[d].std(ddof=0), 1, atol=1e-10, rtol=0
        ):
            raise ValueError("Unexpected scaling")
    if sum(map(len, xs.values())) != fees.COUNTS[year]:
        raise ValueError("Sample mismatch")
    return clock, xs, sizes, windows


def labels(source: tuple, xs: dict, windows: dict) -> dict:
    _, _, tape, terms, _, endings, _ = source
    result = {}
    for day, x in xs.items():
        y, _, _ = _labels(list(x.index), windows[day], tape, terms, endings)
        if not x.index.equals(y.index) or not np.isfinite(y).all():
            raise ValueError("Changed response")
        result[day] = y
    return result


def train(source: tuple, out: Path) -> tuple:
    _, xs, _, windows = panels(source, "2022")
    outcomes = labels(source, xs, windows)
    samples = {d: (x, target(outcomes[d])) for d, x in xs.items()}
    exits = {d: v[-1] for d, v in windows.items()}
    selected, cv = tune(samples, exits)
    weights = {name: fit(samples, p) for name, p in selected.items()}
    prior._save(out, "folds", cv)
    _write_new(
        out / "frozen.json",
        dict(selected=selected, exits=exits, weights={n: w.to_dict() for n, w in weights.items()}),
    )
    return samples, selected, weights


def freeze(source: tuple, training: tuple, out: Path) -> tuple:
    samples, selected, weights = training
    clock, xs, sizes, windows = panels(source, "2023")
    if max(t for t in samples) >= clock[0]:
        raise ValueError("Unordered review dates")
    scores = {d: x @ pd.DataFrame(weights) for d, x in xs.items()}
    trading = [d for d in source[0] if d[:4] == "2023"]
    plans = {k: basket(clock, scores, k) for k in GRID}
    stable, details, kept = {}, {}, {}
    for k, p in plans.items():
        if reserve_exit(trading, p) != p or any(top(f[k]) != p[d] for d, f in scores.items()):
            raise ValueError("Unsafe schedule")
        stable[k], details[k], kept[k] = sensitivity(samples, xs, weights[k], selected[k])
    h = archive(
        out / "signals.json.gz",
        dict(plans=plans, scores={d: x.to_dict() for d, x in scores.items()}),
    )
    for name, tables in [("coefficients", details), ("retention", kept)]:
        prior._save(
            out, name, pd.concat([f.assign(model=k) for k, f in tables.items()], ignore_index=True)
        )
    _write_new(out / "stability.json", stable)
    return scores, plans, sizes, windows, stable, h


def forecast(source: tuple, frozen: tuple, out: Path) -> dict:
    scores, plans, sizes, windows, stable, digest = frozen
    outcomes = labels(source, scores, windows)
    periods, diagnostics, tables, drops = {}, {}, [], []
    original = source[-1]
    for name in GRID:
        rows = defaultdict(list)
        for day, f in scores.items():
            y = outcomes[day]
            frame = sizes[day].assign(score=f[name], outcome=y)
            metrics = evaluate(frame, original)
            metrics["all"]["top20"] = float(y.loc[plans[name][day]].mean() - y.mean())
            metrics["all"]["mse"] = float(((f[name] - target(y)) ** 2).mean())
            for scope, stats in metrics.items():
                rows[scope].append(dict(day=day, **stats))
        panels_by_scope = {s: pd.DataFrame(v) for s, v in rows.items()}
        periods[name] = panels_by_scope["all"]
        table, stress, verdict = yearly(panels_by_scope, "2023")
        tables.append(table.assign(model=name))
        drops.append(stress.assign(model=name))
        diagnostics[name] = verdict
    base = periods["ols"]
    challengers = [k for k in GRID if k != "ols"]
    delta = np.column_stack([periods[k].ic - base.ic for k in challengers])
    probs = block_probabilities(delta, simultaneous=False)
    adj = holm(dict(zip(challengers, probs.tolist(), strict=True)))
    for name, p in periods.items():
        d = diagnostics[name]
        d["ic"] = float(p.ic.mean())
        d["partial"] = float(p.partial.mean())
        d["top20"] = float(p.top20.mean())
        if name != "ols":
            gains = p.ic - base.ic
            d["paired"] = dict(
                delta=float(gains.mean()),
                wins=int((gains > 0).sum()),
                p=float(probs[challengers.index(name)]),
                holm=adj[name],
            )
            d["eligible"] = bool(
                d["passed"]
                and gains.mean() > 0
                and adj[name] <= 0.10
                and p.partial.mean() >= base.partial.mean()
                and p.top20.mean() >= base.top20.mean()
                and stable[name]["retention"] >= stable["ols"]["retention"]
            )
    prior._save(out, "diagnostics", pd.concat(tables, ignore_index=True))
    prior._save(out, "stress", pd.concat(drops, ignore_index=True))
    prior._save(
        out,
        "periods",
        pd.concat([p.assign(model=k) for k, p in periods.items()], ignore_index=True),
    )
    _write_new(out / "prediction.json", dict(verdicts=diagnostics, signals=digest))
    return diagnostics


def accounts(source: tuple, frozen: tuple, diagnostics: dict, out: Path) -> dict:
    days, _, tape, _, active, endings, _ = source
    scores, plans, _, _, _, digest = frozen
    recorded = json.loads((out / "prediction.json").read_bytes())
    if recorded != {"verdicts": diagnostics, "signals": digest}:
        raise ValueError("Missing prediction assessment")
    checked(out / "signals.json.gz", digest)
    trading = [d for d in days if d[:4] == "2023"]
    if len(trading) != 242 or trading[-1] != END or tuple(plans) != tuple(GRID):
        raise ValueError("Unexpected cases")
    eligible = {t: list(f.index) for t, f in scores.items()}
    annual, paths, hashes = {}, {}, {}
    for name, plan in plans.items():
        _write_new(
            out / f"{name}.started.json", dict(model=name, year=2023, number=len(annual) + 1)
        )
        stats, ledger = batch_replay(tape, list(active.values()), endings, days, trading, plan)
        obj = dict(stats=stats, ledger=ledger)
        hashes[name] = archive(out / f"{name}.json.gz", obj)
        if "invalid" in stats:
            raise ValueError(f"{name}: {stats['invalid']}")
        account = settle_year(obj, trading, tape, set(active))
        signals = {t: plan[t] for t in sorted(plan)[::2]}
        path = matched_path(ledger | dict(schedule=signals), eligible, tape, active, endings)
        fees.reconcile(account, path)
        paths[name] = path
        account["benchmark"] = performance([p["benchmark"] for p in path])
        if name != "ols":
            ref = annual["ols"]
            account["nominate"] = bool(
                diagnostics[name]["eligible"]
                and account["return"] >= ref["return"]
                and account["drawdown"] <= ref["drawdown"]
            )
        annual[name] = account
        print("2023", name, "reconciled", flush=True)
    hashes["paths"] = archive(out / "paths.json.gz", paths)
    rows = []
    for name, a in annual.items():
        row = {
            k: a[k]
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
                "dividends",
            )
        }
        rows.append(
            dict(model=name, **row, **a["costs"], matched_gross=a["benchmark"]["cumulative"])
        )
    prior._save(out, "annual", pd.DataFrame(rows))
    return dict(annual=annual, sha256=hashes)


def run() -> None:
    limits()
    start = time.monotonic()
    import sklearn

    out = ROOT / "data/research" / STUDY
    checked(ROOT / "research" / STUDY / "PLAN.md", PLAN)
    protocol = json.loads(checked(ROOT / "data/research" / fees.STUDY / "protocol.json", ENGINE))
    if protocol["files"] != fingerprint(fees.FILES):
        raise ValueError("Changed account code")
    out.mkdir(parents=True, exist_ok=False)
    source, digest = load()
    if digest != "fc57bf51c723bae29ad4abac89330d868ad5436facbe33f74cbac4010d892eba":
        raise ValueError("Input slice changed")
    _write_new(
        out / "protocol.json",
        dict(
            plan=PLAN,
            files=fingerprint(FILES),
            grid=GRID,
            columns=COLUMNS,
            inputs=digest,
            window=[START, END],
            warmup="2021",
            training="2022",
            review="2023",
            versions=dict(sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__),
        ),
    )
    training = train(source, out)
    print("2022 frozen:", training[1], flush=True)
    frozen = freeze(source, training, out)
    diagnostics = forecast(source, frozen, out)
    print(
        "2023 predictions and stability archived; eligible:",
        [k for k, d in diagnostics.items() if d.get("eligible")],
        flush=True,
    )
    result = accounts(source, frozen, diagnostics, out)
    _write_new(out / "summary.json", dict(**result, **usage(start)))
    print(usage(start))


if __name__ == "__main__":
    run()
