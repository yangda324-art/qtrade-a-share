"""Phase 8: reconcile existing accounts and archived picks, without running an account."""

from __future__ import annotations

import gzip
import io
import json
import time

import numpy as np
import pandas as pd
import pyarrow as pa

from qtrade.backtest import elastic_attribution as attribution
from qtrade.backtest.elastic_crossyear import MODELS
from qtrade.backtest.elastic_selection import assess_year, match, targets, verdict
from qtrade.backtest.swing_study import CAP, START
from scripts import study_elastic_crossyear as previous
from scripts.study_baseline_diagnosis import _save
from scripts.study_core_screen import ROOT, _write_new, checked, fingerprint, limits, usage

STUDY = "ashare_elastic_selection_v1"
PLAN = "35545a498798b6bd5487e416e93b0b916eb0a9a5668f6b151ba5c6cba0dc2557"
PINS = {
    "protocol.json": "3ee340a0b463e8cc8c4404b77255686e7b93b959fe78d5fb33fddea9aaa7f90f",
    "summary.json": "22e110266e414d3aafca679e18bddeaa8422016b219755c788f110c1474b790d",
    "periods.csv": "d9d089122d84548f5075c5519e667089da978481d75ba14510f11ea50b932566",
}
DATA = ROOT / "data/research"


def locked_inputs() -> tuple:
    checked(ROOT / "research" / STUDY / "PLAN.md", PLAN)
    folder = DATA / previous.STUDY
    protocol = json.loads(checked(folder / "protocol.json", PINS["protocol.json"]))
    if (
        protocol["files"] != fingerprint(list(protocol["files"]))
        or protocol["plan"] != previous.PLAN
        or protocol["weights"] != previous.WEIGHTS
        or protocol["cutoff"] != "2024-12-31"
        or protocol["previous"] != previous.prior.LOCKS
        or (float(START), float(CAP)) != (3500000.0, 0.8)
    ):
        raise ValueError("Changed Phase 7 protocol or portfolio budget")
    weights, reference = previous.locks()
    current = json.loads(checked(folder / "summary.json", PINS["summary.json"]))
    signals = json.loads(gzip.decompress(checked(folder / "signals.json.gz", current["signals"])))
    return weights, {"2023": reference, "2024": signals}


def history(year: str) -> tuple:
    if year not in {"2023", "2024"}:
        raise ValueError("Not a registered comparison year")
    folder, pins = (
        (DATA / previous.baseline.STUDY, previous.prior.LOCKS)
        if year == "2023"
        else (DATA / previous.STUDY, PINS)
    )
    summary = json.loads(checked(folder / "summary.json", pins["summary.json"]))
    ref = pd.read_csv(io.BytesIO(checked(folder / "periods.csv", pins["periods.csv"])))
    if "scope" in ref:
        ref = ref.loc[ref.scope == "all"]
    ledgers = {
        m: json.loads(gzip.decompress(checked(folder / f"{m}.json.gz", summary["sha256"][m])))[
            "ledger"
        ]
        for m in MODELS
    }
    return summary["annual"], ref, ledgers


def reconcile(source: tuple, year: str, w: pd.DataFrame, signals: dict) -> tuple:
    days, _, tape, _, active, _, _ = source
    annual, ref, ledgers = history(year)
    xs, scores, _, windows, plans = previous.panels(source, w, year)
    trading = [d for d in days if d.startswith(year + "-")]
    if list(xs) != sorted(signals["scores"]) or len(trading) != 242 or len(xs) != 11:
        raise ValueError("Missing signals or sessions")
    for d, f in scores.items():
        saved = pd.DataFrame({m: signals["scores"][d][m] for m in MODELS})
        if set(f.index) != set(saved.index) or not np.allclose(
            f, saved.loc[f.index], atol=1e-10, rtol=0
        ):
            raise ValueError(f"Changed historical forecasts on {d}")
    outcomes = previous.baseline.labels(source, xs, windows)
    books = []
    for m in MODELS:
        if ledgers[m]["schedule"] != plans[m] or plans[m] != signals["plans"][m]:
            raise ValueError("Changed historical basket")
        known = ref.loc[ref.model == m].set_index("day")
        if list(known.index) != list(xs):
            raise ValueError("Changed historical calendar")
        for d, y in outcomes.items():
            check = [len(y), y.mean(), y.loc[plans[m][d]].mean() - y.mean()]
            if not np.allclose(
                known.loc[d, ["n", "pool", "top20"]].astype(float), check, atol=1e-10, rtol=0
            ):
                raise ValueError(f"Historical labels differ for {d} {m}")
        a = annual[m]
        f = attribution.ledger_rows(ledgers[m], trading, list(xs), tape)
        if not np.allclose(
            [f.net.sum(), -f.cost.sum(), f.dividend.sum(), -f.tax.sum()],
            [a["net"], a["total_cost"], a["dividends"], a["reserve"]],
            rtol=0,
            atol=1e-5,
        ):
            raise ValueError(f"Cash-flow gap: {year} {m}")
        books.append(f.assign(model=m))
    detail, _ = attribution.decompose(pd.concat(books, ignore_index=True), xs, days, tape, active)
    return xs, plans, outcomes, windows, detail, annual


def pressure(series: pd.Series) -> dict:
    best = series.idxmax()
    return dict(
        best=best, largest=float(series.loc[best]), remaining=float(series.drop(best).sum())
    )


def analyze(source: tuple, year: str, weights: pd.DataFrame, signals: dict) -> tuple:
    xs, plans, outcomes, windows, detail, annual = reconcile(source, year, weights, signals)
    rows, stocks = [], []
    for d, x in xs.items():
        r, f = targets(x, outcomes[d], {m: plans[m][d] for m in MODELS})
        rows.append(dict(signal=d, entry=windows[d][1], exit=windows[d][-1], **r))
        stocks.append(f.assign(signal=d))
    baskets = pd.DataFrame(rows).set_index("signal")
    legs, symbols = match(detail)
    by_signal = legs.groupby("signal").sum(numeric_only=True)
    by_date = legs.groupby("date").sum(numeric_only=True)
    if not baskets.index.equals(by_signal.index):
        raise ValueError("Unpaired target and account periods")
    periods = baskets.join(
        by_signal.rename(columns={k: "held_" + k for k in ("size", "reversal", "residual")})
    )
    tests = assess_year(periods, year)
    totals = by_signal.sum()
    actual = annual["elastic"]["net"] - annual["ols"]["net"]
    if not np.allclose(
        [
            totals.matched + totals.unmatched,
            totals.elastic_raw - totals.ols_raw,
            totals.elastic_net - totals.ols_net + totals.unmatched,
            symbols.matched.sum() + totals.unmatched,
        ],
        actual,
        rtol=0,
        atol=1e-5,
    ):
        raise ValueError("Unexplained original P&L gap")
    tests.update(
        original=actual,
        matched_pp=100 * float(totals.matched) / float(START),
        share=float(totals.matched) / actual if actual else None,
        gross_pp=100 * float(totals.gross_delta) / float(START),
        totals=totals.to_dict(),
        mean_targets=baskets.mean(numeric_only=True).to_dict(),
        largest_date=pressure(by_date.matched),
        largest_stock=pressure(symbols.set_index("code").matched),
        segments=dict(
            active=len(legs),
            common=int((legs.common > 0).sum()),
            one_sided=int(((legs.ols_base > 0) ^ (legs.elastic_base > 0)).sum()),
            both_idle=2 * 242 - len(legs),
        ),
    )
    return tests, dict(
        periods=periods.reset_index(),
        targets=pd.concat(stocks, ignore_index=True),
        legs=legs,
        dates=by_date.reset_index(),
        stocks=symbols,
    )


def run() -> None:
    limits()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    start = time.monotonic()
    out = DATA / STUDY
    if out.exists():
        raise FileExistsError(out)
    weights, signals = locked_inputs()
    source, _ = previous.source_data()
    results, tables = {}, {}
    for year in ("2023", "2024"):
        results[year], tables[year] = analyze(source, year, weights, signals[year])
        print(year, "reconciled", usage(start), flush=True)
    decision = verdict(results)
    out.mkdir(parents=True, exist_ok=False)
    _write_new(
        out / "protocol.json",
        dict(
            plan=PLAN,
            previous=PINS,
            weights=previous.WEIGHTS,
            files=fingerprint(
                ["scripts/study_elastic_selection.py", "src/qtrade/backtest/elastic_selection.py"]
            ),
            cutoff="2024-12-31",
            account_replays=0,
        ),
    )
    for year, files in tables.items():
        (out / year).mkdir()
        for name, table in files.items():
            _save(out / year, name, table)
    _write_new(out / "summary.json", dict(years=results, decision=decision, **usage(start)))
    print(decision, usage(start))


if __name__ == "__main__":
    run()
