"""Phase 36. Historical carry is an opportunity cost, not an account credit."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from qtrade.data import research_cgb as cgb
from qtrade.strategies import research_sleeve_cal as cal
from scripts import report_g150_frontier as prior
from scripts import study_g150_frontier as f
from scripts.replay_g150_continuous import checked, fingerprint, save

PLAN = f.PLAN.parents[1] / "ashare_g150_cal_v1" / "PLAN.md"
OUT = f.OUT.parent / PLAN.parent.name
RATES = OUT / "rates"
DEV = "development"
VAL = "validation"
ENDS = {DEV: date(2023, 12, 31), VAL: date(2026, 9, 24)}
PIN = "b48c10ad0831770df70c27e15c2adf8b96f36ae9476ad8a7910e79642a6f0211"
PRIOR = "0d3c07ee9e9d6eb1f1f091b1c067510b7a1768f10561ca9095bce56ad091d7b5"


def rules() -> dict:
    checked(PLAN, PIN)
    checked(Path(prior.__file__), PRIOR)
    checked(f.PLAN, f.PIN)
    return dict(
        plan=PIN,
        prior=PRIOR,
        code={Path(p.__file__).name: fingerprint(Path(p.__file__)) for p in (cal, cgb, f, f.model)},
        study=fingerprint(Path(__file__)),
        phase35=[prior.DEV, prior.VAL],
    )


def sources(phase: str) -> dict:
    return {
        f"{year}.{ext}": fingerprint(RATES / f"{year}.{ext}")
        for year in range(2020, ENDS[phase].year + 1)
        for ext in ("raw", "json")
    }


def read(phase: str, digest: str) -> dict:
    folder = OUT / phase
    record = json.loads(checked(folder / "receipt.json", digest).read_bytes())
    if (
        record["phase"] != phase
        or record["rules"] != rules()
        or record["sources"] != sources(phase)
    ):
        raise ValueError("Frozen inputs changed")
    for name, pin in record["files"].items():
        checked(folder / name, pin)
    return record


def yields(phase: str) -> pd.Series:
    end = ENDS[phase]
    rates = {}
    for year in range(2020, end.year + 1):
        rates.update(cgb.read_year(RATES, year, min(date(year, 12, 31), end)))
    series = pd.Series(rates, name="annual_yield", dtype=float)
    series.index = pd.to_datetime(series.index)
    series.index.name = "quote_date"
    return series


def accounts(phase: str) -> tuple:
    record, lock = f.read(phase, prior.DEV if phase == DEV else prior.VAL)
    if lock["development"] != (None if phase == DEV else prior.DEV):
        raise ValueError("Unexpected Phase 35 split")
    checked(Path(f.__file__), lock["rules"]["script"])
    checked(Path(f.model.__file__), lock["rules"]["formula"])
    refs, plans, _, _, meta = f.prev.original(phase)
    rows, frame = f.analyze(
        f.OUT / phase,
        record["lock"],
        record["accounts"],
        refs,
        plans,
        lock["fit"],
        meta["totals"]["lowvol_blend"],
    )
    daily = pd.read_csv(f.OUT / phase / "daily.csv", index_col="date", float_precision="round_trip")
    pd.testing.assert_frame_equal(frame, daily, check_exact=True)
    if rows != record["results"]:
        raise ValueError("Ledger mismatch")
    if phase == DEV and f.estimate(f.development_pair(refs)) != lock["fit"]:
        raise ValueError("Prior training estimates have changed")
    frame.index = pd.to_datetime(frame.index)
    return lock["fit"], rows, frame


def estimate(fit: dict, dates: pd.DatetimeIndex, aligned: pd.DataFrame) -> dict:
    if (
        len(dates) != 970
        or dates.year.min() != 2020
        or dates.year.max() != 2023
        or not aligned.index.equals(dates[2:])
    ):
        raise ValueError("Development dates only")
    mu, cov = np.array(fit["mu"]), np.array(fit["cov"])
    zero = cal.allocation(mu, cov, 0.0)
    if zero["weights"] != fit["weights"]:
        raise ValueError("Baseline weights changed")
    allocation = cal.allocation(mu, cov, float(aligned.rf.mean() * 252))
    amounts = {k: list(f.split(w)) for k, w in allocation["weights"].items()}
    if amounts != fit["amounts"]:
        raise ValueError("New accounts required: no linear scaling")
    return dict(original=zero, adjusted=allocation, amounts=amounts, mu=fit["mu"], cov=fit["cov"])


def evaluate(baseline: dict, frame: pd.DataFrame, aligned: pd.DataFrame, fit: dict) -> tuple:
    years = sorted(set(frame.index.year))
    totals, annual, judged = [], [], {}
    daily = aligned.copy()
    for k in f.model.METHODS:
        ref = baseline[k]
        if [ref["g150"], ref["lowvol"]] != fit["amounts"][k]:
            raise ValueError("Cannot reuse a different funding level")
        net = frame[k + "_net_return"].loc[aligned.index]
        daily[k + "_excess"] = net - aligned.rf
        perf = cal.performance(net, aligned.rf)
        totals.append(
            dict(
                method=k,
                initial_g150=ref["g150"],
                original=ref["sharpe"],
                **perf,
                **{
                    p: ref[p]
                    for p in ("net", "cagr", "drawdown", "costs", "volatility", "exposure", "fills")
                },
            )
        )
        by_year = {}
        for year in years:
            tag = str(year)
            r = net[net.index.year == year]
            old = ref["years"][tag]
            line = cal.performance(r, aligned.rf.loc[r.index])
            annual.append(dict(method=k, year=year, net=old["net"], original=old["sharpe"], **line))
            by_year[tag] = line
        judged[k] = dict(
            cagr=ref["cagr"], drawdown=ref["drawdown"], years=by_year, sharpe=perf["sharpe"]
        )
    gates = {k: f.judge(x, judged["equal"]) for k, x in judged.items()}
    return dict(
        summary=pd.DataFrame(totals), annual=pd.DataFrame(annual), daily=daily.reset_index()
    ), gates


def compute(phase: str, frozen: dict | None) -> tuple:
    if (phase == DEV) != (frozen is None):
        raise ValueError("Frozen development missing or misapplied")
    prior_fit, rows, frame = accounts(phase)
    rates = yields(phase)
    dates = frame.index
    if not dates.isin(rates.index).all():
        raise ValueError(f"Missing trading dates: {dates.difference(rates.index)}")
    aligned = cal.benchmark(dates, rates.loc[: dates[-1]])
    if phase == DEV:
        fit = estimate(prior_fit, dates, aligned)
    else:
        if (
            len(dates) != 663
            or dates[0].year != 2024
            or dates[-1].date() != ENDS[VAL]
            or not aligned.index.equals(dates[1:])
        ):
            raise ValueError("Changed validation interval")
        fit = frozen["fit"]
        if any(fit[key] != prior_fit[key] for key in ("mu", "cov", "amounts")):
            raise ValueError("Inconsistent prior fit")
    tables, gates = evaluate(rows, frame, aligned, fit)
    segment = rates[rates.index.year >= dates[0].year]
    tables["rates"] = segment.reset_index()
    coverage = dict(
        quotes=len(segment),
        account_days=len(dates),
        matched=len(aligned),
        first=aligned.index[0].date().isoformat(),
        last=dates[-1].date().isoformat(),
        max_age=int(aligned.age_days.max()),
        avg_quote=float(aligned.annual_yield.mean()),
    )
    return tables, dict(
        fit=fit,
        coverage=coverage,
        gates=gates,
        passed=bool(gates["msr"]["passed"] and (phase == DEV or frozen["passed"])),
    )


def run(development: str | None = None) -> None:
    phase = DEV if development is None else VAL
    folder = OUT / phase
    if folder.exists():
        raise FileExistsError(folder)
    pins = rules()
    frozen = read(DEV, development) if development else None
    inputs = sources(phase)
    tables, record = compute(phase, frozen)
    if pins != rules() or inputs != sources(phase):
        raise ValueError("Inputs changed during comparison")
    folder.mkdir()
    files = {}
    for name, data in tables.items():
        path = folder / (name + ".csv")
        data.to_csv(path, index=False, mode="x")
        files[path.name] = fingerprint(path)
    digest = save(
        folder / "receipt.json",
        dict(
            phase=phase, development=development, rules=pins, sources=inputs, files=files, **record
        ),
    )
    print(record["coverage"], record["fit"]["adjusted"]["points"]["tangent"], record["passed"])
    print(tables["summary"][["method", "original", "matched_zero", "sharpe", "annual_rf"]])
    print(phase, digest, flush=True)
