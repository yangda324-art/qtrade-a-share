"""Phase 6: attribution using only existing Phase 5 outcomes and filled ledgers."""

from __future__ import annotations

import gzip
import io
import json
import time

import numpy as np
import pandas as pd

from qtrade.backtest.elastic_attribution import (
    ORDER,
    PARTS,
    STYLES,
    contrast,
    decompose,
    ledger_rows,
    projection,
    state,
    stress,
)
from qtrade.strategies.research_signal_alpha import historical_arrays
from scripts import study_baseline_regularization as previous
from scripts.study_core_screen import ROOT, _write_new, checked, fingerprint, limits, usage

STUDY = "ashare_elastic_attribution_v1"
PLAN = "389237693f126c4e5f743c4f1d74d6570a3bb2db1ff92db58ad3218c29b3931c"
LOCKS = {
    "protocol.json": "19a478b0e395c0639abdd7a26433412ce2a43a84d9e5f0816a9c225fc159064a",
    "prediction.json": "f904aa93accf880a3595acd16389b4123dc15ab32ddefdf297ee8a8e7d8a18fe",
    "summary.json": "cb1c22120834bda3bffcff435d16aa32166c7cb9565251295d5a1768824dbed3",
    "periods.csv": "c5a08c7520524d4e13cf4f31239bf0d89a76ab3b6df0850ad99f8e4164a9eb18",
}
MODELS = ("ols", "elastic")
PEAKS = ["2023-04-12", "2023-06-12", "2023-07-12"]


def inputs() -> tuple:
    folder = ROOT / "data/research" / previous.STUDY
    saved = {n: checked(folder / n, h) for n, h in LOCKS.items()}
    lock = json.loads(saved["protocol.json"])
    if lock["files"] != fingerprint(previous.FILES) or lock["window"] != [
        "2021-01-04",
        "2023-12-29",
    ]:
        raise ValueError("Changed Phase 5 inputs")
    summary = json.loads(saved["summary.json"])
    signals = json.loads(
        gzip.decompress(
            checked(folder / "signals.json.gz", json.loads(saved["prediction.json"])["signals"])
        )
    )
    ledgers = {}
    for m in MODELS:
        data = json.loads(gzip.decompress(checked(folder / f"{m}.json.gz", summary["sha256"][m])))
        ledgers[m] = data["ledger"]
        if ledgers[m]["schedule"] != signals["plans"][m]:
            raise ValueError("Archived portfolio mismatch")
    source, digest = previous.load()
    if digest != lock["inputs"]:
        raise ValueError("Window hash mismatch")
    return (
        source,
        signals,
        ledgers,
        summary["annual"],
        pd.read_csv(io.BytesIO(saved["periods.csv"])),
    )


def signals_table(
    source: tuple, signals: dict, xs: dict, windows: dict, prior: pd.DataFrame
) -> pd.DataFrame:
    days, _, tape, _, actions, _, _ = source
    outcomes = previous.labels(source, xs, windows)
    ref = prior.set_index(["model", "day"])
    rows = []
    for d, x in xs.items():
        i = days.index(d)
        hist, _ = historical_arrays(days[i - 240 : i + 1], list(x.index), tape, actions)
        y = outcomes[d]
        row = dict(signal=d, **state(hist), pool=y.mean())
        styles = x[STYLES]
        for key in STYLES:
            order = styles[key].sort_index().sort_values(kind="stable").index
            n = len(x) // 5
            row[key + "_spread"] = y.loc[order[:n]].mean() - y.loc[order[-n:]].mean()
        for m in MODELS:
            scores = pd.Series(signals["scores"][d][m]).reindex(y.index)
            target = signals["plans"][m][d]
            if (
                not np.isfinite(scores).all()
                or target != scores.sort_index().nlargest(20).index.tolist()
            ):
                raise ValueError("Original signals changed")
            ranked = np.column_stack([scores.rank(), y.rank()])
            ranked -= ranked.mean(axis=0)
            for label, cols in {
                "ic": [],
                "partial": STYLES[:2],
                "reverse": STYLES[2:],
                "joint": STYLES,
            }.items():
                z = ranked - projection(styles[cols].to_numpy(), ranked) if cols else ranked
                row[m + "_" + label] = np.corrcoef(z.T)[0, 1]
            row[m + "_top20"] = y.loc[target].mean() - y.mean()
            keys = ["ic", "partial", "top20"]
            if not np.allclose(
                [row[m + "_" + k] for k in keys],
                ref.loc[(m, d), keys].to_numpy(dtype=float),
                rtol=0,
                atol=1e-10,
            ):
                raise ValueError("Unreconciled Phase 5 forecast")
        rows.append(row)
    table = pd.DataFrame(rows).set_index("signal")
    for m in MODELS:
        if sorted(table[m + "_ic"].nlargest(3).index) != PEAKS:
            raise ValueError("Changed IC peaks")
    return table


def summarize(
    detail: pd.DataFrame, signals: pd.DataFrame, pool: pd.Series, trading: list[str]
) -> tuple:
    daily = contrast(detail, "date").reindex(trading, fill_value=0)
    daily["pool"] = pool
    periods = signals.join(contrast(detail, "signal"), validate="one_to_one")
    symbols = contrast(detail, "code").sort_values("net", ascending=False)
    tests = {}
    for key, frame in [("day", daily), ("symbol", symbols), ("period", periods)]:
        for n in (1, 3):
            tests[f"{key}{n}"] = stress(frame, list(frame.net.nlargest(n).index))
        tests[key + "_range"] = [
            float(frame.net.sum() - v) for v in (frame.net.max(), frame.net.min())
        ]
    tests["known"] = stress(periods, PEAKS)
    tests["extreme"] = stress(daily, list(pool.abs().nlargest(5).index))
    regimes = []
    for key in ("up", "broad", "volatile"):
        for flag, g in periods.groupby(key):
            regimes.append(
                dict(
                    state=key,
                    flag=bool(flag),
                    n=len(g),
                    wins=int((g.net > 0).sum()),
                    ols=g.ols.sum(),
                    elastic=g.elastic.sum(),
                    delta=g.net.sum(),
                    mean=g.net.mean(),
                    median=g.net.median(),
                    without_best=g.net.sum() - g.net.max(),
                    ols_ic=g.ols_ic.mean(),
                    elastic_ic=g.elastic_ic.mean(),
                    joint=g.elastic_joint.mean(),
                )
            )
    totals = []
    for model, g in detail.groupby("model"):
        valid = g[STYLES[0]].notna()
        weights = g.loc[valid, "basis"]
        av = np.average(g.loc[valid, STYLES], axis=0, weights=weights)
        totals.append(
            dict(
                model=model,
                **g[["price", "dividend", *PARTS, *ORDER, "net"]].sum(),
                **dict(zip(STYLES, av, strict=True)),
                outside_weight=1 - weights.sum() / g.basis.sum(),
            )
        )
    styles = pd.DataFrame(totals).set_index("model")
    styles.loc["delta"] = styles.loc["elastic"] - styles.loc["ols"]
    delta = styles.loc["delta"]
    for name, frame in (("day", daily), ("period", periods), ("stock", symbols)):
        cols = ["net", *PARTS, *ORDER]
        if not np.allclose(frame[cols].sum(), delta[cols], rtol=0, atol=1e-5):
            raise ValueError("Inconsistent totals: " + name)
    return dict(
        days=daily, periods=periods, symbols=symbols, states=pd.DataFrame(regimes), styles=styles
    ), tests


def run() -> None:
    limits()
    started = time.monotonic()
    checked(ROOT / "research" / STUDY / "PLAN.md", PLAN)
    out = ROOT / "data/research" / STUDY
    if out.exists():
        raise FileExistsError(out)
    source, signals, ledgers, accounts, ref = inputs()
    _, xs, _, windows = previous.panels(source, "2023")
    days, _, tape, _, actions, _, _ = source
    trading = [d for d in days if d[:4] == "2023"]
    if sorted(signals["scores"]) != list(xs) or len(trading) != 242:
        raise ValueError("Ledger or signal cutoff mismatch")
    signals_df = signals_table(source, signals, xs, windows, ref)
    frames = []
    for m, ledger in ledgers.items():
        f = ledger_rows(ledger, trading, list(xs), tape)
        a = accounts[m]
        if not np.allclose(
            [f.net.sum(), -f.cost.sum(), f.dividend.sum(), -f.tax.sum()],
            [a["net"], a["total_cost"], a["dividends"], a["reserve"]],
            rtol=0,
            atol=1e-5,
        ):
            raise ValueError("Yearly totals differ: " + m)
        frames.append(f.assign(model=m))
    detail, pool = decompose(pd.concat(frames, ignore_index=True), xs, days, tape, actions)
    tables, tests = summarize(detail, signals_df, pool, trading)
    out.mkdir(parents=True, exist_ok=False)
    for key, table in tables.items():
        previous.prior._save(out, key, table.reset_index() if table.index.name else table)
    detail.to_csv(
        out / "attribution.csv.gz", index=False, mode="x", float_format="%.12g", compression="gzip"
    )
    _write_new(
        out / "summary.json",
        dict(
            plan=PLAN,
            inputs=LOCKS,
            files=fingerprint(
                [
                    "scripts/study_elastic_attribution.py",
                    "src/qtrade/backtest/elastic_attribution.py",
                ]
            ),
            tests=tests,
            **usage(started),
        ),
    )
    print(
        tables["styles"][
            ["net", "market", "size", "reversal", "residual", "outside", "tax", "cost"]
        ]
    )
    print(usage(started))


if __name__ == "__main__":
    run()
