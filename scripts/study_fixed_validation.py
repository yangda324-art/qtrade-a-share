"""Evaluate the signed predictions, never a refitted model, on reserved 2024 labels."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scripts import score_fixed_validation as frozen
from scripts.score_fixed_validation import MODELS, OUT, PANEL, checked, dev, raw, stage

GROUPS = [f"g{i}" for i in range(1, 6)]


def gates(row: pd.Series) -> dict[str, bool]:
    return {
        "prediction": bool(
            row.ic >= 0.03 and row.positive_fraction > 0.5 and row.positive_quarters >= 3
        ),
        "groups": bool(
            (np.diff(row[GROUPS].to_numpy(dtype=float)) < 0).all()
            and row.spread >= 0.005
            and row.top5 > 0
        ),
        "controls": bool(row.partial_ic >= 0.02 and row.partial_positive_quarters >= 3),
    }


def locked(out: Path, clock: pd.DataFrame) -> dict:
    record = json.loads((out / "predictions.json").read_text())
    if (
        record["plan"] != frozen.PIN
        or record["models"] != MODELS
        or record["script"] != raw.fingerprint(Path(frozen.__file__))
        or list(record["dates"]) != clock.signal.tolist()
    ):
        raise ValueError("Incomplete or stale forecasts")
    for d, stamp in record["dates"].items():
        checked(out / (d + ".npz"), stamp)
    return record


def evaluate(out: Path) -> pd.DataFrame:
    manifest, clock, coef = frozen.protocol()
    record = locked(out, clock)

    def panel(kind: str) -> pq.ParquetFile:
        key = "validation_" + kind + ".parquet"
        return pq.ParquetFile(checked(PANEL / key, manifest["outputs"][key]))

    xf, yf = panel("features"), panel("outcomes")
    rows = []
    for i, signal in enumerate(clock.itertuples()):
        d = signal.signal
        x = xf.read_row_group(
            i, columns=["signal", "code", "total", "float"], use_threads=False
        ).to_pandas()
        y = yf.read_row_group(
            i, columns=["signal", "code", "exit", "entry", "gross_return"], use_threads=False
        ).to_pandas()
        if (
            not x.signal.eq(d).all()
            or not y.signal.eq(d).all()
            or not y.exit.eq(signal.exit).all()
            or not y.entry.eq(signal.entry).all()
            or not x.code.is_unique
            or not x.code.equals(y.code)
        ):
            raise ValueError("Misaligned panel: " + d)
        with np.load(out / (d + ".npz"), allow_pickle=False) as block:
            names, ranks, scores = block["codes"], block["ranks"], block["scores"]
        valid = ~x.code.isin(record["excluded"][d])
        if not np.array_equal(names, x.code[valid]) or not np.allclose(
            scores, dev.fm.matrix(ranks) @ coef.to_numpy().T, rtol=0, atol=1e-12
        ):
            raise ValueError("Forecast or roster changed: " + d)
        gross = y.gross_return.to_numpy(dtype=float)[valid]
        section = dev.Section(names, ranks, dev.stats.controls(x.loc[valid]), gross)
        for model, pred in zip(MODELS, scores.T, strict=True):
            metrics, _ = dev.score_model(section, pred)
            rows.append(
                dict(
                    signal=d,
                    entry=signal.entry,
                    exit=signal.exit,
                    quarter=pd.Timestamp(d).quarter,
                    model=model,
                    roster=len(x),
                    scored=len(gross),
                    observed=np.isfinite(gross).sum(),
                    **metrics,
                )
            )
    return pd.DataFrame(rows)


def summarize(daily: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if daily.isna().any().any():
        raise ValueError("Missing diagnostic")
    periods = daily.groupby("signal").quarter.first()
    folds = [(None, np.flatnonzero(periods == q)) for q in range(1, 5)]

    def series(col: str) -> np.ndarray:
        return daily.pivot(index="signal", columns="model", values=col)[MODELS].to_numpy()

    ic, partial = series("ic"), series("partial_ic")
    diag = dev.stats.diagnostics(ic, folds)
    diag = diag.join(dev.stats.diagnostics(partial, folds).add_prefix("partial_"))
    diag.index = pd.Index(MODELS, name="model")
    diag["positive_fraction"] = (ic > 0).mean(axis=0)
    means = ["benchmark", "top1", "top5", "spread", *GROUPS, "cover1", "cover5"]
    diag = diag.join(daily.groupby("model")[means].mean())
    diag = diag.join(diag.apply(gates, axis=1, result_type="expand"))
    diag["passed"] = diag[["prediction", "groups", "controls"]].all(axis=1)
    paired = []
    for j, model in enumerate(MODELS[1:], 1):
        diff = dev.stats.diagnostics(ic[:, [j]] - ic[:, [0]], folds).iloc[0]
        paired.append(
            dict(
                model=model,
                vs="equal",
                delta_ic=diff.ic,
                hac_se=diff.hac_se,
                quarters_ahead=int(diff.positive_quarters),
                delta_partial=(partial[:, j] - partial[:, 0]).mean(),
                delta_top5=diag.top5.iloc[j] - diag.top5.iloc[0],
            )
        )
    quarters = daily.groupby(["quarter", "model"])[["ic", "partial_ic", *means]].mean()
    quarters["dates"] = daily.groupby(["quarter", "model"]).size()
    return dict(
        daily=daily,
        summary=diag.reset_index(),
        paired=pd.DataFrame(paired),
        quarterly=quarters.reset_index(),
    )


def run(out: Path) -> None:
    start = time.monotonic()
    tables = summarize(evaluate(out))
    files = {}
    for k, v in tables.items():
        path = out / (k + ".csv")
        v.to_csv(path, mode="x", index=False)
        files[path.name] = raw.fingerprint(path)
    summary = tables["summary"]
    passed = summary.loc[summary.passed, "model"].tolist()
    audit = dict(
        plan=frozen.PIN,
        predictions=raw.fingerprint(out / "predictions.json"),
        script=raw.fingerprint(Path(__file__)),
        files=files,
        eligible=passed,
        usage=stage.usage(start),
    )
    with (out / "validation.json").open("x") as f:
        json.dump(audit, f, indent=2)
    print(
        summary[
            [
                "model",
                "ic",
                "partial_ic",
                "positive_fraction",
                "top5",
                *GROUPS,
                "prediction",
                "groups",
                "controls",
                "passed",
            ]
        ].to_string(index=False)
    )
    print("Eligible for replay:", passed)


if __name__ == "__main__":
    sys.addaudithook(stage._no_network)
    run(OUT)
