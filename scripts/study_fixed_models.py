"""Phase 3B. Offline, fixed-feature model comparison with purged nested tuning."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from qtrade.backtest import development_screen as stats
from qtrade.strategies import research_fixed_models as fm
from qtrade.strategies.research_regularization import EPS
from scripts import roll_development_selection as roll
from scripts.build_development_ranks import PANEL, RANKS, raw, stage

NAME = "ashare_fixed_models_v1"
OUT = roll.OUT.parent / NAME
PLAN = raw.ROOT / "research" / NAME / "PLAN.md"
PIN = "3e1e31174e910e19002f9b6c8ab37fe34a705e3549fa70296a8dfc1cf35b626a"
INPUTS = {
    PLAN: PIN,
    roll.FIXED: roll.REFERENCE,
    RANKS / "catalog.csv": "60a7fc0571befea5ce2b681083c69ae02ac489e1fdc88a34641be76b4434d7a1",
    RANKS / "audit.json": "7025719450d8c1f2c4feea46b90a76f418f9fc10c1a429022e6cd1fa2808c7b7",
    PANEL
    / "train_features.parquet": "d9eb5abb44b3a804511473ce421f35be51c564b3a4a828a65b49b1faa0d5e344",
    PANEL
    / "train_outcomes.parquet": "f12a1e5fbe875593a558b752e1e44f08e50a3a8fa1e39f1b302e89441cf3df3b",
    PANEL / "folds.json": "4a35964d7393731e18e38a186a618020b70b610247a058deaac688c2feba13f4",
}


@dataclass
class Section:
    codes: np.ndarray
    ranks: np.ndarray
    control: np.ndarray
    gross: np.ndarray


def load() -> tuple:
    for path, pin in INPUTS.items():
        if raw.fingerprint(path) != pin:
            raise ValueError("Changed input " + path.name)
    audit, dates, catalog, outer = roll.base.inputs()
    clock, runs = roll.schedule(dates, outer)
    # Only identifiers and training-era orientation; not the shortlist's IC or ordering.
    fixed = (
        pd.read_csv(roll.FIXED, usecols=["factor", "direction"])
        .set_index("factor")
        .direction.sort_index()
    )
    ix = pd.Index(catalog.factor).get_indexer(fixed.index)
    if (
        len(fixed) != 136
        or not fixed.index.is_unique
        or (ix < 0).any()
        or not fixed.isin([-1, 1]).all()
    ):
        raise ValueError("Unexpected feature specification")
    xf = pq.ParquetFile(PANEL / "train_features.parquet")
    yf = pq.ParquetFile(PANEL / "train_outcomes.parquet")
    blocks = []
    moments = []
    for i, d in enumerate(dates):
        codes, ranks = roll.base.read_ranks(d, audit)
        x = xf.read_row_group(
            i, columns=["signal", "code", "total", "float"], use_threads=False
        ).to_pandas()
        if not x.code.is_unique or not x.signal.eq(d).all() or not np.array_equal(codes, x.code):
            raise ValueError("Misaligned signal roster")
        ranks = ranks[:, ix]
        valid = ranks.any(axis=1)
        scaled = fm.matrix(ranks[valid])
        y = yf.read_row_group(
            i, columns=["signal", "exit", "code", "gross_return"], use_threads=False
        ).to_pandas()
        if (
            not y.signal.eq(d).all()
            or not y.exit.eq(clock.exit[i]).all()
            or not y.code.equals(x.code)
        ):
            raise ValueError("Misaligned labels")
        gross = y.gross_return.to_numpy(dtype=float)[valid]
        blocks.append(Section(codes[valid], ranks[valid], stats.controls(x.loc[valid]), gross))
        moments.append(fm.gram(scaled, gross))
    return fixed, clock, runs, blocks, np.array(moments)


def dated_folds(clock: pd.DataFrame, runs: dict) -> list:
    """Unique chronological fits shared by inner and outer evaluations."""
    folds = {}
    for series in runs.values():
        for train, val in series:
            quarter = pd.Period(clock.signal.iloc[val[0]], freq="Q")
            start, stop = str(quarter.start_time.date()), str(quarter.end_time.date())
            allowed = np.flatnonzero((clock.signal >= start) & (clock.exit <= stop))
            if not np.array_equal(val, allowed):
                raise ValueError("Validation labels straddle quarter end")
            if not np.array_equal(train, np.flatnonzero(clock.exit < start)) or max(train) >= min(
                val
            ):
                raise ValueError("Training labels straddle prediction boundary")
            if tuple(val) in folds and not np.array_equal(train, folds[tuple(val)]):
                raise ValueError("Changed fit for same validation period")
            folds[tuple(val)] = train
    return [(folds[test], np.array(test)) for test in sorted(folds)]


def score_model(block: Section, score: np.ndarray) -> tuple:
    # Construct every membership and control rank before matching the available returns.
    w1 = fm.bucket(score, 0, 0.01)
    w5 = fm.bucket(score, 0, 0.05)
    fifths = [fm.bucket(score, i / 5, (i + 1) / 5) for i in range(5)]
    ranks = pd.Series(score).rank().to_numpy()[:, None]
    gross = block.gross
    _, partial, _ = stats.scores(ranks, block.control, gross)
    ic = fm.rank_ic(score, gross)[0]
    if not np.isfinite(ic):
        raise ValueError("Constant outer prediction")
    benchmark = np.nanmean(gross)
    r1, n1 = fm.headroom(w1, gross)
    r5, n5 = fm.headroom(w5, gross)
    groups = [fm.headroom(w, gross)[0] for w in fifths]
    return dict(
        ic=ic,
        partial_ic=partial[0],
        benchmark=benchmark,
        top1=r1 - benchmark,
        top5=r5 - benchmark,
        cover1=n1,
        cover5=n5,
        spread=groups[0] - groups[-1],
        **{f"g{i + 1}": v for i, v in enumerate(groups)},
    ), w5


def collect_weights(
    period: str, selected: dict, fits: dict, fixed: pd.Series, prior: dict, records: list
) -> np.ndarray:
    weights = []
    for model in fm.MODELS:
        key = selected[model]
        _, a, b = key
        w, error = (fixed.to_numpy() / len(fixed), 0.0) if model == "equal" else fits[key]
        if not np.any(abs(w) > EPS):
            raise ValueError("Zero fit")
        cosine = np.nan
        if model in prior:
            u = prior[model]
            cosine = (w @ u) / (np.linalg.norm(w) * np.linalg.norm(u))
        prior[model] = w
        weights.append(w)
        records.append(
            dict(
                period=period,
                model=model,
                a=a,
                b=b,
                active=int((abs(w) > EPS).sum()),
                cosine=cosine,
                kkt=error,
                **dict(zip(fixed.index, w, strict=True)),
            )
        )
    return np.column_stack(weights)


def study(
    fixed: pd.Series, clock: pd.DataFrame, runs: dict, blocks: list, moments: np.ndarray
) -> dict:
    history, prior = {}, {}
    records, daily, grid, choices, splits = [], [], [], [], []
    outer = {
        tuple(test): name for name, (_, test) in zip(roll.PERIODS, runs["replay"], strict=True)
    }
    for train, test in dated_folds(clock, runs):
        q = str(pd.Period(clock.signal.iloc[test[0]], freq="Q"))
        split = dict(
            period=q,
            training_n=len(train),
            last_fit_label=clock.exit.iloc[train].max(),
            test_n=len(test),
            test_start=clock.signal.iloc[test[0]],
            test_exit=clock.exit.iloc[test[-1]],
        )
        splits.append(split)
        selected = None
        if tuple(test) in outer:
            if outer[tuple(test)] != q or any(not np.isin(v, train).all() for _, v in runs[q]):
                raise ValueError("Invalid inner schedule")
            # Lock this outer choice before reading any scores for the upcoming quarter.
            selected, rows = fm.choose(history, runs[q])
            choices.extend(dict(period=q, **row) for row in rows)
        fits = fm.fit_grid(moments[train])
        if selected is not None:
            frozen = collect_weights(q, selected, fits, fixed, prior, records)
        candidates = np.column_stack([w for w, _ in fits.values()])
        results = []
        last = {}
        for i in test:
            section = blocks[i]
            x = fm.matrix(section.ranks)
            if selected is not None:
                predictions = x @ frozen
                for model, s in zip(fm.MODELS, predictions.T, strict=True):
                    row, w5 = score_model(section, s)
                    change = np.nan
                    if (model, i - 4) in last:
                        old_codes, old_weight = last[model, i - 4]
                        _, a, b = np.intersect1d(
                            old_codes, section.codes, assume_unique=True, return_indices=True
                        )
                        change = 1 - np.minimum(old_weight[a], w5[b]).sum()
                    last[model, i] = (section.codes, w5)
                    daily.append(
                        dict(
                            period=q,
                            day_id=i,
                            signal=clock.signal[i],
                            exit=clock.exit[i],
                            model=model,
                            n=len(s),
                            labels=np.isfinite(section.gross).sum(),
                            turnover20=change,
                            **row,
                        )
                    )
            # These results can only enter a later quarter's tuning history.
            results.append(fm.rank_ic(x @ candidates, section.gross))
        history[tuple(test)] = dict(zip(fits, np.mean(results, axis=0), strict=True))
        for key, (w, error) in fits.items():
            model, a, b = key
            grid.append(
                dict(
                    period=q,
                    model=model,
                    a=a,
                    b=b,
                    ic=history[tuple(test)][key],
                    active=int((abs(w) > EPS).sum()),
                    kkt=error,
                )
            )
    selected, rows = fm.choose(history, runs["replay"])
    choices.extend(dict(period="refit", **row) for row in rows)
    collect_weights("refit", selected, fm.fit_grid(moments), fixed, prior, records)
    return {
        key: pd.DataFrame(data)
        for key, data in dict(
            daily=daily, grid=grid, choices=choices, weights=records, splits=splits
        ).items()
    }


def summarize(data: dict, outer: list, n: int) -> dict:
    daily = data["daily"]
    weights = data["weights"]
    val = np.concatenate([v for _, v in outer])
    series = np.zeros((n, len(fm.MODELS)))
    ic = daily.pivot(index="day_id", columns="model", values="ic").loc[val, list(fm.MODELS)]
    series[val] = ic.to_numpy()
    metrics = stats.diagnostics(series, outer)
    metrics.index = pd.Index(fm.MODELS, name="model")
    metrics["positive_days"] = (series[val] > 0).sum(axis=0)
    metrics["std"] = series[val].std(axis=0, ddof=1)
    metrics["worst"] = metrics[["q1", "q2", "q3", "q4"]].min(axis=1)
    for col in ["partial_ic", "top1", "top5", "spread", "g1", "g2", "g3", "g4", "g5", "turnover20"]:
        metrics[col] = daily.groupby("model")[col].mean()
    metrics["mean_cosine"] = weights[weights.period != "refit"].groupby("model").cosine.mean()
    metrics["active_refit"] = weights[weights.period == "refit"].set_index("model").active
    differences = []
    for j, name in enumerate(fm.MODELS):
        for k in range(j):
            paired = stats.diagnostics(series[:, j : j + 1] - series[:, k : k + 1], outer).iloc[0]
            differences.append(
                dict(
                    model=name,
                    vs=fm.MODELS[k],
                    delta_ic=paired.ic,
                    hac_se=paired.hac_se,
                    won=int(paired.positive_quarters),
                    delta_top5=metrics.top5.iloc[j] - metrics.top5.iloc[k],
                )
            )
    paired = pd.DataFrame(differences)
    eq = metrics.loc["equal"]
    metrics["improves"] = (
        (metrics.ic >= eq.ic + 0.005)
        & (metrics.top5 >= eq.top5)
        & (metrics.partial_ic >= eq.partial_ic)
        & (paired.loc[paired.vs == "equal"].set_index("model").won.reindex(metrics.index) >= 3)
    )
    qualified = metrics[metrics.improves]
    leader = "equal"
    if not qualified.empty:
        leader = qualified[qualified.ic >= qualified.ic.max() - 0.002].worst.idxmax()
    metrics["priority"] = metrics.index == leader
    quarterly = daily.groupby(["period", "model"], as_index=False).agg(
        dates=("ic", "size"),
        ic=("ic", "mean"),
        partial_ic=("partial_ic", "mean"),
        top1=("top1", "mean"),
        top5=("top5", "mean"),
        turnover20=("turnover20", "mean"),
    )
    models = weights[["period", "model", "a", "b", "active", "cosine", "kkt"]]
    return dict(
        summary=metrics.reset_index(),
        paired=paired,
        quarterly=quarterly.merge(models, on=["period", "model"], validate="one_to_one"),
    )


def run(out: Path) -> None:
    import sklearn

    if out.exists():
        raise FileExistsError(out)
    start = time.monotonic()
    fixed, clock, runs, blocks, moments = load()
    data = study(fixed, clock, runs, blocks, moments)
    data.update(summarize(data, runs["replay"], len(clock)))
    out.mkdir(parents=True, exist_ok=False)
    for name, frame in data.items():
        frame.to_csv(out / (name + ".csv"), mode="x", index=False, float_format="%.17g")
    audit = dict(
        versions=dict(sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__),
        inputs={str(p.relative_to(raw.ROOT)): v for p, v in INPUTS.items()},
        files={
            str(p.relative_to(raw.ROOT)): raw.fingerprint(p)
            for p in map(
                Path, [__file__, fm.__file__, roll.__file__, roll.base.__file__, stats.__file__]
            )
        },
        days=len(clock),
        scoreable=sum(len(x.gross) for x in blocks),
        labeled=sum(int(np.isfinite(x.gross).sum()) for x in blocks),
        refit_start=clock.signal.min(),
        refit_last_exit=clock.exit.max(),
        outputs={p.name: raw.fingerprint(p) for p in out.glob("*.csv")},
        usage=stage.usage(start),
    )
    with (out / "audit.json").open("x") as f:
        json.dump(audit, f, indent=2)
    print(data["summary"].round(6).to_string(index=False))
    print(audit["usage"])


if __name__ == "__main__":
    sys.addaudithook(stage._no_network)
    run(OUT)
