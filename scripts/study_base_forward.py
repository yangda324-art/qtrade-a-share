"""Phase 16: paired fixed-base and free paths, with selection sealed before review."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from qtrade.backtest import base_forward as metrics
from qtrade.backtest import development_screen as stats
from qtrade.strategies import research_fixed_models as fm
from qtrade.strategies import research_size_forward as fs
from scripts import build_base_forward_ranks as data
from scripts import study_size_forward as previous

ARMS = dict(zip("ABCDE", [*data.BASES, None], strict=True))
FROZEN = data.OUT / "frozen"


def read_day(day: str, digest: str) -> tuple:
    file = data.RANKS / (day + ".npz")
    if data.raw.fingerprint(file) != digest:
        raise ValueError("Rank archive changed")
    with np.load(file, allow_pickle=False) as f:
        return f["codes"], f["ranks"], f["rows"]


def outcomes(tape, i: int, w, codes: np.ndarray, rows: np.ndarray) -> np.ndarray:
    y = tape.read_row_group(i, use_threads=False).to_pandas(use_threads=False)
    if (
        len(y) != w.rows
        or not np.array_equal(codes, y.code.to_numpy()[rows])
        or not y.code.is_unique
        or not y.signal.eq(w.signal).all()
        or not y.entry.eq(w.entry).all()
        or not y.exit.eq(w.exit).all()
        or not y.gross_return.isna().equals(y.reason.ne(""))
    ):
        raise ValueError("Outcomes do not match signal grid")
    return y.gross_return.to_numpy(float)[rows]


def calendar(clock: pd.DataFrame, folds: list) -> list:
    return [
        dict(
            train_start=clock.signal.iloc[tr[0]],
            train_last_exit=clock.exit.iloc[tr[-1]],
            train=len(tr),
            validation_start=clock.signal.iloc[test[0]],
            validation_last_exit=clock.exit.iloc[test[-1]],
            validation=len(test),
            signals=clock.signal.iloc[test].tolist(),
        )
        for tr, test in folds
    ]


def correlation(
    out: Path, names: list[str], clock: pd.DataFrame, files: dict, start: float
) -> None:
    p = len(names)
    left, right = np.triu_indices(p, 1)
    table = pd.DataFrame(
        dict(left=np.array(names)[left], right=np.array(names)[right], core=(right < 163))
    )
    history = []
    for year, g in clock.groupby(clock.signal.str[:4]):
        cross = np.zeros((3, p, p))
        for d in g.signal:
            _, ranks, _ = read_day(d, files[d])
            corr = metrics.pairwise(ranks)
            good = np.isfinite(corr)
            cross[0] += np.where(good, corr, 0)
            cross[1] += np.where(good, abs(corr), 0)
            cross[2] += good
        history.append(cross)
        save_corr(table, cross[:, left, right], year, len(g))
        print("Correlation", year, data.guard(start), flush=True)
    save_corr(table, np.sum(history, axis=0)[:, left, right], "all", len(clock))
    table.sort_values("abs_all", ascending=False).to_csv(
        out / "correlation.csv", mode="x", index=False
    )


def save_corr(table: pd.DataFrame, values: np.ndarray, period: str, n: int) -> None:
    signed, absolute, counts = values
    denom = np.where(counts >= 0.9 * n, counts, np.nan)
    table["dates_" + period] = counts.astype(int)
    table["rho_" + period] = signed / denom
    table["abs_" + period] = absolute / denom


def training(names: list[str], clock: pd.DataFrame, folds: list, files: dict) -> tuple:
    tape = pq.ParquetFile(data.PANEL / "train_outcomes.parquet")
    known = np.flatnonzero(clock.exit < "2023")
    valid = set(np.concatenate([test for _, test in folds]))
    panels = {}
    checks = []
    grams = []
    for i in known:
        w = clock.iloc[i]
        codes, ranks, rows = read_day(w.signal, files[w.signal])
        x = fm.matrix(ranks)
        if i in folds[0][0]:
            checks.append(((ranks > 0).mean(axis=0) >= 0.95) & (x.std(axis=0) > 0.99))
        y = outcomes(tape, i, w, codes, rows)
        grams.append(fm.gram(x, y))
        if i in valid:
            r = pd.Series(y[np.isfinite(y)]).rank().to_numpy()
            panels[i] = previous.Validation(
                np.ascontiguousarray(x.T), y, np.empty((len(y), 0)), stats.unit(r - r.mean())
            )
    if not np.array_equal(known, np.arange(len(known))) or len(panels) != len(valid):
        raise ValueError("Incomplete historical grid")
    quality = pd.DataFrame(dict(factor=names, quality_rate=np.mean(checks, axis=0)))
    quality["eligible"] = quality.quality_rate >= 0.90
    if not quality.eligible.tail(4).all():
        raise ValueError("Failed base quality")
    grams = np.stack(grams)
    return [grams[t].mean(axis=0) for t, _ in folds], grams.mean(axis=0), panels, quality


def paths(
    names: list[str], eligible: np.ndarray, folds: list, grams: list, panels: dict, start: float
) -> tuple:
    block = np.concatenate([np.full(len(test), i) for i, (_, test) in enumerate(folds)])
    trials = []
    choices = {}
    stages = []
    cached = {}
    for arm, base in ARMS.items():
        ids = []
        baseline = np.zeros(len(block))
        while len(ids) < 8:
            # Different paths can converge. Fit in canonical order to share exact trial scores.
            key = tuple(sorted(ids))
            remaining = np.setdiff1d(eligible, ids)
            if not len(remaining):
                break
            if key not in cached:
                cached[key] = previous.trial_scores(list(key), remaining, grams, folds, panels)
            daily = cached[key]
            forced = not ids and base is not None
            if forced:
                next_id = names.index(base)
            else:
                table = fs.competition(np.array(names)[remaining], daily, baseline, not ids, block)
                trials.append(table.assign(arm=arm, step=len(ids) + 1))
                winner = table.loc[table.winner, "factor"]
                if winner.empty:
                    break
                next_id = names.index(winner.iat[0])
            current = daily[:, int(np.flatnonzero(remaining == next_id)[0])]
            change = current - baseline
            ids.append(next_id)
            stages.append(
                dict(
                    arm=arm,
                    step=len(ids),
                    factor=names[next_id],
                    forced=forced,
                    ic=current.mean(),
                    delta=change.mean(),
                    **{f"q{i + 1}": change[block == i].mean() for i in range(4)},
                )
            )
            baseline = current
            data.guard(start)
        if not ids:
            raise ValueError("No eligible first factor for free path")
        # Check the optimized augmented fits against direct solves, including ties.
        scores = []
        for (_, test), g in zip(folds, grams, strict=True):
            for i in test:
                z = panels[i]
                scores.append(fm.rank_ic(fs.weights(g, ids) @ z.x[ids], z.y)[0])
        np.testing.assert_allclose(scores, baseline, atol=1e-9, rtol=0)
        choices[arm] = ids
        print("Path", arm, [names[i] for i in ids], data.guard(start), flush=True)
    return choices, pd.DataFrame(stages), pd.concat(trials, ignore_index=True)


def freeze(out: Path, names: list[str], clock: pd.DataFrame, files: dict, start: float) -> None:
    folds = metrics.inner_folds(clock)
    grams, final, panels, quality = training(names, clock, folds, files)
    quality.to_csv(out / "quality.csv", index=False, mode="x")
    choices, stages, trials = paths(
        names, np.flatnonzero(quality.eligible), folds, grams, panels, start
    )
    stages.to_csv(out / "paths.csv", mode="x", index=False)
    trials.to_csv(out / "trials.csv", mode="x", index=False)
    models = []
    for arm, ids in choices.items():
        variants = {"full": ids, "base": ids[:1]}
        for j in ids[1:]:
            variants["without_" + names[j]] = [i for i in ids if i != j]
        for kind, columns in variants.items():
            models.append(
                dict(
                    arm=arm,
                    kind=kind,
                    columns=columns,
                    names=[names[k] for k in columns],
                    coef=fs.weights(final, columns).tolist(),
                )
            )
    data.stage._write_new(
        out / "models.json",
        dict(
            models=models,
            plan=data.PINS[data.PLAN],
            folds=calendar(clock, folds),
            penalty=fs.PENALTY,
            last_train_exit=clock.loc[clock.exit < "2023", "exit"].max(),
            ranks=data.raw.fingerprint(data.RANKS / "manifest.json"),
            usage=data.guard(start),
        ),
    )


def compare(frame: pd.DataFrame, control: pd.DataFrame) -> dict:
    change = metrics.paired(frame, control)
    return dict(
        **change,
        passes=bool(
            change["ic_gate"]
            and frame.ic.mean() > 0
            and frame.excess.mean() > 0
            and change["top_diff"] > 0
        ),
    )


def summarize(daily: pd.DataFrame, out: Path) -> None:
    series = {(a, k): s.reset_index(drop=True) for (a, k), s in daily.groupby(["arm", "kind"])}
    summaries = []
    comparisons = []
    ablations = []
    for (arm, kind), s in series.items():
        full = series[arm, "full"]
        if kind.startswith("without_"):
            d = full.ic - s.ic
            ablations.append(
                dict(
                    arm=arm,
                    removed=kind.removeprefix("without_"),
                    loss=d.mean(),
                    quarters_up=int((d.groupby(full.quarter).mean() > 0).sum()),
                    cohorts_up=int((d.groupby(full.cohort).mean() > 0).sum()),
                    excess_loss=full.excess.mean() - s.excess.mean(),
                )
            )
            continue
        sd = s.ic.std()
        summaries.append(
            dict(
                arm=arm,
                kind=kind,
                n=len(s),
                ic=s.ic.mean(),
                icir=s.ic.mean() / sd if sd > 0 else np.nan,
                positive=(s.ic > 0).mean(),
                **s[["top", "excess", "coverage", "g1", "g2", "g3", "g4", "g5"]].mean().to_dict(),
                min_coverage=s.coverage.min(),
                spread=(s.g1 - s.g5).mean(),
                **{f"q{q}": v for q, v in s.groupby("quarter").ic.mean().items()},
                **{f"c{c}": v for c, v in s.groupby("cohort").ic.mean().items()},
            )
        )
        if kind == "full":
            own = compare(full, series[arm, "base"])
            comparisons.append(dict(arm=arm, vs="base", **own))
            if arm != "E":
                free = metrics.paired(full, series["E", "full"])
                comparisons.append(
                    dict(arm=arm, vs="E", **free, passes=own["passes"] and free["ic_gate"])
                )
    pd.DataFrame(summaries).to_csv(out / "summary.csv", mode="x", index=False)
    pd.DataFrame(comparisons).to_csv(out / "comparisons.csv", mode="x", index=False)
    pd.DataFrame(
        ablations, columns=["arm", "removed", "loss", "quarters_up", "cohorts_up", "excess_loss"]
    ).to_csv(out / "ablation.csv", mode="x", index=False)


def review(out: Path, names: list[str], clock: pd.DataFrame, files: dict, start: float) -> None:
    frozen = FROZEN / "models.json"
    record = json.loads(frozen.read_text())
    stamp = json.loads((FROZEN / "manifest.json").read_text())
    if (
        data.raw.fingerprint(frozen) != stamp["outputs"]["models.json"]
        or record["plan"] != data.PINS[data.PLAN]
        or record["penalty"] != fs.PENALTY
        or record["ranks"] != data.raw.fingerprint(data.RANKS / "manifest.json")
        or record["last_train_exit"] != clock.loc[clock.exit < "2023", "exit"].max()
        or record["folds"] != calendar(clock, metrics.inner_folds(clock))
    ):
        raise ValueError("Frozen model changed")
    days = np.flatnonzero(clock.signal >= "2023")
    if len(days) != 44 or clock.exit.iloc[days].max() >= "2024":
        raise ValueError("Review scope")
    tape = pq.ParquetFile(data.PANEL / "train_outcomes.parquet")
    history = []
    for i in days:
        w = clock.iloc[i]
        codes, ranks, rows = read_day(w.signal, files[w.signal])
        x = fm.matrix(ranks)
        y = outcomes(tape, i, w, codes, rows)
        for m in record["models"]:
            if [names[j] for j in m["columns"]] != m["names"]:
                raise ValueError("Wrong review columns")
            score = x[:, m["columns"]] @ np.asarray(m["coef"])
            top, covered = fm.headroom(fm.bucket(score, 0, 0.05), y)
            groups = {}
            if m["kind"] in ("full", "base"):
                groups = {
                    f"g{k + 1}": fm.headroom(fm.bucket(score, k / 5, (k + 1) / 5), y)[0]
                    for k in range(5)
                }
            history.append(
                dict(
                    arm=m["arm"],
                    kind=m["kind"],
                    signal=w.signal,
                    quarter=(int(w.signal[5:7]) - 1) // 3 + 1,
                    cohort=w.cohort,
                    n=len(y),
                    known=np.isfinite(y).sum(),
                    ic=fm.rank_ic(score, y)[0],
                    top=top,
                    excess=top - np.nanmean(y),
                    coverage=covered,
                    **groups,
                )
            )
        data.guard(start)
    daily = pd.DataFrame(history)
    daily.to_csv(out / "daily.csv", mode="x", index=False)
    summarize(daily, out)


def main() -> None:
    data.inputs.offline()
    jobs = {"correlation": correlation, "frozen": freeze, "review": review}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=jobs)
    phase = parser.parse_args().phase
    start = time.monotonic()
    names, clock = data.settings()
    manifest = json.loads((data.RANKS / "manifest.json").read_text())
    if (
        manifest["names"] != names
        or set(clock.signal) != set(manifest["files"])
        or (manifest["sources"] != {str(f): h for f, h in data.PINS.items()})
    ):
        raise ValueError("Wrong archive or plan")
    dest = data.OUT / phase
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=data.OUT) as tmp:
        out = Path(tmp) / phase
        out.mkdir()
        jobs[phase](out, names, clock, manifest["files"], start)
        files = [
            Path(__file__),
            Path(metrics.__file__),
            Path(data.__file__),
            Path(previous.__file__),
            Path(fs.__file__),
            Path(fm.__file__),
            data.PLAN,
            data.RANKS / "manifest.json",
        ]
        if phase == "review":
            files.append(FROZEN / "models.json")
        data.stage._write_new(
            out / "manifest.json",
            dict(
                phase=phase,
                usage=data.guard(start),
                inputs={str(f.relative_to(data.raw.ROOT)): data.raw.fingerprint(f) for f in files},
                outputs={f.name: data.raw.fingerprint(f) for f in out.iterdir()},
            ),
        )
        out.rename(dest)
    print(phase, "complete", data.guard(start), flush=True)


if __name__ == "__main__":
    main()
