"""Phase 15: development-only, paired forward selection with frozen inputs."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from qtrade.strategies import research_size_forward as fs
from scripts import study_fixed_models as dev
from scripts.study_fixed_models import fm, raw, roll, stage, stats

NAME = "ashare_size_forward_v1"
PLAN = raw.ROOT / "research" / NAME / "PLAN.md"
PIN = "e71f9158eeb728ca9c9251f81250494c5e1519a3d7682f4c63af8f52e3a9c9c7"
OUT = dev.OUT.parent / NAME


@dataclass
class Validation:
    x: np.ndarray
    y: np.ndarray
    board: np.ndarray
    target: np.ndarray


def check_memory(start: float) -> None:
    if stage.usage(start)["peak_rss_mib"] > 3650:
        raise MemoryError("Approaching 4 GiB budget")


def prepare(out: Path, start: float) -> tuple:
    if raw.fingerprint(PLAN) != PIN:
        raise ValueError("Protocol changed")
    for file, pin in dev.INPUTS.items():
        if file.parent in (dev.PANEL, dev.RANKS) and raw.fingerprint(file) != pin:
            raise ValueError("Modified local development input")
    audit, dates, catalog, folds = roll.base.inputs()
    clock, _ = roll.schedule(dates, folds)
    if (
        len(catalog) != 677
        or not catalog.factor.is_unique
        or dates[0] < "2022"
        or clock.exit.max() >= "2024"
        or not (clock.exit > clock.signal).all()
    ):
        raise ValueError("Invalid development panel")
    extras = pd.DataFrame(
        dict(
            factor=fs.SIZE,
            source="Size",
            batch="extension",
            formula_or_id=["-rank(total)", "-rank(float)"],
            implementation="research_size_forward.size_ranks",
        )
    )
    catalog = pd.concat([catalog, extras], ignore_index=True)
    n = len(catalog)
    xfile = pq.ParquetFile(dev.PANEL / "train_features.parquet")
    yfile = pq.ParquetFile(dev.PANEL / "train_outcomes.parquet")
    combined = np.zeros((n + 1, n + 1))
    sim = np.zeros((n, n))
    quality = []
    coverage = []
    grams = []
    records = []
    panels = {}
    size_path = out / "size"
    size_path.mkdir()
    valid_days = set(np.concatenate([v for _, v in folds]))
    for i, day in enumerate(dates):
        codes, ranks = roll.base.read_ranks(day, audit)
        x = xfile.read_row_group(
            i, columns=["code", "signal", "total", "float"], use_threads=False
        ).to_pandas()
        if (
            ranks.shape != (len(codes), 677)
            or not x.code.is_unique
            or not np.array_equal(codes, x.code)
            or not x.signal.eq(day).all()
        ):
            raise ValueError("Feature misalignment")
        keep = ranks.any(axis=1)
        size = fs.size_ranks(x.loc[keep, ["total", "float"]].to_numpy())
        name = size_path / (day + ".npz")
        with name.open("xb") as stream:
            np.savez_compressed(stream, codes=codes[keep], rows=np.flatnonzero(keep), ranks=size)
        # Removing all-missing original rows does not change any nonmissing rank.
        norm, cov = stats.exposures(np.column_stack((ranks[keep], size)))
        coverage.append(cov)
        if i in folds[0][0]:
            corr = norm.T @ norm
            sim += np.abs(corr) / len(folds[0][0])
            quality.append((cov >= 0.95) & (corr.diagonal() > 0.99))
        norm *= np.sqrt(len(norm))
        y = yfile.read_row_group(
            i,
            columns=["signal", "code", "entry", "exit", "gross_return", "reason"],
            use_threads=False,
        ).to_pandas()
        if not (
            y.code.equals(x.code)
            and y.signal.eq(day).all()
            and y.exit.eq(clock.exit.iloc[i]).all()
            and (y.entry > day).all()
            and (y.entry < y.exit).all()
        ):
            raise ValueError("Outcome misalignment")
        gross = y.gross_return.to_numpy(float)[keep]
        ok = np.isfinite(gross)
        combined += fm.gram(norm, gross)
        if i + 1 in {len(t) for t, _ in folds}:
            grams.append(combined / (i + 1))
        if i in valid_days:
            board = pd.get_dummies(x.loc[keep, "code"].str[:5], dtype=float).to_numpy()
            yr = pd.Series(gross[ok]).rank().to_numpy()
            panels[i] = Validation(
                np.ascontiguousarray(norm.T), gross, board, stats.unit(yr - yr.mean())
            )
        records.append(
            dict(
                signal=day,
                exit=clock.exit.iloc[i],
                n_input=len(keep),
                n=len(norm),
                labeled=int(ok.sum()),
                delisted=int((y.loc[keep, "reason"] == "delisted").sum()),
                original=audit["files"][day],
                extension=raw.fingerprint(name),
            )
        )
        if (i + 1) % 20 == 0:
            print("Prepared", i + 1, stage.usage(start), flush=True)
        check_memory(start)
    if len(grams) != 4 or len(panels) != 31:
        raise ValueError("Missing fold")
    table = pd.DataFrame(records)
    table.to_csv(out / "dates.csv", index=False, mode="x")
    sim = np.clip(sim, 0, 1)
    np.fill_diagonal(sim, 1)
    valid = np.mean(quality, axis=0)
    group, left, right = stats.groups(sim, valid >= 0.90)
    names = catalog.factor.to_numpy()
    pairs = pd.DataFrame(
        dict(
            left=names[left],
            right=names[right],
            similarity=sim[left, right],
            same_group=group[left] == group[right],
            equal_or_inverse=sim[left, right] >= 1 - 1e-12,
        )
    )
    pairs.to_csv(out / "pairs.csv", index=False, mode="x")
    catalog["quality_rate"] = valid
    catalog["quality"] = group > 0
    catalog["group"] = group
    catalog["repeated_id"] = catalog.duplicated(["source", "formula_or_id"], keep=False)
    catalog["coverage_train"] = np.mean(coverage[: len(folds[0][0])], axis=0)
    catalog["coverage_valid"] = np.mean(np.array(coverage)[list(panels)], axis=0)
    print("Quality", int((group > 0).sum()), "groups", group.max(), "pairs", len(pairs), flush=True)
    return catalog, folds, grams, combined / len(records), panels, clock, sim


def individual(
    out: Path, catalog: pd.DataFrame, folds: list, grams: list, panels: dict
) -> np.ndarray:
    n = len(catalog)
    raw_ic = np.zeros((93, n))
    learned = raw_ic.copy()
    signs = []
    for (_, val), g in zip(folds, grams, strict=True):
        sign = np.sign(g[:-1, -1])
        signs.append(sign)
        for day in val:
            p = panels[day]
            rank = pd.DataFrame(p.x[:, np.isfinite(p.y)].T).rank().to_numpy()
            raw_ic[day] = p.target @ stats.unit(rank - rank.mean(axis=0))
            learned[day] = raw_ic[day] * sign
    table = catalog.copy()
    table["research_sign"] = np.where(table.factor.isin(fs.WATCH[3:]), -1, 1)
    directed = raw_ic * table.research_sign.to_numpy()
    for key, ic in (("raw", raw_ic), ("hypothesis", directed), ("learned", learned)):
        diag = stats.diagnostics(ic, folds)
        diag["rank"] = (
            diag.ic.round(12)
            .where(table.quality)
            .rank(method="min", ascending=False)
            .astype("Int64")
        )
        table = pd.concat([table, diag.add_prefix(key + "_")], axis=1)
    for i, s in enumerate(signs, 1):
        table[f"direction_q{i}"] = s.astype(int)
    eligible = table.quality.to_numpy()
    valid = raw_ic[:, eligible]
    # Simultaneously include the negative orientation to test both tails.
    p = stats.adjusted_p(np.column_stack((valid, -valid)), folds)
    table.loc[eligible, "abs_maxT_p"] = p.reshape(2, -1).min(axis=0)
    table.sort_values(["learned_rank", "factor"]).to_csv(out / "ranking.csv", mode="x", index=False)
    return learned[list(panels)]


def trial_scores(
    chosen: list[int], choices: np.ndarray, grams: list, folds: list, panels: dict
) -> np.ndarray:
    daily = []
    for g, (_, val) in zip(grams, folds, strict=True):
        a, b = fs.additions(g, chosen, choices)
        for day in val:
            p = panels[day]
            known = np.isfinite(p.y)
            x = p.x[chosen]
            parts = []
            for j in range(0, len(choices), 128):
                chunk = slice(j, j + 128)
                scores = p.x[choices[chunk]] * b[chunk, None] + a[:, chunk].T @ x
                parts.append(fs.rank_correlations(np.ascontiguousarray(scores[:, known]), p.target))
            daily.append(np.concatenate(parts))
    return np.stack(daily)


def path(
    arm: str,
    out: Path,
    catalog: pd.DataFrame,
    folds: list,
    grams: list,
    panels: dict,
    initial: np.ndarray,
    start: float,
) -> tuple:
    names = catalog.factor.to_numpy()
    candidates = np.flatnonzero(
        catalog.quality.to_numpy() & (np.arange(len(names)) < (677 if arm == "A" else 679))
    )
    chosen = []
    rounds = []
    baseline = np.zeros(31)
    quarters = np.concatenate([np.full(len(v), i) for i, (_, v) in enumerate(folds)])
    for k in range(1, 21):
        if not len(candidates):
            break
        if chosen:
            ic = trial_scores(chosen, candidates, grams, folds, panels)
        else:
            ic = initial[:, candidates]
        table = fs.competition(names[candidates], ic, baseline, k == 1, quarters)
        winner = table[table.winner]
        table.insert(0, "round", k)
        table.insert(0, "arm", arm)
        table["pool"] = len(candidates)
        rounds.append(table)
        check_memory(start)
        if winner.empty:
            print(arm, k, "stop", table.delta.max(), stage.usage(start), flush=True)
            break
        code = winner.factor.iloc[0]
        j = int(np.flatnonzero(names[candidates] == code)[0])
        chosen.append(int(candidates[j]))
        baseline = ic[:, j]
        candidates = np.delete(candidates, j)
        print(arm, k, code, round(baseline.mean(), 6), stage.usage(start), flush=True)
    if not chosen:
        raise ValueError("No stable initial feature")
    log = pd.concat(rounds, ignore_index=True)
    log.to_csv(out / (arm + "_rounds.csv"), index=False, mode="x")
    return chosen, baseline, log


def evaluate(
    ids: list[int], folds: list, grams: list, panels: dict, clock: pd.DataFrame
) -> pd.DataFrame:
    rows = []
    for q, ((_, val), g) in enumerate(zip(folds, grams, strict=True), 1):
        w = fs.weights(g, ids)
        for day in val:
            p = panels[day]
            score = w @ p.x[ids]
            rank = pd.Series(score).rank().to_numpy()[:, None]
            board = stats.scores(rank, p.board, p.y)[1][0]
            style = stats.scores(rank, np.column_stack([p.board, p.x[-2:].T]), p.y)[1][0]
            top, covered = fm.headroom(fm.bucket(score, 0, 0.05), p.y)
            groups = [fm.headroom(fm.bucket(score, i / 5, (i + 1) / 5), p.y)[0] for i in range(5)]
            rows.append(
                dict(
                    day=day,
                    signal=clock.signal.iloc[day],
                    quarter=q,
                    ic=fm.rank_ic(score, p.y)[0],
                    board=board,
                    style=style,
                    top5=top,
                    coverage=covered,
                    excess=top - np.nanmean(p.y),
                    spread=groups[0] - groups[-1],
                    **{f"g{i + 1}": v for i, v in enumerate(groups)},
                )
            )
    return pd.DataFrame(rows)


def diagnostic(
    names: np.ndarray, folds: list, grams: list, panels: dict, arms: dict
) -> pd.DataFrame:
    cache = {(): np.zeros(31)}

    def series(ids: list[int]) -> np.ndarray:
        key = tuple(sorted(ids))
        if key not in cache:
            vals = []
            for (_, val), g in zip(folds, grams, strict=True):
                w = fs.weights(g, ids)
                for i in val:
                    p = panels[i]
                    score = w @ p.x[ids]
                    vals.append(fm.rank_ic(score, p.y)[0] if np.ptp(score) > 0 else 0.0)
            cache[key] = np.array(vals)
        return cache[key]

    rows = []
    total, listed, ami = [int(np.flatnonzero(names == c)[0]) for c in fs.WATCH[:3]]
    for name, group in {
        "single": [],
        "total": [total],
        "float": [listed],
        "both": [total, listed],
        "amihud": [ami],
        **arms,
    }.items():
        for k in (total, listed, ami):
            base = [i for i in group if i != k]
            if name not in arms and k in group:
                continue
            orig = series(base)
            combo = series([*base, k])
            change = combo - orig
            quarterly = [
                part.mean() for part in np.split(change, np.cumsum([len(v) for _, v in folds])[:-1])
            ]
            rows.append(
                dict(
                    condition=name,
                    added=names[k],
                    in_selection=k in group,
                    baseline=orig.mean(),
                    ic=combo.mean(),
                    delta=change.mean(),
                    improved=sum(x > 0 for x in quarterly),
                    **{f"delta_q{i + 1}": x for i, x in enumerate(quarterly)},
                )
            )
    return pd.DataFrame(rows)


def study(out: Path) -> None:
    start = time.monotonic()
    catalog, folds, grams, full, panels, clock, sim = prepare(out, start)
    names = catalog.factor.to_numpy()
    ix = pd.Index(names).get_indexer(fs.WATCH)
    if (ix < 0).any():
        raise ValueError("Missing focus factor")
    pd.DataFrame(sim[np.ix_(ix, ix)], index=fs.WATCH, columns=fs.WATCH).to_csv(
        out / "focus_similarity.csv", mode="x"
    )
    initial = individual(out, catalog, folds, grams, panels)
    arms = {}
    daily = []
    summary = []
    coefficients = []
    for arm in ("A", "B"):
        chosen, ic, log = path(arm, out, catalog, folds, grams, panels, initial, start)
        arms[arm] = chosen
        frame = evaluate(chosen, folds, grams, panels, clock)
        np.testing.assert_allclose(frame.ic.to_numpy(), ic, atol=1e-10, rtol=0)
        daily.append(frame.assign(arm=arm))
        values = np.zeros((93, 1))
        values[frame.day.to_numpy(), 0] = ic
        diag = stats.diagnostics(values, folds).iloc[0].to_dict()
        groups = frame[["g1", "g2", "g3", "g4", "g5"]].mean().to_numpy()
        summary.append(
            dict(
                arm=arm,
                count=len(chosen),
                rounds=int(log["round"].max()),
                positive=(ic > 0).mean(),
                descending=bool((np.diff(groups) <= 0).all()),
                **diag,
                **frame.drop(columns=["day", "signal", "quarter", "ic"]).mean().to_dict(),
            )
        )
        coefficients.append(
            pd.DataFrame(
                dict(
                    arm=arm,
                    position=np.arange(len(chosen)) + 1,
                    factor=names[chosen],
                    column=chosen,
                    weight=fs.weights(full, chosen),
                    **{f"w_q{i + 1}": fs.weights(g, chosen) for i, g in enumerate(grams)},
                )
            )
        )
    pd.concat(daily).to_csv(out / "daily.csv", index=False, mode="x")
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False, mode="x")
    pd.concat(coefficients).to_csv(out / "weights.csv", index=False, mode="x", float_format="%.17g")
    diagnostic(names, folds, grams, panels, arms).to_csv(
        out / "increment.csv", index=False, mode="x"
    )
    meta = dict(
        plan=PIN,
        selection={k: names[v].tolist() for k, v in arms.items()},
        usage=stage.usage(start),
        files={p.name: raw.fingerprint(p) for p in out.glob("*.csv")},
        inputs={p.name: pin for p, pin in dev.INPUTS.items() if p.parent in (dev.PANEL, dev.RANKS)},
        source={
            p.name: raw.fingerprint(p)
            for p in map(Path, [__file__, fs.__file__, fm.__file__, stats.__file__, roll.__file__])
        },
    )
    with (out / "lock.json").open("x") as file:
        json.dump(meta, file, indent=2, allow_nan=False)
    print("Frozen", meta["selection"], meta["usage"], flush=True)


if __name__ == "__main__":
    sys.addaudithook(stage._no_network)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    if any(
        os.getenv(key) != "1"
        for key in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "BLIS_NUM_THREADS",
        )
    ):
        raise RuntimeError("Require single-threaded numeric libraries")
    if OUT.exists():
        raise FileExistsError(OUT)
    with tempfile.TemporaryDirectory(dir=OUT.parent, prefix=NAME + "_") as tmp:
        path_out = Path(tmp) / "study"
        path_out.mkdir()
        study(path_out)
        path_out.rename(OUT)
