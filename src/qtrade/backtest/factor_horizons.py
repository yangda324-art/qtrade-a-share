"""Paired forecast horizons for the fixed price-delay and cost-overhang panels."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pandas as pd

from qtrade.backtest.monthly_selection import economic_label
from qtrade.backtest.turnover_alpha import YEARS, evaluate_scores
from qtrade.strategies.research_cost_overhang import independent
from qtrade.strategies.research_volatility import remove_controls

HORIZONS = (10, 20, 40, 60)
PRIMARY = {"d1": 60, "cgo": 20}
STAGES = ("dev", *YEARS)


def windows(calendar: list[str], dates: list[str], stage: str) -> dict[str, list[str]]:
    """Return t through t+61, with five more sessions available inside the split."""
    start, stop = ("2021", "2023") if stage == "dev" else (stage, str(int(stage) + 1))
    if stage not in STAGES or calendar != sorted(set(calendar)) or calendar[-1] > "2024-12-31":
        raise ValueError("Invalid calendar")
    index = {d: i for i, d in enumerate(calendar) if start <= d < stop}
    if any(d not in index for d in dates) or any(
        index[b] - index[a] != 10 for a, b in pairwise(dates)
    ):
        raise ValueError("Invalid signal cadence")
    result = {
        d: calendar[index[d] : index[d] + 62] for d in dates if index[d] + 66 <= max(index.values())
    }
    if len(result) < 6:
        raise ValueError("Too few matched dates")
    return result


@dataclass
class Panel:
    controls: pd.DataFrame
    score: pd.Series
    target: list[str]


def panels(
    row: dict, frame: pd.DataFrame, universe: list[str], target: list[str]
) -> dict[str, Panel]:
    """Replicate the old rankings; for mutual controls exchange D1 and CGO on the same pool."""
    x = pd.DataFrame(row["controls"], index=row["codes"])
    delay = pd.Series(row["d1"], index=x.index)
    d1 = remove_controls(delay.rank(), x)
    raw, controls, cgo = independent(frame, row)
    if (
        x.shape[1] != 21
        or not np.allclose(d1, row["score"], rtol=0, atol=1e-8)
        or raw.index.tolist() != universe
    ):
        raise ValueError("Frozen universe or score drift")
    joint = controls.drop(columns="delay").assign(cgo=raw.rank())
    mutual = remove_controls(delay.loc[raw.index].rank(), joint)
    for score, names in ((d1, row["target"]), (cgo, target)):
        if score.sort_index().nlargest(20).index.tolist() != names:
            raise ValueError("Frozen selection drift")
    return {
        "d1": Panel(x, d1, row["target"]),
        "cgo": Panel(controls, cgo, target),
        "mutual": Panel(joint, mutual, []),
    }


def lock(
    prior: dict, costs: dict, selection: dict, caps: dict, calendar: list[str]
) -> tuple[dict, dict]:
    samples, manifest = {}, {}
    for stage in STAGES:
        days = windows(calendar, sorted(prior[stage]), stage)
        samples[stage], manifest[stage] = {}, {}
        for j, (d, path) in enumerate(days.items()):
            row = prior[stage][d]
            if sorted(caps[d]) != row["codes"]:
                raise ValueError("Unexpected eligible stocks")
            group = panels(
                row,
                pd.DataFrame(**costs[stage][d]),
                selection["universe"][d],
                selection["targets"][stage][d],
            )
            samples[stage][d] = (path, group)
            manifest[stage][d] = dict(
                entry=path[1],
                exits={str(h): path[h + 1] for h in HORIZONS},
                nonoverlap=[h for h in HORIZONS if j % (h // 10) == 0],
                factors={
                    k: dict(
                        codes=group[k].score.index.tolist(),
                        target=group[k].target,
                        score=group[k].score.tolist(),
                    )
                    for k in PRIMARY
                },
            )
        for h in HORIZONS:
            take = list(days.values())[:: h // 10]
            if any(a[h + 1] > b[1] for a, b in pairwise(take)):
                raise ValueError("Overlapping check windows")
    return samples, manifest


def _partial(panel: Panel, y: pd.Series) -> float:
    ranked = y.loc[panel.score.index].rank()
    return float(panel.score.corr(remove_controls(ranked, panel.controls)))


def measure(group: dict[str, Panel], future: dict[int, pd.Series]) -> dict:
    stats = {}
    for k in PRIMARY:
        p = group[k]
        if any(y.loc[p.score.index].isna().any() for y in future.values()):
            stats[k] = None
            continue
        stats[k] = {}
        for h in HORIZONS:
            y = future[h].loc[p.score.index]
            metrics = evaluate_scores(p.score, y)
            if metrics.pop("target") != p.target:
                raise ValueError("Changed top 20")
            partial = _partial(p, y)
            mutual = _partial(group["mutual"], y) if k == "d1" else partial
            if not np.isfinite([partial, mutual, metrics["ic"], metrics["lift"]]).all():
                raise ValueError("Undefined horizon result")
            stats[k][str(h)] = dict(**metrics, partial=partial, mutual=mutual)
    return stats


def evaluate(
    samples: dict, labels: dict, tape: dict, events: list, endings: dict
) -> tuple[dict, dict]:
    terms = defaultdict(list)
    for e in events:
        terms[e["code"]].append(e)
    periods, unknown = {}, []
    flags, rights = defaultdict(Counter), Counter()
    for stage, rows in samples.items():
        periods[stage] = {}
        for d, (path, group) in rows.items():
            codes = group["d1"].score.index.tolist()
            ref = labels[stage][d]
            if ref["codes"] != codes or (ref["entry"], ref["exit"]) != (path[1], path[11]):
                raise ValueError("Changed 10-day reference")
            future = {h: [] for h in HORIZONS}
            for c in codes:
                history = {day: tape[day][c] for day in path if c in tape[day]}
                for h in HORIZONS:
                    mark = economic_label(
                        c,
                        d,
                        path[1],
                        path[h + 1],
                        path[1 : h + 2],
                        history,
                        terms[c],
                        endings.get(c),
                    )
                    if mark["return"] is None:
                        unknown.append(dict(signal=d, code=c, horizon=h, reason=mark["reason"]))
                    flags[str(h)].update(mark["execution_flags"])
                    rights[str(h)] += len(mark["actions"])
                    future[h].append(mark["return"])
            if not np.allclose(
                np.asarray(future[10], dtype=float),
                np.asarray(ref["future"], dtype=float),
                atol=1e-12,
                rtol=0,
                equal_nan=True,
            ):
                raise ValueError("Changed 10-day returns")
            vectors = {h: pd.Series(v, index=codes, dtype=float) for h, v in future.items()}
            periods[stage][d] = dict(
                future={str(h): v for h, v in future.items()}, metrics=measure(group, vectors)
            )
    return periods, dict(unknown=unknown, execution_flags=flags, actions=rights)


def paired_intervals(pairs: dict[str, np.ndarray], h: int) -> dict:
    """Resample whole paired [primary, 10d] dates in blocks, never stocks or years."""
    rng = np.random.default_rng(20261217)
    block = max(3, h // 10)
    draws = np.zeros((10000, 2))
    for year in YEARS:
        values = pairs[year]
        n = len(values)
        if values.shape != (n, 2) or n < block or not np.isfinite(values).all():
            raise ValueError("Incomplete date pairs")
        start = rng.integers(n, size=(len(draws), (n + block - 1) // block))
        idx = (start[:, :, None] + np.arange(block)).reshape(len(draws), -1)[:, :n] % n
        draws += values[idx].mean(axis=1) / len(YEARS)
    draws[:, 1] = draws[:, 0] - draws[:, 1]
    ci = np.quantile(draws, [0.00625, 0.99375], axis=0)
    return dict(block=block, partial=ci[:, 0].tolist(), delta=ci[:, 1].tolist())


def summarize(periods: dict, factor: str) -> dict:
    primary = PRIMARY[factor]
    rows, pairs, missing = {}, {}, []
    for stage in STAGES:
        dates = sorted(periods[stage])
        stats = [periods[stage][d]["metrics"][factor] for d in dates]
        missing.extend(d for d, r in zip(dates, stats, strict=True) if r is None)
        rows[stage] = {}
        selected = [r for r in stats if r is not None]
        for h in HORIZONS:
            sparse = [r for r in stats[:: h // 10] if r is not None]
            if not sparse:
                return dict(
                    primary=primary, passed=False, missing=missing, reason="insufficient_dates"
                )
            key = str(h)

            def pair(r: dict, key: str = key) -> list[float]:
                return [r[key]["partial"], r["10"]["partial"]]

            matrix = np.array([pair(r) for r in selected])
            if h == primary and stage in YEARS:
                pairs[stage] = matrix
            main, ref = np.mean([pair(r) for r in sparse], axis=0)
            means = {
                k: float(np.mean([r[key][k] for r in selected]))
                for k in ("partial", "mutual", "ic", "top", "lift", "spread")
            }
            rows[stage][key] = dict(
                **means,
                n=len(matrix),
                sparse_n=len(sparse),
                delta=float(np.mean(matrix[:, 0] - matrix[:, 1])),
                sparse_partial=float(main),
                sparse_delta=float(main - ref),
            )
    if missing:
        return dict(
            primary=primary, passed=False, missing=missing, stages=rows, reason="unknown_labels"
        )
    both = {}
    for h in map(str, HORIZONS):
        both[h] = {
            k: float(np.mean([rows[y][h][k] for y in YEARS]))
            for k in rows[YEARS[0]][h]
            if k not in ("n", "sparse_n")
        }
    ci = paired_intervals(pairs, primary)
    key = str(primary)
    pooled = both[key]
    checks = {"dev": rows["dev"][key]["partial"] > 0}
    for year in YEARS:
        for field in ("partial", "delta", "ic"):
            checks[f"{year}_{field}"] = rows[year][key][field] > 0
    for field in ("partial", "delta"):
        checks[field + "_floor"] = pooled[field] >= 0.005
        checks[field + "_interval"] = ci[field][0] > 0
    for field in ("mutual", "lift", "sparse_partial", "sparse_delta"):
        checks[field] = pooled[field] > 0
    return dict(
        primary=primary,
        stages=rows,
        pooled=both,
        intervals=ci,
        checks=checks,
        passed=all(checks.values()),
    )
