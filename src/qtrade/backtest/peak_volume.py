"""Compare peak volume and its interaction separately, pairing each review date."""

from __future__ import annotations

import numpy as np

from qtrade.backtest.turnover_alpha import YEARS, _labels, evaluate_scores
from qtrade.backtest.volatility_alpha import FACTORS as LEGACY_TESTS
from qtrade.backtest.volatility_alpha import block_test
from qtrade.strategies.research_peak_volume import ARMS, design, forecasts, peak_ratios, slopes
from qtrade.strategies.research_signal_alpha import cross_section

PAIRS = (("base", "add"), ("base", "interaction"), ("add", "interaction"))


def stage_panel(
    stage: str,
    previous: dict,
    caps: dict,
    calendar: list[str],
    tape: dict,
    market: dict,
    actions: dict,
    terms: dict,
    endings: dict,
    *,
    beta: dict | None = None,
) -> tuple[dict, dict]:
    train = stage == "dev"
    if stage not in ("dev", *YEARS) or train != (beta is None):
        raise ValueError("Require locked training weights for review only")
    if train:
        dates = sorted(d for d in caps if "2021" <= d < "2023" and d != "2022-12-26")
    else:
        dates = sorted(d for d in caps if d[:4] == stage)
    if len(dates) != (48 if train else 23) or dates != sorted(previous):
        raise ValueError("Unexpected historical signal dates")
    plans = {} if train else {k: {} for k in ARMS}
    rows, last_exit = {}, ""
    for d in dates:
        i = calendar.index(d)
        horizon = calendar[i : i + 12]
        if (
            i < 240
            or len(horizon) != 12
            or horizon[1] < last_exit
            or horizon[-1] > ("2022-12-30" if train else stage + "-12-31")
        ):
            raise ValueError("Overlapping or cross-stage label")
        last_exit = horizon[-1]
        days = calendar[max(0, i - 259) : i + 1]
        history = {t: tape[t] for t in days}
        raw, controls, scores = cross_section(days[-241:], history, market, actions, caps[d])
        age = -raw["recency"]
        ratios = peak_ratios(days, age, history, actions)
        x = design(scores["recency"], controls, ratios)
        codes = x.index.tolist()
        targets = {"base": x.P.sort_index().nlargest(20).index.tolist()}
        if beta is not None:
            predicted = forecasts(x, beta)
            for k in ARMS:
                targets[k] = predicted[k].sort_index().nlargest(20).index.tolist()
                plans[k][d] = targets[k]

        # Only now access future labels and the original experiment's evidence.
        y, flags, count = _labels(codes, horizon, tape, terms, endings)
        old = previous[d]
        if (
            codes != old["codes"]
            or horizon[1] != old["entry"]
            or last_exit != old["exit"]
            or raw["recency"].tolist() != old["recency"]["raw"]
            or not np.allclose(scores["recency"], old["recency"]["scores"], rtol=0, atol=1e-10)
            or targets["base"] != old["recency"]["target"]
            or y.tolist() != old["future"]
        ):
            raise ValueError(f"Original signal or labels changed on {d}")
        row = dict(
            codes=codes,
            exit=last_exit,
            entry=horizon[1],
            eligible=len(x),
            missing=int(ratios.isna().sum()),
            ratios=[float(v) if np.isfinite(v) else None for v in ratios],
            features=x.to_numpy().tolist(),
            future=y.tolist(),
            pool=float(y.mean()),
            flags=flags,
            actions=count,
        )
        if train:
            row["beta"] = slopes(x, y)
        else:
            for k in ARMS:
                row[k] = evaluate_scores(predicted[k], y)
                if row[k]["target"] != targets[k]:
                    raise ValueError("Changed selection after labels")
            if abs(row["base"]["ic"] - old["recency"]["ic"]) > 1e-12:
                raise ValueError("Base IC mismatch")
        rows[d] = row
    for schedule in plans.values():
        schedule[calendar[calendar.index(last_exit) - 1]] = []
    return rows, plans


def _summary(rows: list[dict]) -> dict:
    out = dict(
        n=len(rows),
        observations=sum(r["eligible"] for r in rows),
        missing=sum(r["missing"] for r in rows),
        pool=float(np.mean([r["pool"] for r in rows])),
    )
    for k in ARMS:
        out[k] = {
            f: float(np.mean([r[k][f] for r in rows])) for f in ("ic", "top", "lift", "spread")
        }
        out[k]["groups"] = np.mean([r[k]["quintiles"] for r in rows], axis=0).tolist()
    return out


def diagnostics(records: dict) -> dict:
    if len(PAIRS) != len(LEGACY_TESTS):
        raise ValueError("Expected three planned comparisons")
    by_year = [[records[y][d] for d in sorted(records[y])] for y in YEARS]
    annual = {y: _summary(rows) for y, rows in zip(YEARS, by_year, strict=True)}
    pooled = _summary(by_year[0] + by_year[1])
    pairs = {}
    for old, new in PAIRS:
        delta = np.array([[r[new]["ic"] - r[old]["ic"] for r in rows] for rows in by_year])
        test = block_test(delta)
        checks = dict(
            increment=test["passed"],
            positive=all(a[new]["ic"] > 0 for a in annual.values()),
            beats_control=pooled[new]["top"] > pooled[old]["top"],
            beats_pool=pooled[new]["lift"] > 0,
        )
        pairs[new + "_vs_" + old] = dict(
            test=test,
            checks=checks,
            passed=all(checks.values()),
            wins_ic=int((delta > 0).sum()),
            delta_top=pooled[new]["top"] - pooled[old]["top"],
        )
    return dict(
        annual=annual,
        pooled=pooled,
        pairs=pairs,
        add=pairs["add_vs_base"]["passed"],
        interaction=pairs["interaction_vs_base"]["passed"]
        and pairs["interaction_vs_add"]["passed"],
    )


def admitted_plans(stats: dict, plans: dict) -> dict:
    if not stats["add"] and not stats["interaction"]:
        return {}
    names = ARMS if stats["interaction"] else ("base", "add")
    return {year: {k: plans[year][k] for k in names} for year in YEARS}
