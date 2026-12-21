"""One training-only factor choice and a fixed, paired risk overlay."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from qtrade.backtest.low_vol_robustness import paired_blocks
from qtrade.backtest.turnover_alpha import YEARS, _labels, evaluate_scores, paired_interval
from qtrade.strategies.research_return_risk import ARMS, CANDIDATES, signals, targets
from qtrade.strategies.research_volatility import remove_controls


def partial_ic(
    k: str,
    scores: pd.DataFrame,
    ranks: pd.DataFrame,
    future: pd.Series,
) -> float:
    y = remove_controls(future.loc[ranks.index].rank(), ranks.drop(columns=k))
    return float(scores[k].corr(y))


def select(training: dict) -> dict:
    if len(training) != 48 or any(
        not "2021-01-01" <= d < r["exit"] <= "2022-12-30" for d, r in training.items()
    ):
        raise ValueError("Expected 48 purged development dates only")
    means = {k: float(np.mean([r[k]["partial"] for r in training.values()])) for k in CANDIDATES}
    if not np.isfinite(list(means.values())).all():
        raise ValueError("Incomplete training correlations")
    return dict(winner=max(CANDIDATES, key=means.get), means=means)


def stage_panel(
    stage: str,
    caps: dict,
    calendar: list[str],
    tape: dict,
    terms: dict,
    actions: dict,
    endings: dict,
    market: dict,
    *,
    winner: str | None = None,
    reference: dict | None = None,
) -> tuple[dict, dict]:
    dev = stage == "dev"
    if dev:
        if winner is not None or reference is not None:
            raise ValueError("Training cannot use validation results")
        dates = sorted(d for d in caps if "2021" <= d < "2023" and d != "2022-12-26")
        names = CANDIDATES
    else:
        if stage not in YEARS or winner not in CANDIDATES or not reference:
            raise ValueError("Missing locked selection")
        dates = sorted(d for d in caps if d[:4] == stage)
        names = (winner,)
    if len(dates) != (48 if dev else 23):
        raise ValueError("Incomplete stage")
    plans = {} if dev else {arm: {} for arm in ARMS}
    rows = {}
    last_exit = ""
    for d in dates:
        i = calendar.index(d)
        window = calendar[i : i + 12]
        if (
            i < 240
            or len(window) != 12
            or window[1] < last_exit
            or window[-1] > ("2022-12-30" if dev else stage + "-12-31")
        ):
            raise ValueError("Incomplete or overlapping labels")
        days = calendar[i - 60 : i + 1]
        scores, ranks, risk = signals(
            days, {t: tape[t] for t in days}, market, actions, caps[d], names
        )
        row = dict(eligible=len(scores), entry=window[1], exit=window[-1])
        if not dev:
            if risk.nlargest(20).index.tolist() != reference[d]:
                raise ValueError("Different historical risk ranks")
            fixed = targets(scores[winner], risk)
            for arm in ARMS:
                plans[arm][d] = fixed[arm]
            row["replacements"] = len(set(fixed["base"]) - set(fixed["screened"]))
        future, flags, count = _labels(scores.index.tolist(), window, tape, terms, endings)
        row.update(flags=flags, actions=count)
        for k in names:
            row[k] = evaluate_scores(scores[k], future)
            row[k]["partial"] = partial_ic(k, scores, ranks, future)
        if not dev:
            if row[winner]["target"] != fixed["base"]:
                raise ValueError("Target drift after evaluation")
            row["screened_lift"] = float(future.loc[fixed["screened"]].mean() - future.mean())
        rows[d] = row
        last_exit = window[-1]
    if not dev:
        final = calendar[calendar.index(last_exit) - 1]
        if set(reference) != {*dates, final} or reference[final]:
            raise ValueError("Changed liquidation date")
        for arm in ARMS:
            plans[arm][final] = []
    return rows, plans


def diagnostics(records: dict) -> dict:
    chosen = select(records["dev"])
    winner = chosen["winner"]
    summary = {}
    for stage, dates in records.items():
        rows = list(dates.values())
        info = dict(
            periods=len(rows),
            observations=sum(r["eligible"] for r in rows),
            flags=dict(sum((Counter(r["flags"]) for r in rows), Counter())),
        )
        for k in CANDIDATES if stage == "dev" else (winner,):
            info[k] = {
                f: float(np.mean([r[k][f] for r in rows]))
                for f in ("ic", "partial", "spread", "lift")
            }
            info[k]["groups"] = np.mean([r[k]["quintiles"] for r in rows], axis=0).tolist()
        if stage != "dev":
            for f in ("replacements", "screened_lift"):
                info[f] = float(np.mean([r[f] for r in rows]))
        summary[stage] = info
    inference = paired_interval(
        *[[row[winner]["partial"] for row in records[y].values()] for y in YEARS]
    )
    passed = (
        chosen["means"][winner] > 0
        and inference["mean"] >= 0.005
        and inference["ci95"][0] > 0
        and all(min(summary[y][winner]["partial"], summary[y][winner]["ic"]) > 0 for y in YEARS)
    )
    return dict(**chosen, stages=summary, interval=inference, predictive=passed)


def compare(stats: dict, accounts: dict, paths: dict) -> dict:
    years, pairs = {}, {}
    for y in YEARS:
        annual = accounts[y]
        if any("invalid" in annual[k] or not annual[k]["reverse_matched"] for k in ARMS):
            years[y] = dict(passed=False, settled=False)
            continue
        detail = {}
        for arm in ARMS:
            track = paths[y][arm]
            net = float(np.prod([1 + r["strategy"] for r in track]) - 1)
            bench = float(np.prod([1 + r["benchmark"] for r in track]) - 1)
            if not np.isclose(net, annual[arm]["return"], atol=1e-10, rtol=0):
                raise ValueError("Changed ledger returns")
            detail[arm] = dict(benchmark=bench, excess=net - bench)
        base, screened = (annual[k] for k in ARMS)
        delta = screened["return"] - base["return"]
        dd = screened["drawdown"] - base["drawdown"]
        lift = detail["screened"]["excess"] - detail["base"]["excess"]
        years[y] = dict(
            **detail,
            settled=True,
            net_delta=delta,
            drawdown_delta=dd,
            excess_delta=lift,
            passed=screened["return"] > 0 and delta > 0 and dd < 0 and lift > 0,
        )
        pairs[y] = []
        for a, b in zip(paths[y]["base"], paths[y]["screened"], strict=True):
            if a["date"] != b["date"]:
                raise ValueError("Unpaired trading days")
            pairs[y].append(dict(strategy=b["strategy"], benchmark=a["strategy"]))
    return dict(
        years=years,
        interval=paired_blocks(pairs) if len(pairs) == 2 else None,
        beats_pool={
            k: all(r["settled"] and r[k]["excess"] > 0 for r in years.values()) for k in ARMS
        },
        adopt=stats["predictive"] and all(r["passed"] for r in years.values()),
    )
