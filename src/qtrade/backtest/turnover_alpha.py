"""Paired date-level tests of a pre-specified turnover/return interaction."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from qtrade.backtest.monthly_selection import economic_label, rank_ic
from qtrade.backtest.swing_study import interval, verify
from qtrade.strategies.research_turnover import (
    MODELS,
    characteristics,
    design,
    forecast,
    slopes,
    training_weights,
)

YEARS = ("2023", "2024")


def _groups(values: pd.Series, n: int) -> list:
    # Sort codes first so tied signals do not depend on file ordering.
    ordered = values.sort_index().sort_values(kind="stable").index.to_numpy()
    return np.array_split(ordered, n)


def return_spreads(raw: pd.DataFrame, future: pd.Series) -> dict:
    result = {}
    for label, codes in zip(("low", "mid", "high"), _groups(raw["T"], 3), strict=True):
        losers, _, winners = _groups(raw.loc[codes, "R"], 3)
        result[label] = float(future.loc[winners].mean() - future.loc[losers].mean())
    result["difference"] = result["high"] - result["low"]
    return result


def evaluate_scores(prediction: pd.Series, y: pd.Series) -> dict:
    ic = rank_ic(prediction.tolist(), y.loc[prediction.index].tolist())
    if ic is None:
        raise ValueError("Undefined rank IC")
    target = prediction.sort_index().nlargest(20, keep="first").index.tolist()
    groups = [float(y.loc[g].mean()) for g in _groups(prediction, 5)]
    top = float(y.loc[target].mean())
    return dict(
        ic=ic,
        target=target,
        top=top,
        lift=top - float(y.mean()),
        quintiles=groups,
        spread=groups[-1] - groups[0],
    )


def _labels(
    codes: list[str], days: list[str], tape: dict, terms: dict, endings: dict
) -> tuple[pd.Series, dict, int]:
    flags = Counter()
    rights = 0
    outcomes = {}
    for c in codes:
        label = economic_label(
            c,
            days[0],
            days[1],
            days[-1],
            days[1:],
            {d: tape[d][c] for d in days if c in tape[d]},
            terms[c],
            endings.get(c),
        )
        if label["return"] is None:
            raise ValueError(f"Unknown label for {days[0]} {c}: {label['reason']}")
        outcomes[c] = label["return"]
        flags.update(label["execution_flags"])
        rights += len(label["actions"])
    return pd.Series(outcomes), dict(flags), rights


def study_panel(
    snapshots: dict, tape: dict, events: list, endings: dict, calendar: list[str]
) -> tuple[dict, dict, dict]:
    if calendar != sorted(set(calendar)) or calendar[-1] != "2024-12-31":
        raise ValueError("Unexpected calendar")
    actions = verify(events, calendar)
    terms = defaultdict(list)
    for event in events:
        terms[event["code"]].append(event)
    records = {"train": {}, "2023": {}, "2024": {}}
    weights = None
    dropped = []
    last_exit = ""
    for day in sorted(snapshots):
        i = calendar.index(day)
        dates = calendar[i : i + 12]
        if i < 20 or len(dates) != 12 or dates[1] < last_exit:
            raise ValueError("Incomplete or overlapping prediction windows")
        stage = "train" if day < "2023" else day[:4]
        if stage == "train" and dates[-1] > "2022-12-30":
            dropped.append(day)
            continue
        if stage != "train" and dates[-1][:4] != stage:
            raise ValueError("Unpurged annual endpoint")
        if stage != "train" and weights is None:
            weights = training_weights(records["train"])
        caps = snapshots[day]
        codes = sorted(caps)
        window = calendar[i - 20 : i + 1]
        history = {d: tape[d] for d in window}
        raw = pd.DataFrame.from_dict(
            {c: characteristics(c, window, history, actions, caps[c]) for c in codes},
            orient="index",
        )
        x = design(raw)
        pred = forecast(x, weights) if weights is not None else {}
        # Label construction never changes membership, predictions or training weights.
        y, flags, rights = _labels(codes, dates, tape, terms, endings)
        last_exit = dates[-1]
        row = dict(
            entry=dates[1],
            exit=last_exit,
            eligible=len(codes),
            recent_change=int(raw["recent_change"].sum()),
            flags=flags,
            actions=rights,
            beta=slopes(x, y),
            turnover=return_spreads(raw, y),
            universe=float(y.mean()),
        )
        if pred:
            for k, score in pred.items():
                row[k] = evaluate_scores(score, y)
            a, b = row["base"], row["interaction"]
            row["overlap"] = len(set(a["target"]).intersection(b["target"]))
            row["delta_ic"] = b["ic"] - a["ic"]
            row["delta_top"] = b["top"] - a["top"]
        records[stage][day] = row
    if dropped != ["2022-12-26"] or list(map(len, records.values())) != [48, 23, 23]:
        raise ValueError("Unexpected training/validation/review counts")
    return records, weights, summarize(records)


def paired_interval(first: list[float], second: list[float]) -> dict:
    rng = np.random.default_rng(20261217)
    draws = np.zeros(5000)
    for data in (first, second):
        n = len(data)
        if n < 3 or not np.isfinite(data).all():
            raise ValueError("Incomplete paired series")
        starts = rng.integers(0, n, size=(5000, (n + 2) // 3))
        idx = ((starts[..., None] + np.arange(3)) % n).reshape(5000, -1)[:, :n]
        draws += np.asarray(data)[idx].mean(axis=1) / 2
    return {
        "mean": float((np.mean(first) + np.mean(second)) / 2),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


def summarize(records: dict) -> dict:
    result = {}
    for stage, dates in records.items():
        rows = list(dates.values())
        info = dict(
            periods=len(rows),
            observations=sum(r["eligible"] for r in rows),
            recent_change=sum(r["recent_change"] for r in rows),
            flags=dict(sum((Counter(r["flags"]) for r in rows), Counter())),
            actions=sum(r["actions"] for r in rows),
            turnover={
                k: interval([r["turnover"][k] for r in rows], 3) for k in rows[0]["turnover"]
            },
            interaction_slope=interval([r["beta"]["interaction"]["X"] for r in rows], 3),
        )
        result[stage] = info
        if stage == "train":
            continue
        for k in MODELS:
            info[k] = {
                f: interval([r[k][f] for r in rows], 3) for f in ("ic", "top", "lift", "spread")
            }
            info[k]["quintiles"] = np.mean([r[k]["quintiles"] for r in rows], axis=0).tolist()
        info["overlap"] = float(np.mean([r["overlap"] for r in rows]))
        info["ic_wins"] = sum(r["delta_ic"] > 0 for r in rows)
        info["delta_ic"] = interval([r["delta_ic"] for r in rows], 3)
        info["delta_top"] = interval([r["delta_top"] for r in rows], 3)
    for f in ("delta_ic", "delta_top"):
        result[f] = paired_interval(*[[r[f] for r in records[y].values()] for y in YEARS])
    delta = result["delta_ic"]
    result["prediction_pass"] = (
        delta["mean"] >= 0.005
        and delta["ci95"][0] > 0
        and all(
            result[y]["interaction"]["ic"]["mean"] > 0 and result[y]["delta_ic"]["mean"] > 0
            for y in YEARS
        )
    )
    result["sign_pattern"] = all(
        result[y]["turnover"]["low"]["mean"] < 0 < result[y]["turnover"]["high"]["mean"]
        for y in YEARS
    )
    return result


def decision(prediction_pass: bool, accounts: dict) -> dict:
    checks = {}
    for year in YEARS:
        a, b = (accounts[year][k] for k in MODELS)
        settled = all("invalid" not in obj for obj in (a, b))
        checks[year] = dict(
            settled=settled,
            profitable=settled and b["net"] > 0,
            beats=settled and b["net"] > a["net"],
            risk=settled and b["drawdown"] <= a["drawdown"],
            sharpe=settled
            and a["sharpe"] is not None
            and b["sharpe"] is not None
            and b["sharpe"] >= a["sharpe"],
        )
    passed = prediction_pass and all(all(c.values()) for c in checks.values())
    return dict(prediction=prediction_pass, accounts=checks, adopt=passed)
