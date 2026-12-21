"""Fixed-list accounting diagnostics. Values are P&L contributions, never orders."""

from __future__ import annotations

from collections.abc import Iterator
from math import isclose, isfinite

import numpy as np
import pandas as pd

from qtrade.backtest.core_screen import _quintiles
from qtrade.backtest.elastic_selection import SLOT_COUNT
from qtrade.backtest.swing_study import CAP, START

BUDGET = float(START * CAP)
Position = dict[str, tuple[float, float]]  # code -> starting stock value, gross leg return
MISSING = {
    "opening_price_limit_queue_unknown": "limit",
    "batch_budget_slots_or_volume": "capacity",
    "ex_date_entry": "ex_date",
}
WEIGHTS = ("carry", "new")
STEPS = ("cutoff", "initial", "path", "absent", "weight", "outside", "tax", "cost")
STAGES = ("broad", "target", "scaled", "ideal", "gross", "net", "raw")


def ranking(score: pd.Series, y: pd.Series, names: list[str]) -> dict:
    """Allocate full IC using full-universe ranks, not two subset correlations."""
    if (
        not score.index.equals(y.index)
        or not score.index.is_unique
        or len(names) != SLOT_COUNT
        or len(set(names)) != SLOT_COUNT
        or not set(names) <= set(score.index)
        or not np.isfinite(score).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Misaligned ranking")
    z = np.column_stack([score.rank(), y.rank()])
    z -= z.mean(axis=0)
    norms = np.linalg.norm(z, axis=0)
    if min(norms) <= 0:
        raise ValueError("Undefined rank IC")
    contributions = (z / norms).prod(axis=1)
    take = score.index.isin(names)
    q5 = _quintiles(score.to_numpy(), y.to_numpy())[-1]
    return dict(
        ic=float(contributions.sum()),
        head_ic=float(contributions[take].sum()),
        rest_ic=float(contributions[~take].sum()),
        pool=float(y.mean()),
        broad=float(q5 * BUDGET),
        target=float(y.loc[names].mean() * BUDGET),
    )


def ideal_legs(
    names: list[str], window: list[str], tape: dict, active: dict
) -> Iterator[tuple[str, str, Position]]:
    """Entry is after any entry-day ex event. An exit-open right belongs to the old signal."""
    if (
        len(names) != SLOT_COUNT
        or len(set(names)) != SLOT_COUNT
        or len(window) != 22
        or window != sorted(set(window))
        or window[-1] > "2024-12-31"
    ):
        raise ValueError("Unexpected window or basket")
    units = {c: BUDGET / SLOT_COUNT / tape[window[1]][c]["open"] for c in names}
    for d, nxt in zip(window[1:-1], window[2:], strict=True):
        day, night = {}, {}
        for c in names:
            b = tape[d][c]
            op, close = b["open"], b["close"]
            event = active.get((c, nxt), {})
            mult = float(event.get("share_multiplier", 1))
            cash = float(event.get("cash_per_share_before_tax", 0))
            day[c] = (units[c] * op, close / op - 1)
            night[c] = (units[c] * close, (tape[nxt][c]["open"] * mult + cash) / close - 1)
            units[c] *= mult
        yield d, "day", day
        yield nxt, "night", night


def attribute_leg(
    ideal: Position, actual: Position, common: float, carry: set[str], blocked: dict[str, str]
) -> dict:
    """Bridge fixed target to held weights at the same dollar exposure, before fees."""
    if (
        not ideal
        or not isfinite(common)
        or common < 0
        or any(
            not (isfinite(b) and b > 0 and isfinite(r))
            for basket in (ideal, actual)
            for b, r in basket.values()
        )
    ):
        raise ValueError("Bad exposure or return")
    capital = sum(b for b, _ in ideal.values())
    held = sum(b for b, _ in actual.values())
    fixed = sum(b * r for b, r in ideal.values())
    result = dict(fixed=fixed, ideal=common * fixed / capital, common=common, held=held)
    if common > held + 1e-6:
        raise ValueError("Matching cannot add leverage")
    hit = sorted(ideal.keys() & actual.keys())
    missing = sorted(ideal.keys() - actual.keys())
    other = sorted(actual.keys() - ideal.keys())
    result.update(n_held=len(hit), n_missing=len(missing), n_other=len(other))
    for k in (*MISSING.values(), *WEIGHTS, "outside", "weight", "absent", "construction", "gross"):
        result[k] = 0.0
    if not common:
        return result
    if not hit or any(
        not isclose(ideal[c][1], actual[c][1], rel_tol=0, abs_tol=1e-10) for c in hit
    ):
        raise ValueError("No common holdings or inconsistent corporate-action returns")
    covered = sum(ideal[c][0] for c in hit)
    held_covered = sum(actual[c][0] for c in hit)
    mean = sum(ideal[c][0] * ideal[c][1] for c in hit) / covered
    scale = common / held
    for c in missing:
        if blocked.get(c) not in MISSING:
            raise ValueError(f"No failed historical buy to explain missing {c}")
        group = MISSING[blocked[c]]
        result[group] += common * ideal[c][0] / capital * (mean - ideal[c][1])
    for c in hit:
        delta = actual[c][0] - held_covered * ideal[c][0] / covered
        result["carry" if c in carry else "new"] += scale * delta * (ideal[c][1] - mean)
    result["outside"] = scale * sum(actual[c][0] * (actual[c][1] - mean) for c in other)
    result["absent"] = sum(result[k] for k in MISSING.values())
    result["weight"] = result["carry"] + result["new"]
    result["construction"] = result["weight"] + result["outside"] + result["absent"]
    result["gross"] = scale * sum(b * r for b, r in actual.values())
    if not isclose(
        result["ideal"] + result["construction"], result["gross"], rel_tol=0, abs_tol=1e-5
    ):
        raise ValueError("Unexplained composition gap")
    return result


def bridge(rank: dict, segments: pd.DataFrame) -> dict:
    if len(segments) != 40 or segments.iloc[0].leg != "day" or segments.iloc[-1].leg != "night":
        raise ValueError("Incomplete holding interval")
    fields = [
        "fixed",
        "ideal",
        "gross",
        "absent",
        "weight",
        "outside",
        "construction",
        "tax",
        "cost",
        "net",
        "raw",
        *MISSING.values(),
        *WEIGHTS,
    ]
    r = rank | segments[fields].sum().to_dict()
    r["scaled"] = r["target"] * segments.iloc[0].common / BUDGET
    r.update(
        cutoff=r["target"] - r["broad"],
        initial=r["scaled"] - r["target"],
        path=r["ideal"] - r["scaled"],
        unmatched=r["raw"] - r["net"],
    )
    if not np.allclose(
        [r["fixed"], r["gross"] + r["cost"] + r["tax"], r["broad"] + sum(r[k] for k in STEPS)],
        [r["target"], r["net"], r["net"]],
        rtol=0,
        atol=1e-5,
    ):
        raise ValueError("Break in nominal-to-ledger attribution")
    return r


def consistency(series: pd.Series, *, loss: bool = False) -> dict:
    """Use sign symmetry for persistent gains versus persistent drags."""
    if len(series) != 11 or not series.index.is_unique or not np.isfinite(series).all():
        raise ValueError("Expected eleven finite, unique periods")
    signed = -series if loss else series
    extreme = signed.idxmax()
    remaining = series.drop(extreme).sum()
    eps = 1e-12 if series.name == "ic" else 1e-6
    count = int((signed > eps).sum())
    return dict(
        total=float(series.sum()),
        mean=float(series.mean()),
        count=count,
        removed=extreme,
        remaining=float(remaining),
        stable=bool(signed.sum() > eps and count >= 6 and signed.drop(extreme).sum() > eps),
    )
