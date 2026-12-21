"""Fixed return candidates and a single risk exclusion, with no forward labels."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.strategies.research_turnover import characteristics
from qtrade.strategies.research_volatility import cross_section, remove_controls

CANDIDATES = ("turnover", "reversal", "max")
ARMS = ("base", "screened")


def candidates(days: list[str], tape: dict, actions: dict, caps: dict) -> pd.DataFrame:
    """Retain the audited volume units; MAX uses the same one-day total returns."""
    if len(days) != 21 or days != sorted(set(days)):
        raise ValueError("Expected 21 ordered closes")
    values = {}
    for c in sorted(caps):
        features = characteristics(c, days, tape, actions, caps[c])
        returns = []
        for prev, day in zip(days[:-1], days[1:], strict=True):
            close = tape[day][c]["close"]
            if event := actions.get((c, day)):
                close = close * float(event["share_multiplier"]) + float(
                    event["cash_per_share_before_tax"]
                )
            returns.append(close / tape[prev][c]["close"] - 1)
        if not np.isfinite(returns).all() or not np.isfinite(features["T"]):
            raise ValueError("Invalid daily observation")
        values[c] = (-features["T"], -features["R"], -max(returns))
    return pd.DataFrame.from_dict(values, orient="index", columns=CANDIDATES)


def signals(
    days: list[str], tape: dict, market: dict, actions: dict, caps: dict, names: tuple[str, ...]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    risk, controls = cross_section(days, tape, market, actions, caps)
    raw = candidates(days[-21:], tape, actions, caps)
    ranks = pd.concat([controls, raw.rank()], axis=1)
    scores = pd.DataFrame({k: remove_controls(ranks[k], ranks.drop(columns=k)) for k in names})
    return scores, ranks, risk["unique_total"]


def targets(score: pd.Series, risk: pd.Series) -> dict[str, list[str]]:
    if (
        not score.index.equals(risk.index)
        or not score.index.is_unique
        or len(score) < 30
        or not np.isfinite(score).all()
        or not np.isfinite(risk).all()
    ):
        raise ValueError("Unaligned or incomplete selection")
    excluded = risk.sort_index().nsmallest(len(score) // 5).index
    order = score.sort_index().sort_values(ascending=False, kind="stable").index
    return {
        "base": order[:20].tolist(),
        "screened": order[~order.isin(excluded)][:20].tolist(),
    }
