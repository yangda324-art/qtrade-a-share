"""Chronological selection without access to the test evaluation."""
from __future__ import annotations

import math

from qtrade.strategies.research_smc_parameters import BASELINE, GRID

PERIODS = {"train": ["2020-01-02", "2022-12-30"],
           "validation": ["2023-01-03", "2023-12-29"],
           "test": ["2024-01-02", "2024-12-31"]}
MIN_TRADES = {"train": 20, "validation": 5, "test": 5}
SELECTION_RULE = "net_return_desc_then_abs_drawdown_then_turnover_then_baseline_distance_then_id"


def summarize(result: dict, stage: str) -> dict:
    if stage not in PERIODS:
        raise ValueError("Unknown split")
    p = result["performance"]
    trips = result["counts"]["round_trips"]
    reasons = []
    if result["first_unknown_valuation_date"] is not None or p is None:
        reasons.append("unknown_valuation")
    elif any(type(p.get(k)) not in (int, float) or not math.isfinite(p[k])
             for k in ("total_return", "max_drawdown", "turnover")):
        reasons.append("invalid_ranking_metrics")
    if trips < 1:
        reasons.append("no_completed_trade")
    return {"performance": p, "counts": result["counts"], "fees_cny": result["fees"],
            "modeled_slippage_cny": result["modeled_slippage"],
            "open_positions": len(result["final_account"].get("positions", [])),
            "unknown_valuation_date": result["first_unknown_valuation_date"],
            "ranking_exclusions": reasons, "sample_threshold": MIN_TRADES[stage],
            "sample_sufficient": not reasons and trips >= MIN_TRADES[stage],
            "evidence_status": "exploratory_previously_examined_not_independent_OOS"}


def rank(rows: dict[str, dict]) -> list[str]:
    """Diagnostic ranking only; sample sufficiency is a separate non-promotion gate."""
    by_id = {p.key: p for p in GRID}
    if not rows or not set(rows) <= by_id.keys():
        raise ValueError("Unknown/empty candidate set")

    def key(name):
        p, params = rows[name]["performance"], by_id[name]
        distance = (abs(params.confirmation_deadline_sessions - BASELINE.confirmation_deadline_sessions)
                    + abs(params.stop_atr_buffer - BASELINE.stop_atr_buffer))
        return (-p["total_return"], abs(p["max_drawdown"]), p["turnover"], distance, name)

    return sorted((k for k, v in rows.items() if not v["ranking_exclusions"]), key=key)


def shortlist(train: dict[str, dict]) -> list[str]:
    if set(train) != {p.key for p in GRID}:
        raise ValueError("Training must evaluate exactly the registered grid")
    return rank(train)[:2]


def choose(train: dict[str, dict], validation: dict[str, dict]) -> dict:
    """Only training candidates may win; the baseline is an additional control."""
    candidates = shortlist(train)
    if set(validation) != set(candidates) | {BASELINE.key}:
        raise ValueError("Validation must contain the shortlist and baseline, no other candidates")
    ordered = rank({key: validation[key] for key in candidates}) if candidates else []
    nominee = ordered[0] if ordered else None
    enough = bool(nominee and train[nominee]["sample_sufficient"] and validation[nominee]["sample_sufficient"])
    return {"shortlist": candidates, "nominee": nominee, "selection_rule": SELECTION_RULE,
            "train_validation_sample_sufficient": enough,
            "status": "diagnostic_nominee_only" if nominee else "no_rankable_candidate",
            "independent_out_of_sample": False, "promote_strategy": False}
