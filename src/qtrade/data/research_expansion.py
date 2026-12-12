"""Price-blind, disjoint extension of the existing historical research universe."""
from __future__ import annotations

import json
from pathlib import Path

from qtrade.data.research_baostock import SDK_SHA256
from qtrade.data.research_cohort import STRATA, read_archive, select_cohort, sha256

BASE = "research/short_term_reversal_v2/bundle_2026-11-05_retry1"
INPUT_PATHS = {"cohort": f"{BASE}/cohort.json", "protocol": f"{BASE}/protocol.json",
               "calendar": f"{BASE}/calendar.json", "universe": f"{BASE}/universe.json.gz"}
BUDGET = {"workers": 1, "numeric_threads": 1, "new_symbols": 100, "batch_symbols": 20,
          "batch_rows": 30000, "batch_seconds": 300, "attempts_per_symbol": 2,
          "stop_after_failed_symbols": 3, "query_timeout_seconds": 35, "pause_seconds": 0.3}


def disjoint_selection(universe: dict, plan: dict, excluded: set[str]) -> dict:
    """Select once from the complement; names, current status and prices are not criteria."""
    # Validate the original rows before removal, so malformed exclusions cannot hide duplicates.
    select_cohort(universe, plan)
    codes = {r[0] for r in universe["rows"]}
    if not excluded <= codes:
        raise ValueError("excluded codes absent from historical universe")
    remaining = {**universe, "rows": [r for r in universe["rows"] if r[0] not in excluded]}
    result = select_cohort(remaining, plan)
    if excluded & {r["code"] for r in result["selected"]}:
        raise ValueError("cohort overlap")
    return result


def collection_order(universe: dict, plan: dict, selection: dict) -> list[str]:
    """First 20 represent board quotas; remaining names are a fixed hash-ordered queue."""
    selected = {r["code"] for r in selection["selected"]}
    subset = {**universe, "rows": [r for r in universe["rows"] if r[0] in selected]}
    pilot = select_cohort(subset, {**plan, "sample_size": min(20, len(selected))})
    first = [r["code"] for r in pilot["selected"]]
    tail = [r["code"] for r in sorted(selection["selected"], key=lambda r: (r["selection_hash"], r["code"]))
            if r["code"] not in first]
    return first + tail


def prepare_expansion(root: Path) -> dict:
    """Freeze another 100 names without reading any stock prices or calling providers."""
    raws = {k: (root / p).read_bytes() for k, p in INPUT_PATHS.items()}
    lock, plan = json.loads(raws["cohort"]), json.loads(raws["protocol"])
    if (lock["schema"] != "frozen_research_cohort_v1" or lock["sdk_sha256"] != SDK_SHA256
            or sha256(raws["protocol"]) != lock["protocol_sha256"]
            or sha256(raws["calendar"]) != lock["calendar_sha256"]):
        raise ValueError("baseline cohort/protocol/calendar mismatch")
    if (plan["universe_date"], plan["start"], plan["end"], plan["sample_size"]) != (
            "2019-12-31", "2020-01-01", "2024-12-31", 100):
        raise ValueError("unexpected research window/cohort size")
    universe = read_archive(root / INPUT_PATHS["universe"], lock["universe_sha256"])
    if select_cohort(universe, plan) != lock["selection"]:
        raise ValueError("baseline sample no longer reproduces")
    excluded = {r["code"] for r in lock["selection"]["selected"]}
    if len(excluded) != 100:
        raise ValueError("expected original 100-name cohort")
    selection = disjoint_selection(universe, plan, excluded)
    order = collection_order(universe, plan, selection)
    if len(order) != len(set(order)) or len(order) != 100:
        raise ValueError("invalid collection order")
    return {"schema": "smc_sample_expansion_v1", "selection": selection,
            "excluded_codes": sorted(excluded), "collection_order": order,
            "data_protocol": plan, "input_paths": INPUT_PATHS,
            "input_sha256": {k: sha256(raw) for k, raw in raws.items()}, "sdk_sha256": SDK_SHA256,
            "budget": BUDGET, "strata": list(STRATA), "parameter_search": False, "llm_calls": 0,
            "read_2025_prices": False, "ready_for_returns_or_trading": False,
            "limitations": ["retrospectively_queried_vendor_universe_not_certified_PIT",
                            "fixed_2019_cohort_excludes_later_IPOs",
                            "corporate_actions_and_terminal_recovery_not_yet_reviewed",
                            "do_not_replace_failed_missing_ST_or_delisted_members",
                            "more_stocks_do_not_guarantee_more_independent_trades"]}


def validate_expansion(root: Path, lock: dict) -> None:
    if lock != prepare_expansion(root):
        raise ValueError("expansion lock or source inputs changed")
