"""One prespecified monthly score study. No accounts, orders or strategy execution."""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from decimal import Decimal as D
from statistics import fmean, stdev

import numpy as np
import pandas as pd

from qtrade.execution.historical_account import CorporateAction, number
from qtrade.risk.research_rules import checked_open

PERIODS = {"development": ["2021-01-04", "2022-12-30"],
           "exploration": ["2023-01-03", "2024-12-31"]}
METHOD = {"groups": 5, "min_cross_section": 20, "min_complete_months": 18,
          "label": "next_open_to_following_month_next_open_gross_entitlement_return",
          "bootstrap_block_months": 3, "bootstrap_repeats": 2000, "seed": 20261108,
          "missing": "retain_membership_primary_requires_all_labels",
          "selection": "archived_positive_score_non_ST_not_delisted",
          "gate": "both_periods_IC_and_Q5_Q1_lower95_positive_top5_and_excess_positive_without_best_positive"}


def rank_ic(scores: list[float], returns: list[float]) -> float | None:
    """Spearman via average ranks; a constant cross-section is not zero evidence."""
    if len(scores) != len(returns) or len(scores) < 2:
        return None
    if not all(math.isfinite(v) for v in scores + returns):
        raise ValueError("Nonfinite IC inputs")
    x, y = pd.Series(scores).rank(method="average"), pd.Series(returns).rank(method="average")
    if x.nunique() < 2 or y.nunique() < 2:
        return None
    return float(x.corr(y))


def membership(review: dict, rows: dict[str, dict], delistings: dict[str, str]) -> list[dict]:
    """Reconstruct only contemporaneous eligibility, and verify the archived top five."""
    day = review["date"]
    records = []
    for code, score in sorted(review["scores"].items()):
        row = rows.get(code)
        reason = None
        if score is None:
            reason = "archived_score_unavailable"
        elif not math.isfinite(score):
            raise ValueError("Nonfinite archived score")
        elif row is None or row["session_date"] != day or row["vendor_code"] != code:
            raise ValueError("Scored security has no matching signal row")
        elif row["vendor_trade_status"] != "1" or row["observed_activity_blocked"]:
            raise ValueError("Archived score on invalid signal session")
        elif row["vendor_is_st"] not in {"0", "1"}:
            raise ValueError("Unknown contemporaneous ST flag")
        elif code in delistings and day >= delistings[code]:
            reason = "already_delisted"
        elif row["vendor_is_st"] == "1":
            reason = "signal_ST"
        elif score <= 0:
            reason = "nonpositive_original_score"
        records.append({"code": code, "score": score, "eligible": reason is None,
                        "eligibility_reason": reason, "group": None, "top5": False})
    eligible = [r for r in records if r["eligible"]]
    selected = sorted(eligible, key=lambda r: (-r["score"], r["code"]))[:5]
    actual = [[r["code"], r["score"]] for r in selected]
    if actual != [list(pair) for pair in review["selected"]] or len(eligible) != review["eligible_count"]:
        raise ValueError("Original eligibility/top five mismatch")
    top = {r["code"] for r in selected}
    for i, r in enumerate(sorted(eligible, key=lambda r: (r["score"], r["code"]))):
        r.update(group=1 + 5 * i // len(eligible), top5=r["code"] in top)
    return records


def economic_label(code: str, signal: str, entry: str, exit_day: str, days: list[str],
                   rows: dict[str, dict], events: list[dict], delisted: str | None = None) -> dict:
    """Gross unit-share mark with record-date rights, not a hypothetical broker fill."""
    result = {"return": None, "reason": None, "entry": entry, "exit": exit_day,
              "execution_flags": [], "actions": [], "shares": None,
              "cash_paid": None, "cash_receivable": None, "unlisted_bonus": None}
    flags = set()
    try:
        if not signal < entry < exit_day <= "2024-12-31":
            raise ValueError("invalid_label_window")
        if delisted and delisted <= exit_day:
            raise ValueError("delisted_recovery_unknown")
        window = [d for d in days if entry <= d <= exit_day]
        if not window or window[0] != entry or window[-1] != exit_day or len(window) < 2:
            raise ValueError("invalid_label_calendar")
        actions = [CorporateAction.from_event(e) for e in events if signal <= e["ex_date"] <= exit_day
                   or entry <= e["record_date"] < exit_day]
        if len({a.ex_date for a in actions}) != len(actions) or len({a.event_id for a in actions}) != len(actions):
            raise ValueError("duplicate_action")
        for e in events:
            if e["code"] != code:
                raise ValueError("action_identity")
            if any(a.event_id == e["event_id"] for a in actions):
                if not e.get("announcement_date") or e["announcement_date"] > e["record_date"]:
                    raise ValueError("action_timing_unverified")
                if number(e["share_multiplier"]) != 1 + number(e["bonus_per_share"]) + number(e["capitalization_per_share"]):
                    raise ValueError("action_share_terms_mismatch")
        by_ex = {a.ex_date: a for a in actions}
        previous = rows.get(signal)
        if previous is None:
            raise ValueError("missing_signal_row")
        previous_close = number(previous["close"])
        qty, cash, paid, unlisted = D(1), D(0), D(0), D(0)
        rights = {}
        first_open = None
        for day in window:
            row = rows.get(day)
            if row is None:
                raise ValueError("missing_path_bar")
            if row["vendor_code"] != code or row["session_date"] != day or row["adjustflag"] != "3":
                raise ValueError("label_row_identity")
            opened, pre = number(row["open"]), number(row["preclose"])
            if opened <= 0 or pre <= 0:
                raise ValueError("invalid_open_or_reference")
            if day not in by_ex and abs(pre - previous_close) > D(".011"):
                raise ValueError("unexplained_reference_change")
            if row["vendor_trade_status"] != "1" or row["observed_activity_blocked"]:
                flags.add("path_halt_or_ambiguous_activity")
            for action in actions:
                if action.ex_date == day and action.event_id in rights:
                    entitlement = rights[action.event_id]
                    dividend = entitlement * action.cash
                    bonus = entitlement * (action.bonus + action.capitalization)
                    qty += bonus
                    cash += dividend
                    if action.cash_pay_date and action.cash_pay_date < exit_day:
                        paid += dividend
                    if bonus and action.bonus_listing_date > exit_day:
                        unlisted += bonus
                    result["actions"].append({"event_id": action.event_id, "recorded_units": str(entitlement),
                                               "cash": str(dividend), "bonus": str(bonus)})
            if day in {entry, exit_day}:
                _, reason = checked_open(code, day, "buy" if day == entry else "sell", row)
                if reason:
                    flags.add(("entry:" if day == entry else "exit:") + reason)
            if day == entry:
                first_open = opened
                if day in by_ex:
                    flags.add("entry:ex_date_original_intent_expired")
            if day == exit_day:
                if any(a.event_id in rights and a.ex_date > exit_day for a in actions):
                    raise ValueError("recorded_right_not_yet_ex_unknown")
                if unlisted:
                    flags.add("exit:bonus_not_yet_listed")
                if cash > paid:
                    flags.add("exit:cash_claim_not_paid_before_open")
                result.update({"return": float((qty * opened + cash) / first_open - 1),
                               "shares": str(qty), "cash_paid": str(paid),
                               "cash_receivable": str(cash - paid), "unlisted_bonus": str(unlisted)})
                break
            for action in actions:
                if action.record_date == day:
                    rights[action.event_id] = qty
            previous_close = number(row["close"])
            if previous_close <= 0:
                raise ValueError("invalid_path_close")
    except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
        result.update({"return": None, "reason": str(exc)})
    result["execution_flags"] = sorted(flags)
    return result


def monthly_observation(review: dict, records: list[dict], *, boundary: bool = False) -> dict:
    """Keep membership denominators intact even when future labels cannot be observed."""
    eligible = [r for r in records if r["eligible"]]
    known = [r for r in eligible if r["label"]["return"] is not None]
    partial_ic = rank_ic([r["score"] for r in known], [r["label"]["return"] for r in known])
    reason = ("period_boundary" if boundary else "cross_section_below_20" if len(eligible) < 20
              else "unknown_labels" if len(known) != len(eligible) else "constant_ranks" if partial_ic is None else None)
    group_coverage = {str(g): {"eligible": sum(r["group"] == g for r in eligible),
                               "known": sum(r["group"] == g for r in known)} for g in range(1, 6)}
    unknown = Counter(r["label"]["reason"] for r in eligible if r["label"]["return"] is None)
    result = {"date": review["date"], "eligible": len(eligible), "known": len(known),
              "primary_reason": reason, "metrics": None, "known_subset_ic_diagnostic": partial_ic,
              "unknown": dict(unknown), "group_coverage": group_coverage,
              "execution_flags": dict(Counter(f for r in eligible for f in r["label"]["execution_flags"])),
              "excess_contributions": {}, "top5_absolute_contributions": {}, "records": records,
              "score_ties": len(eligible) - len({r["score"] for r in eligible})}
    if reason is None:
        groups = {"Q" + str(g): fmean(r["label"]["return"] for r in known if r["group"] == g) for g in range(1, 6)}
        top = fmean(r["label"]["return"] for r in known if r["top5"])
        universe = fmean(r["label"]["return"] for r in known)
        result["metrics"] = groups | {"ic": partial_ic, "spread": groups["Q5"] - groups["Q1"],
                                       "top5": top, "universe": universe, "top5_excess": top - universe}
        result["excess_contributions"] = {r["code"]: ((.2 if r["top5"] else 0) - 1 / len(known)) * r["label"]["return"]
                                           for r in known}
        result["top5_absolute_contributions"] = {r["code"]: .2 * r["label"]["return"] for r in known if r["top5"]}
        if not math.isclose(sum(result["excess_contributions"].values()), top - universe, abs_tol=1e-10):
            raise ValueError("Contribution reconciliation failed")
    return result


def intervals(months: list[dict]) -> dict:
    """Resample calendar blocks jointly across metrics, retaining missing-month gaps."""
    keys = ("ic", "spread", "top5", "universe", "top5_excess", "Q1", "Q2", "Q3", "Q4", "Q5")
    rng = random.Random(METHOD["seed"])
    samples = {k: [] for k in keys}
    if not months or not any(m["metrics"] is not None for m in months):
        return {k: None for k in keys}
    for _ in range(METHOD["bootstrap_repeats"]):
        indices = []
        while len(indices) < len(months):
            start = rng.randrange(len(months))
            indices.extend((start + j) % len(months) for j in range(METHOD["bootstrap_block_months"]))
        valid = [months[i]["metrics"] for i in indices[:len(months)] if months[i]["metrics"] is not None]
        if valid:
            for key in keys:
                samples[key].append(fmean(m[key] for m in valid))
    return {k: np.quantile(values, [.025, .975]).tolist() if values else None for k, values in samples.items()}


def summarize(months: list[dict], *, with_intervals: bool = True) -> dict:
    valid = [m for m in months if m["metrics"] is not None]
    means = {key: fmean(m["metrics"][key] for m in valid) for key in valid[0]["metrics"]} if valid else {}
    ci = intervals(months) if with_intervals else {}
    excess, absolute = defaultdict(float), defaultdict(float)
    for m in valid:
        for code, value in m["excess_contributions"].items():
            excess[code] += value / len(valid)
        for code, value in m["top5_absolute_contributions"].items():
            absolute[code] += value / len(valid)
    ordered = sorted(excess.items(), key=lambda v: (-v[1], v[0]))
    positive = [v for _, v in ordered if v > 0]
    largest = ordered[0] if ordered else None
    without = means.get("top5_excess", 0) - largest[1] if largest else None
    if valid and (not math.isclose(sum(excess.values()), means["top5_excess"], abs_tol=1e-10)
                  or not math.isclose(sum(absolute.values()), means["top5"], abs_tol=1e-10)):
        raise ValueError("Period contribution reconciliation failed")
    checks = {"at_least_18_complete_months": len(valid) >= METHOD["min_complete_months"],
              "ic_lower95_positive": bool(ci.get("ic") and ci["ic"][0] > 0),
              "spread_lower95_positive": bool(ci.get("spread") and ci["spread"][0] > 0),
              "top5_mean_positive": means.get("top5", 0) > 0,
              "top5_excess_positive": means.get("top5_excess", 0) > 0,
              "without_largest_positive": without is not None and without > 0}
    return {"calendar_months": len(months), "complete_months": len(valid), "means": means, "ci95": ci,
            "ic_std": stdev(m["metrics"]["ic"] for m in valid) if len(valid) > 1 else None,
            "positive_ic_fraction": fmean(m["metrics"]["ic"] > 0 for m in valid) if valid else None,
            "excluded_months": dict(Counter(m["primary_reason"] for m in months if m["primary_reason"])),
            "eligible_observations": sum(m["eligible"] for m in months),
            "known_observations": sum(m["known"] for m in months),
            "unknown_labels": dict(sum((Counter(m["unknown"]) for m in months), Counter())),
            "execution_flags": dict(sum((Counter(m["execution_flags"]) for m in months), Counter())),
            "largest_excess_contributor": largest,
            "top3_positive_contribution_share": sum(positive[:3]) / sum(positive) if positive else None,
            "without_largest_excess": without, "excess_contributions": dict(ordered),
            "top5_absolute_contributions": dict(sorted(absolute.items(), key=lambda v: (-v[1], v[0]))),
            "gate": {"passed": all(checks.values()), "checks": checks,
                     "failed": [k for k, ok in checks.items() if not ok]} if with_intervals else None}


def evaluate(archives: dict[str, dict], frames: dict, events: list[dict], delistings: dict[str, str],
             sessions: list[str], check_budget=lambda: None) -> dict:
    """Observe frozen scores and next-month price paths once; never rerun a strategy."""
    if not 1 <= len(frames) <= 100 or sessions != sorted(set(sessions)):
        raise ValueError("Invalid cohort/calendar")
    by_code = {}
    count = 0
    for code, frame in frames.items():
        rows = frame.to_dict("records")
        count += len(rows)
        if (len(rows) > 1500 or count > 150000 or any(r["session_date"] > "2024-12-31" for r in rows)
                or len({r["session_date"] for r in rows}) != len(rows)
                or any(r["vendor_code"] != code for r in rows)):
            raise ValueError("Price scope/identity exceeded")
        by_code[code] = {r["session_date"]: r for r in rows}
    index = {d: i for i, d in enumerate(sessions)}
    event_map = {c: [e for e in events if e["code"] == c] for c in frames}
    output = {"schema": "monthly_selection_v1", "method": METHOD, "periods": {},
              "symbols": len(frames), "rows": count, "account_backtests": 0, "strategy_changed": False,
              "read_2025_prices": False, "llm_calls": 0, "network_calls": 0, "parameter_search": False}
    for stage, (start, end) in PERIODS.items():
        archived = archives[stage]
        if archived["period"] != [start, end] or archived["cost_multiplier"] != 1:
            raise ValueError("Wrong score archive period/cost")
        reviews = archived["month_reviews"]
        expected_months = [f"{year}-{month:02}" for year in range(int(start[:4]), int(end[:4]) + 1) for month in range(1, 13)]
        if [r["date"][:7] for r in reviews] != expected_months:
            raise ValueError("Missing/duplicate archived month")
        months = []
        for i, review in enumerate(reviews):
            check_budget()
            day = review["date"]
            if day not in index or not start <= day <= end or set(review["scores"]) != set(frames):
                raise ValueError("Archive cohort/date drift")
            later = sessions[index[day] + 1:]
            if later and later[0][:7] == day[:7]:
                raise ValueError("Not exchange month end")
            entry = later[0] if later else None
            next_review = reviews[i + 1]["date"] if i + 1 < len(reviews) else None
            exit_day = (sessions[index[next_review] + 1] if next_review and index[next_review] + 1 < len(sessions) else None)
            boundary = not entry or not exit_day or exit_day > end
            records = membership(review, {c: rows.get(day) for c, rows in by_code.items()}, delistings)
            for r in records:
                if not r["eligible"]:
                    continue
                r["label"] = ({"return": None, "reason": "period_boundary", "entry": entry,
                               "exit": None, "execution_flags": []} if boundary else
                              economic_label(r["code"], day, entry, exit_day, sessions, by_code[r["code"]],
                                             event_map[r["code"]], delistings.get(r["code"])))
            months.append(monthly_observation(review, records, boundary=boundary))
        output["periods"][stage] = {"period": [start, end], "summary": summarize(months), "months": months,
            "years": {year: summarize([m for m in months if m["date"].startswith(year)], with_intervals=False)
                      for year in (start[:4], end[:4])}}
    output["decision"] = ("eligible_for_one_future_implementation_proposal" if all(
        p["summary"]["gate"]["passed"] for p in output["periods"].values()) else "insufficient_evidence_stop_momentum_changes")
    return output
