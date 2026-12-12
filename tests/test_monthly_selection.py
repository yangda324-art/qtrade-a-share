from __future__ import annotations

import copy
import math

import pandas as pd
import pytest

from qtrade.backtest.monthly_selection import (
    METHOD,
    PERIODS,
    economic_label,
    evaluate,
    intervals,
    membership,
    monthly_observation,
    rank_ic,
    summarize,
)

CODE = "sz.000001"
DAYS = ["2023-01-30", "2023-01-31", "2023-02-01", "2023-02-02", "2023-02-03"]


def row(code=CODE, day=DAYS[0], price=10, previous=10):
    return {"vendor_code": code, "session_date": day, "adjustflag": "3", "open": str(price),
            "close": str(price), "preclose": str(previous), "high": str(price), "low": str(price),
            "volume": 1000000, "amount": 10000000, "vendor_trade_status": "1", "vendor_is_st": "0",
            "observed_activity_blocked": False}


def action():
    return {"event_id": "test-action", "code": CODE, "announcement_date": DAYS[0],
            "record_date": DAYS[1], "ex_date": DAYS[2], "cash_pay_date": DAYS[4],
            "bonus_listing_date": DAYS[4], "cash_per_share_before_tax": "1",
            "bonus_per_share": "0.2", "capitalization_per_share": "0.8", "share_multiplier": "2"}


def adjusted_rows():
    return {d: row(day=d, price=10 if d < DAYS[2] else 4.5, previous=10 if d < DAYS[2] else 4.5)
            for d in DAYS}


def review(n=25):
    scores = {f"sz.{i:06}": float(i) for i in range(1, n + 1)}
    return {"date": DAYS[0], "scores": scores, "eligible_count": n,
            "selected": [[c, v] for c, v in sorted(scores.items(), key=lambda p: (-p[1], p[0]))[:5]]}


def observation(n=25, returns=None):
    r = review(n)
    members = membership(r, {c: row(code=c) for c in r["scores"]}, {})
    for i, m in enumerate(members):
        m["label"] = {"return": (i + 1) / 100 if returns is None else returns[i],
                      "reason": None, "execution_flags": []}
    return monthly_observation(r, members)


def test_rank_ic_average_ties_and_constants():
    assert rank_ic([1, 1, 2], [1, 2, 3]) == pytest.approx(math.sqrt(.75))
    assert rank_ic([1, 2, 3], [3, 2, 1]) == pytest.approx(-1)
    assert rank_ic([1, 1], [1, 2]) is None
    assert rank_ic([1, 2], [1, 1]) is None
    assert rank_ic([1], [1]) is None
    with pytest.raises(ValueError, match="Nonfinite"):
        rank_ic([1, float("nan")], [1, 2])


def test_original_membership_groups_and_top_five():
    r = review(22)
    members = membership(r, {c: row(code=c) for c in r["scores"]}, {})
    sizes = [sum(m["group"] == g for m in members) for g in range(1, 6)]
    assert max(sizes) - min(sizes) <= 1
    assert members[0]["group"] == 1 and members[-1]["group"] == 5
    assert {m["code"] for m in members if m["top5"]} == {p[0] for p in r["selected"]}


def test_membership_excludes_only_contemporaneous_original_rules():
    r = review()
    rows = {c: row(code=c) for c in r["scores"]}
    r["scores"]["sz.000001"] = None
    r["scores"]["sz.000002"] = 0
    rows["sz.000003"]["vendor_is_st"] = "1"
    r["eligible_count"] -= 4
    members = membership(r, rows, {"sz.000004": DAYS[0], "sz.000005": "2023-03-01"})
    assert [m["eligible"] for m in members[:5]] == [False, False, False, False, True]
    r["eligible_count"] += 1
    with pytest.raises(ValueError, match="mismatch"):
        membership(r, rows, {"sz.000004": DAYS[0]})


def test_tie_sort_is_deterministic_but_ic_not_code_order():
    r = review()
    r["scores"] = {c: 1. for c in r["scores"]}
    r["selected"] = [[c, 1.] for c in sorted(r["scores"])[:5]]
    m = membership(r, {c: row(code=c) for c in r["scores"]}, {})
    for item in m:
        item["label"] = {"return": int(item["code"][-2:]) / 100, "reason": None, "execution_flags": []}
    result = monthly_observation(r, m)
    assert result["primary_reason"] == "constant_ranks"
    assert result["metrics"] is None


def test_missing_future_keeps_membership_and_denominator():
    original = observation()
    members = copy.deepcopy(original["records"])
    members[-1]["label"].update({"return": None, "reason": "delisted_recovery_unknown"})
    result = monthly_observation(review(), members)
    assert result["eligible"] == 25 and result["known"] == 24
    assert result["group_coverage"]["5"] == {"eligible": 5, "known": 4}
    assert result["metrics"] is None
    assert result["primary_reason"] == "unknown_labels"
    assert [m["group"] for m in members] == [m["group"] for m in original["records"]]
    assert result["known_subset_ic_diagnostic"] is not None


def test_buy_open_not_signal_close_and_no_exit_close_leakage():
    rows = {d: row(day=d) for d in DAYS}
    rows[DAYS[1]]["open"] = "10.5"
    rows[DAYS[3]]["open"] = "10.8"
    rows[DAYS[3]]["close"] = "999"
    label = economic_label(CODE, DAYS[0], DAYS[1], DAYS[3], DAYS, rows, [])
    assert label["return"] == pytest.approx(10.8 / 10.5 - 1)


def test_cash_bonus_rights_count_once_and_unlisted_marked():
    label = economic_label(CODE, DAYS[0], DAYS[1], DAYS[3], DAYS, adjusted_rows(), [action()])
    assert label["return"] == pytest.approx(0)
    assert label["shares"] == "2.0"
    assert label["cash_receivable"] == "1" and label["cash_paid"] == "0"
    assert label["unlisted_bonus"] == "1.0"
    assert "exit:bonus_not_yet_listed" in label["execution_flags"]
    assert len(label["actions"]) == 1


def test_ex_date_new_entry_has_no_prior_rights():
    label = economic_label(CODE, DAYS[1], DAYS[2], DAYS[4], DAYS, adjusted_rows(), [action()])
    assert label["return"] == 0
    assert label["shares"] == "1" and label["cash_receivable"] == "0"
    assert label["actions"] == []
    assert "entry:ex_date_original_intent_expired" in label["execution_flags"]


def test_exit_open_before_record_close_no_dividend():
    label = economic_label(CODE, DAYS[0], DAYS[1], DAYS[2], DAYS,
                           {d: row(day=d) for d in DAYS}, [])
    assert label["return"] == 0
    event = action() | {"record_date": DAYS[2], "ex_date": DAYS[3]}
    label2 = economic_label(CODE, DAYS[0], DAYS[1], DAYS[2], DAYS,
                            {d: row(day=d) for d in DAYS}, [event])
    assert label2["return"] == 0 and not label2["actions"]


@pytest.mark.parametrize("fault,reason", [("missing", "missing_path_bar"), ("delisted", "delisted_recovery_unknown"),
                                          ("coordinate", "unexplained_reference_change"), ("zero", "invalid_open_or_reference")])
def test_unknown_labels_never_zero_or_auto_exit(fault, reason):
    rows = {d: row(day=d) for d in DAYS}
    if fault == "missing":
        del rows[DAYS[2]]
    if fault == "coordinate":
        rows[DAYS[2]]["preclose"] = "9"
    if fault == "zero":
        rows[DAYS[3]]["open"] = "0"
    label = economic_label(CODE, DAYS[0], DAYS[1], DAYS[3], DAYS, rows, [], DAYS[2] if fault == "delisted" else None)
    assert label["return"] is None and label["reason"] == reason


def test_endpoint_block_flag_does_not_remove_economic_label():
    rows = {d: row(day=d) for d in DAYS}
    rows[DAYS[1]]["open"] = "11"
    rows[DAYS[3]]["vendor_trade_status"] = "0"
    label = economic_label(CODE, DAYS[0], DAYS[1], DAYS[3], DAYS, rows, [])
    assert label["return"] == pytest.approx(10 / 11 - 1)
    assert "entry:opening_price_limit_queue_unknown" in label["execution_flags"]
    assert "exit:halt_or_ambiguous_activity" in label["execution_flags"]


def test_action_announcement_or_share_mismatch_is_unknown():
    for bad in (action() | {"announcement_date": DAYS[2]}, action() | {"share_multiplier": "1.5"}):
        label = economic_label(CODE, DAYS[0], DAYS[1], DAYS[3], DAYS, adjusted_rows(), [bad])
        assert label["return"] is None and label["reason"].startswith("action_")


def test_contributions_reconcile_without_reweight_or_sixth_stock():
    m = observation()
    s = summarize([m] * 24)
    assert sum(s["excess_contributions"].values()) == pytest.approx(s["means"]["top5_excess"])
    assert sum(s["top5_absolute_contributions"].values()) == pytest.approx(s["means"]["top5"])
    assert s["without_largest_excess"] == pytest.approx(s["means"]["top5_excess"] - s["largest_excess_contributor"][1])
    assert s["gate"]["passed"]
    assert len(s["top5_absolute_contributions"]) == 5


def test_bad_or_short_period_does_not_pass():
    assert not summarize([observation()] * 17)["gate"]["passed"]
    assert not summarize([observation(returns=[-i / 100 for i in range(1, 26)])] * 24)["gate"]["passed"]
    assert not summarize([])["gate"]["passed"]


def test_block_bootstrap_is_deterministic_retains_missing_calendar_gaps():
    months = [observation(returns=[i * (.01 + .001 * j) for i in range(25)]) for j in range(24)]
    for i in (3, 6, 7):
        months[i] = months[i] | {"metrics": None, "primary_reason": "unknown_labels"}
    first = intervals(months)
    assert first == intervals(months)
    assert first["spread"] != intervals([m for m in months if m["metrics"]])["spread"]
    assert METHOD["bootstrap_repeats"] == 2000 and METHOD["bootstrap_block_months"] == 3


def synthetic_inputs():
    days = pd.bdate_range("2021-01-01", "2024-12-31").strftime("%Y-%m-%d").tolist()
    codes = [f"sz.{i:06}" for i in range(1, 26)]
    frames = {}
    for k, code in enumerate(codes):
        prices = [10 * (1 + .0001 * (k + 1))**i for i in range(len(days))]
        frames[code] = pd.DataFrame([row(code, d, p, prices[max(0, i - 1)]) for i, (d, p) in enumerate(zip(days, prices, strict=True))])
    archives = {}
    for stage, (start, end) in PERIODS.items():
        month_ends = [d for i, d in enumerate(days) if start <= d <= end and (i + 1 == len(days) or days[i + 1][:7] != d[:7])]
        archives[stage] = {"period": [start, end], "cost_multiplier": 1,
                           "month_reviews": [review() | {"date": d} for d in month_ends]}
    return archives, frames, days


def test_full_synthetic_study_no_accounts_period_boundaries_and_all_rows():
    archives, frames, days = synthetic_inputs()
    result = evaluate(archives, frames, [], {}, days)
    assert result["account_backtests"] == 0 and not result["read_2025_prices"]
    assert result["decision"] == "eligible_for_one_future_implementation_proposal"
    for period in result["periods"].values():
        assert period["summary"]["complete_months"] == 22
        assert period["months"][-2]["primary_reason"] == "period_boundary"
        assert period["months"][-1]["primary_reason"] == "period_boundary"
        assert len(period["months"][-1]["records"]) == 25
        assert all(r["label"]["return"] is None for r in period["months"][-1]["records"])


def test_2025_rows_rejected_without_computing_labels():
    archives, frames, days = synthetic_inputs()
    frames[CODE] = pd.concat([frames[CODE], pd.DataFrame([row(day="2025-01-02")])], ignore_index=True)
    with pytest.raises(ValueError, match="scope"):
        evaluate(archives, frames, [], {}, days)


def test_drift_and_missing_month_stop_not_repaired():
    archives, frames, days = synthetic_inputs()
    archives["development"]["month_reviews"].pop()
    with pytest.raises(ValueError, match="Missing/duplicate"):
        evaluate(archives, frames, [], {}, days)
