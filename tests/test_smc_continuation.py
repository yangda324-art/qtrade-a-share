from copy import deepcopy
from datetime import date, timedelta

import pytest

from qtrade.backtest.smc_continuation import classify_path, study_period


def fixture():
    days = [(date(2024, 1, 2) + timedelta(days=i)).isoformat() for i in range(24)
            if (date(2024, 1, 2) + timedelta(days=i)).weekday() < 5]
    code = "sz.000001"
    rows, benchmark = {}, {}
    previous = 101
    for i, day in enumerate(days):
        close = 101 if i == 0 else 102
        rows[day] = {code: {"session_date": day, "vendor_code": code, "adjustflag": "3",
                           "open": 100, "high": 110, "low": 90, "close": close, "preclose": previous,
                           "vendor_trade_status": "1", "vendor_is_st": "0", "observed_activity_blocked": False}}
        previous = close
        benchmark[day] = {"date": day, "open": 200, "high": 210, "low": 190, "close": 202}
    signal = {"code": code, "confirmed_on": days[0], "earliest_entry_session": days[1],
              "sweep_date": "2023-12-29", "confirmation_close": 101, "confirmation_high": 100, "high5": 102}
    result = {"period": [days[0], days[-1]],
              "attempts": [{"side": "buy", "code": code, "date": days[1], "filled": 100,
                            "status": "filled", "reason": None}],
              "journal": [{"kind": "fill", "side": "buy", "code": code, "date": days[1], "quantity": 100}]}
    return dict(signals=[signal], result=result, calendar=days, by_day=rows, events=[], delistings={}, benchmark=benchmark)


@pytest.mark.parametrize("closes,level,expected", [
    ([102] * 10, 101, "sustained_extension"),
    ([102] * 5 + [99] * 5, 99, "transient_rebound"),
    ([104] * 5 + [102] * 5, 103, "transient_rebound"),
    ([100] * 10, 99, "no_early_extension"),
    ([99] * 5 + [104] * 5, 99, "mixed_or_late_recovery"),
    ([102] * 4 + [99] + [104] * 5, 101, "mixed_or_late_recovery"),
    ([102] * 5 + [100] * 5, 99, "transient_rebound"),
])
def test_fixed_classification(closes, level, expected):
    assert classify_path(100, level, closes) == expected


@pytest.mark.parametrize("closes", [[102] * 9, [102] * 9 + [float("nan")], [102] * 9 + [0]])
def test_invalid_classification_path(closes):
    with pytest.raises((ValueError, ArithmeticError)):
        classify_path(100, 101, closes)


def test_all_signals_not_just_fills_and_inputs_unchanged():
    data = fixture()
    copy = deepcopy(data)
    first = study_period(**data)
    assert data == copy
    record = first["records"][0]
    assert record["classification"] == "sustained_extension"
    assert record["old_high_context"] == "not_above_old_high5"
    five = record["windows"]["5"]
    assert five["start"] == data["calendar"][1]
    assert five["end"] == data["calendar"][5]
    assert five["gross_price_return"] == pytest.approx(.02)
    assert five["paired_excess"] == pytest.approx(.01)
    data["result"]["attempts"][0].update(status="rejected", filled=0, reason="stop_distance_too_wide")
    data["result"]["journal"] = []
    second = study_period(**data)
    assert second["summary"] == first["summary"]
    assert second["records"][0]["windows"] == record["windows"]
    assert second["records"][0]["execution_status"] == "rejected"


@pytest.mark.parametrize("problem,reason", [
    ("missing", "missing_bar"), ("halt", "halt_or_ambiguous_activity"),
    ("action", "corporate_action_coordinate"), ("reference", "reference_coordinate_changed"),
    ("delist", "delisted"), ("invalid", "invalid_price"), ("st", "unknown_st_status"),
])
def test_problem_after_fifth_session_retains_short_window(problem, reason):
    data = fixture()
    day, code = data["calendar"][7], data["signals"][0]["code"]
    row = data["by_day"][day][code]
    if problem == "missing":
        del data["by_day"][day][code]
    elif problem == "halt":
        row["vendor_trade_status"] = "0"
    elif problem == "action":
        data["events"].append({"code": code, "ex_date": day})
    elif problem == "reference":
        row["preclose"] = 50
    elif problem == "delist":
        data["delistings"][code] = day
    elif problem == "invalid":
        row["high"] = 99
    elif problem == "st":
        row["vendor_is_st"] = None
    output = study_period(**data)
    record = output["records"][0]
    assert record["classification"] == "unknown"
    assert record["windows"]["5"]["status"] == "complete"
    assert record["windows"]["10"]["reason"] == reason
    assert output["summary"]["horizons"]["10"]["mean_return"] is None
    assert output["summary"]["horizons"]["10"]["unknown"] == 1


def test_boundary_does_not_borrow_next_period_prices():
    data = fixture()
    data["result"]["period"][1] = data["calendar"][6]
    output = study_period(**data)
    record = output["records"][0]
    assert record["windows"]["5"]["status"] == "complete"
    assert record["windows"]["10"]["reason"] == "period_boundary"
    for day in data["calendar"][7:]:
        data["by_day"][day] = {}
    assert study_period(**data) == output


def test_terminal_signal_kept_without_attempt():
    data = fixture()
    data["result"].update(period=[data["calendar"][0]] * 2, attempts=[], journal=[])
    output = study_period(**data)
    assert output["summary"]["signals"] == 1
    assert output["records"][0]["execution_status"] == "unattempted_period_boundary"
    assert output["records"][0]["classification"] == "unknown"
    assert output["overlapping_calendar_clusters"] == []


def test_benchmark_missing_does_not_drop_stock():
    data = fixture()
    del data["benchmark"][data["calendar"][3]]
    output = study_period(**data)
    assert output["records"][0]["classification"] == "sustained_extension"
    assert output["summary"]["horizons"]["5"]["complete"] == 1
    assert output["summary"]["horizons"]["5"]["paired_count"] == 0


def test_known_st_not_new_filter_and_exit_rules_irrelevant():
    data = fixture()
    first = study_period(**data)
    for day in data["calendar"][1:]:
        data["by_day"][day]["sz.000001"]["vendor_is_st"] = "1"
    data["result"]["rules"] = {"stop": "not_used", "target": "not_used"}
    data["result"]["attempts"].append({"side": "sell", "reason": "not_used"})
    assert study_period(**data) == first


def test_future_outside_horizon_and_feature_independence():
    data = fixture()
    first = study_period(**data)
    for day in data["calendar"][11:]:
        data["by_day"][day] = {}
    assert study_period(**data) == first
    data["by_day"][data["calendar"][10]]["sz.000001"]["close"] = 95
    second = study_period(**data)["records"][0]
    assert second["classification"] == "transient_rebound"
    assert second["old_high_context"] == first["records"][0]["old_high_context"]
    assert second["windows"]["5"] == first["records"][0]["windows"]["5"]


@pytest.mark.parametrize("problem", ["duplicate", "entry", "confirmation", "fill", "attempt", "orphan", "budget"])
def test_inconsistent_archives_fail_closed(problem):
    data = fixture()
    if problem == "duplicate":
        data["signals"] *= 2
    elif problem == "entry":
        data["signals"][0]["earliest_entry_session"] = data["calendar"][2]
    elif problem == "confirmation":
        data["signals"][0]["confirmation_close"] = 105
    elif problem == "fill":
        data["result"]["journal"][0]["quantity"] = 200
    elif problem == "attempt":
        data["result"].update(attempts=[], journal=[])
    elif problem == "orphan":
        data["signals"] = []
    elif problem == "budget":
        data["signals"] *= 1001
    with pytest.raises(ValueError):
        study_period(**data)


def test_overlapping_signals_counted_not_independent():
    data = fixture()
    code = "sz.000002"
    data["signals"].append({**data["signals"][0], "code": code})
    data["result"]["attempts"].append({**data["result"]["attempts"][0], "code": code})
    data["result"]["journal"].append({**data["result"]["journal"][0], "code": code})
    for rows in data["by_day"].values():
        rows[code] = {**rows["sz.000001"], "vendor_code": code}
    output = study_period(**data)
    assert output["summary"]["signals"] == 2
    assert output["summary"]["confirmation_dates"] == 1
    assert len(output["overlapping_calendar_clusters"]) == 1
    assert output["overlapping_calendar_clusters"][0]["signals"] == 2
