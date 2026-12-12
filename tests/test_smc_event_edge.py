from __future__ import annotations

import copy
import importlib.util
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from qtrade.backtest.smc_event_edge import (
    METRICS,
    PRIMARY,
    attach_peer_labels,
    board,
    core_observations,
    first_sell_mark,
    match_peers,
    mean_interval,
    period_for,
    price_labels,
    summarize,
)
from qtrade.execution.historical_account import historical_fee

CODE = "sh.600000"
DAYS = ["2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09", "2024-01-10", "2024-01-11"]


def row(day, code=CODE, **kw):
    return {"session_date": day, "vendor_code": code, "adjustflag": "3", "vendor_trade_status": "1",
            "vendor_is_st": "0", "observed_activity_blocked": False, "open": 10., "close": 10.,
            "high": 10.2, "low": 9.9, "preclose": 10., "volume": 1_000_000., "amount": 10_000_000., **kw}


def fixture():
    rows = {d: {CODE: row(d)} for d in DAYS}
    rows[DAYS[1]][CODE].update(open=10.3, high=10.6, low=10., close=10.1)
    rows[DAYS[2]][CODE].update(preclose=10.1, open=10., close=10.2)
    rows[DAYS[3]][CODE].update(preclose=10.2)
    benchmark = {d: {"date": d, "open": 100., "close": 100., "high": 101., "low": 99.} for d in DAYS}
    return rows, benchmark


def history():
    days = [(date(2024, 2, 1) + timedelta(days=i)).isoformat() for i in range(60)]
    rows = [row(d) for d in days]
    rows[20].update(low=9.8, close=10.1)
    rows[21]["preclose"] = 10.1
    return rows, days


def peer(code, features=None, **kw):
    return {"code": code, "date": DAYS[0], "board": board(code), "features": features or [0., .03, 10.], **kw}


def test_core_shape_uses_prior_low_and_atr_not_current_values():
    rows, days = history()
    out = core_observations(CODE, rows, days, set())
    first = out[0]
    assert first["date"] == days[20] and first["sweep"]
    assert first["prior_low20"] == 9.9 and first["prior_atr14"] == pytest.approx(.3)
    rows[20]["high"] = 50.
    changed = core_observations(CODE, rows, days, set())[0]
    assert changed["prior_atr14"] == first["prior_atr14"] and changed["features"] == first["features"]


@pytest.mark.parametrize("fault", ["halt", "st", "ex", "reference", "missing"])
def test_core_history_resets_and_does_not_bridge_coordinate_breaks(fault):
    rows, days = history()
    ex = set()
    if fault == "halt":
        rows[10]["vendor_trade_status"] = "0"
    elif fault == "st":
        rows[10]["vendor_is_st"] = "1"
    elif fault == "ex":
        ex.add(days[10])
    elif fault == "reference":
        rows[10]["preclose"] = 9.
    else:
        rows.pop(10)
    out = core_observations(CODE, rows, days, ex)
    assert not any(r["date"] == days[20] for r in out)
    assert out[0]["date"] == days[31]


def test_core_and_matching_are_prefix_invariant_and_read_only():
    rows, days = history()
    before = copy.deepcopy(rows)
    full = core_observations(CODE, rows, days, set())
    prefix = core_observations(CODE, rows[:30], days[:30], set())
    assert prefix == [r for r in full if r["date"] <= days[29]]
    assert rows == before
    target = peer(CODE)
    candidates = [peer(f"sz.00000{i}", [i, i / 10, i + 10], future_return=100 - i) for i in range(1, 5)]
    chosen = match_peers(target, candidates)
    for p in candidates:
        p["future_return"] = -1000
    assert match_peers(target, list(reversed(candidates))) == chosen


def test_matching_requires_three_same_day_same_board_peers_and_stable_ties():
    event = peer(CODE)
    candidates = [peer("sz.000003"), peer("sz.000001"), peer("sz.000002"), peer("sh.688001")]
    assert [p["code"] for p in match_peers(event, candidates)["controls"]] == ["sz.000001", "sz.000002", "sz.000003"]
    assert match_peers(event, candidates[1:])["status"] == "insufficient_same_day_board_controls"
    candidates[0]["date"] = DAYS[1]
    with pytest.raises(ValueError):
        match_peers(event, candidates)


def test_returns_use_actual_exchange_offsets_not_calendar_days():
    rows, index = fixture()
    before = copy.deepcopy((rows, index))
    labels = price_labels(CODE, DAYS[0], DAYS, rows, set(), {}, index)
    assert labels["signal_to_entry_open"]["gross"] == pytest.approx(.03)
    assert labels["entry_to_same_day_close"]["gross"] == pytest.approx(10.1 / 10.3 - 1)
    assert labels[PRIMARY]["gross"] == pytest.approx(10 / 10.3 - 1)
    assert labels[PRIMARY]["index_excess"] == labels[PRIMARY]["gross"]
    assert (rows, index) == before


def test_open_endpoint_never_uses_later_same_day_high_close_or_volume():
    rows, index = fixture()
    old = price_labels(CODE, DAYS[0], DAYS, rows, set(), {}, index)[PRIMARY]
    rows[DAYS[2]][CODE].update(high=None, close=None, low=None, volume=None)
    index[DAYS[2]].update(high=None, close=None)
    assert price_labels(CODE, DAYS[0], DAYS, rows, set(), {}, index)[PRIMARY] == old


@pytest.mark.parametrize("fault,reason", [
    ("action", "corporate_action_coordinate"), ("delisted", "delisted_recovery_unknown"),
    ("missing", "missing_or_invalid_identity"), ("halt", "halt_or_ambiguous_activity"),
    ("reference", "reference_coordinate_changed"), ("invalid", "invalid_open_or_reference"),
])
def test_unavailable_forward_prices_are_unknown_not_zero(fault, reason):
    rows, index = fixture()
    actions, delistings = set(), {}
    if fault == "action":
        actions.add((CODE, DAYS[2]))
    elif fault == "delisted":
        delistings[CODE] = DAYS[2]
    elif fault == "missing":
        rows[DAYS[2]].clear()
    elif fault == "halt":
        rows[DAYS[2]][CODE]["vendor_trade_status"] = "0"
    elif fault == "reference":
        rows[DAYS[2]][CODE]["preclose"] = 9.
    else:
        rows[DAYS[2]][CODE]["open"] = float("nan")
    labels = price_labels(CODE, DAYS[0], DAYS, rows, actions, delistings, index)
    assert labels[PRIMARY] == {"status": "unknown", "reason": reason}
    assert labels["entry_to_same_day_close"]["status"] == "complete"


def test_long_horizon_failure_cannot_censor_earlier_labels():
    rows, index = fixture()
    labels = price_labels(CODE, DAYS[0], DAYS, rows, {(CODE, DAYS[5])}, {}, index)
    assert labels[PRIMARY]["status"] == "complete"
    assert labels["entry_to_day5_close"]["reason"] == "corporate_action_coordinate"


def test_labels_do_not_cross_frozen_split_boundary():
    days = ["2023-12-28", "2023-12-29", "2024-01-02"]
    rows = {d: {CODE: row(d)} for d in days}
    labels = price_labels(CODE, days[0], days, rows, set(), {}, {})
    assert labels[PRIMARY]["reason"] == "period_boundary"
    assert labels["entry_to_same_day_close"]["status"] == "complete"
    assert period_for(days[1]) == "validation" and period_for(days[2]) == "test"


def test_missing_index_does_not_remove_observed_stock_return():
    rows, _ = fixture()
    labels = price_labels(CODE, DAYS[0], DAYS, rows, set(), {}, {})
    assert labels[PRIMARY]["status"] == "complete" and labels[PRIMARY]["index_excess"] is None


def test_selected_unavailable_peer_is_not_replaced_or_omitted_from_denominator():
    rows, index = fixture()
    own = price_labels(CODE, DAYS[0], DAYS, rows, set(), {}, index)
    match = {"status": "matched", "controls": [{"code": c} for c in ("a", "b", "c")]}
    peers = {c: copy.deepcopy(own) for c in ("a", "b", "c")}
    peers["b"][PRIMARY] = {"status": "unknown", "reason": "corporate_action_coordinate"}
    labels = attach_peer_labels(own, match, peers)
    assert labels[PRIMARY]["status"] == "complete" and labels[PRIMARY]["peer_excess"] is None
    assert labels[PRIMARY]["peer_reason"] == "control_unknown:corporate_action_coordinate"
    rec = {"code": CODE, "date": DAYS[0], "labels": labels}
    summary = summarize([rec], DAYS)
    assert summary["metrics"][PRIMARY]["n"] == 1 and summary["metrics"][PRIMARY]["paired_n"] == 0


def test_time_persistence_compares_same_sample_not_different_available_denominators():
    rows, index = fixture()
    labels = price_labels(CODE, DAYS[0], DAYS, rows, set(), {}, index)
    labels = attach_peer_labels(labels, {"status": "insufficient_controls", "controls": []}, {})
    labels["entry_to_same_day_close"]["gross"] = .03
    rec = {"code": CODE, "date": DAYS[0], "labels": labels}
    second = copy.deepcopy(rec)
    second["code"] = "sz.000001"
    second["labels"][PRIMARY] = {"status": "unknown", "reason": "missing", "peer_excess": None, "peer_reason": "missing"}
    s = summarize([rec, second], DAYS)
    assert s["persistence"]["paired_time_n"] == 1
    assert s["persistence"]["lost_positive_by_first_sell_open"] == 1


def fill():
    price, quantity = Decimal("10.31"), 1000
    return {"code": CODE, "date": DAYS[1], "quantity": quantity, "price": str(price),
            "fee": str(historical_fee(DAYS[1], price * quantity, "buy"))}


def test_shadow_exit_uses_original_fill_fees_quantity_and_next_trading_day():
    rows, index = fixture()
    original = fill()
    saved = copy.deepcopy(original)
    out = first_sell_mark(original, DAYS[0], DAYS, rows, set(), {}, index)
    cost = Decimal(original["price"]) * original["quantity"] + Decimal(original["fee"])
    net = (Decimal(out["sell_price"]) * original["quantity"] - Decimal(out["sell_fee"])) / cost - 1
    assert out["earliest_sell_session"] == DAYS[2]
    assert out["net_mark_return"] == float(net) and out["net_mark_return"] < out["labels"][PRIMARY]["gross"]
    assert out["not_original_exit"] and original == saved


@pytest.mark.parametrize("fault", ["limit", "capacity", "fee", "timing", "action"])
def test_shadow_exit_never_fabricates_liquidation_or_alters_archive(fault):
    rows, index = fixture()
    f = fill()
    actions = set()
    if fault == "limit":
        rows[DAYS[2]][CODE]["open"] = 9.09
    elif fault == "capacity":
        rows[DAYS[1]][CODE]["volume"] = 100.
    elif fault == "fee":
        f["fee"] = "0"
    elif fault == "timing":
        f["date"] = DAYS[2]
    else:
        actions.add((CODE, DAYS[2]))
    if fault in {"fee", "timing"}:
        with pytest.raises(ValueError):
            first_sell_mark(f, DAYS[0], DAYS, rows, actions, {}, index)
    else:
        out = first_sell_mark(f, DAYS[0], DAYS, rows, actions, {}, index)
        assert out["status"] == "unknown" and out["net_mark_return"] is None


def test_block_interval_is_reproducible_and_sparse_samples_do_not_claim_precision():
    days = [(date(2024, 1, 1) + timedelta(days=i)).isoformat() for i in range(200)]
    records = [{"date": days[i], "labels": {PRIMARY: {"peer_excess": .01}}} for i in range(0, 200, 20)]
    assert mean_interval(records[:7], PRIMARY, "peer_excess", days) is None
    assert mean_interval(records, PRIMARY, "peer_excess", days) == pytest.approx([.01, .01])
    assert mean_interval(records, PRIMARY, "peer_excess", days) == mean_interval(records, PRIMARY, "peer_excess", days)


def test_protocol_preparation_cannot_run_study_or_strategy(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("edge_runner", root / "scripts/study_smc_event_edge.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def forbidden(*args, **kwargs):
        raise AssertionError("prepare must not calculate outcomes")

    monkeypatch.setattr(mod, "run_study", forbidden)
    protocol = mod.prepare_protocol()
    assert protocol["primary"] == PRIMARY and protocol["match_count"] == 3
    assert protocol["account_backtests"] == protocol["llm_calls"] == protocol["network_calls"] == 0
    assert not protocol["strategy_changes"] and not protocol["parameter_search"]
    assert set(protocol["metrics"]) == set(METRICS)
