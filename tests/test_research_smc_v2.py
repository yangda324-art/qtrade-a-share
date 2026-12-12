from __future__ import annotations

import ast
import copy
import importlib.util
import inspect
import json
from pathlib import Path

import pytest

from qtrade.backtest.smc_accounting import run_smc_accounting
from qtrade.strategies import research_smc as v1
from qtrade.strategies import research_smc_v2 as v2

ROOT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def fixture():
    base = module("smc_fixtures", "tests/test_research_smc.py")
    rows, days, benchmark = base.fixture()
    # A high before the sweep separates the two fixed confirmation levels.
    rows[139]["high"] = 109.
    return rows, days, benchmark


def run(rows, days, benchmark, **kwargs):
    return v2.scan_symbol(rows[0]["vendor_code"], rows, days, benchmark, **kwargs)


def strip_v2_audit_fields(value):
    if isinstance(value, dict):
        return {k: strip_v2_audit_fields(v) for k, v in value.items()
                if k not in {"confirmation_high", "confirmation_rule"}}
    if isinstance(value, list):
        return [strip_v2_audit_fields(v) for v in value]
    return value


def test_only_confirmation_expression_and_audit_fields_differ_from_v1():
    class RemoveV2Change(ast.NodeTransformer):
        def visit_Dict(self, node):
            pairs = [(k, v) for k, v in zip(node.keys, node.values, strict=True)
                     if not isinstance(k, ast.Constant) or k.value not in {"confirmation_high", "confirmation_rule"}]
            node.keys, node.values = [p[0] for p in pairs], [p[1] for p in pairs]
            return self.generic_visit(node)

        def visit_Subscript(self, node):
            if isinstance(node.slice, ast.Constant) and node.slice.value == "confirmation_high":
                node.slice = ast.Constant(value="high5")
            return self.generic_visit(node)

    first = ast.parse(inspect.getsource(v1.scan_symbol))
    second = RemoveV2Change().visit(ast.parse(inspect.getsource(v2.scan_symbol)))
    first.body[0].body.pop(0)
    second.body[0].body.pop(0)
    assert ast.dump(first, include_attributes=False) == ast.dump(second, include_attributes=False)
    assert v2.RULES is v1.RULES
    for name in ("_bar", "_trend", "_week", "benchmark_regime"):
        assert getattr(v2, name) is getattr(v1, name)


def test_v2_confirms_earlier_but_next_session_entry_and_stop_formula_are_unchanged():
    rows, days, index = fixture()
    original = copy.deepcopy((rows, index, v1.RULES))
    assert not v1.scan_symbol(rows[0]["vendor_code"], rows, days, index, end=days[141])["signals"]
    result = run(rows, days, index, end=days[141])
    signal = result["signals"][0]
    assert signal["confirmed_on"] == days[141] and signal["sweep_date"] == days[140]
    assert signal["high5"] == 109. and signal["confirmation_high"] == 107.5
    assert signal["confirmation_rule"] == v2.CONFIRMATION_RULE
    assert signal["earliest_entry_session"] == days[142]
    assert signal["stop_reference"] == pytest.approx(signal["sweep_low"] - .5 * signal["confirmation_atr14"])
    assert signal["entry_expiry"] == "next_session_only"
    assert result["orders"] == [] and result["performance"] is None
    assert (rows, index, v1.RULES) == original


def test_same_threshold_produces_identical_v1_behavior_and_no_global_mutation():
    base = module("smc_fixtures", "tests/test_research_smc.py")
    rows, days, index = base.fixture()
    before = v1.scan_symbol(base.CODE, rows, days, index)
    assert strip_v2_audit_fields(run(rows, days, index)) == before
    assert v1.scan_symbol(base.CODE, rows, days, index) == before


@pytest.mark.parametrize("offset", [139, 140, 141, 145])
def test_prefix_invariance_and_no_sweep_day_confirmation(offset):
    rows, days, index = fixture()
    full = run(rows, days, index)
    prefix = run(rows[:offset+1], days, index[:offset+1], end=days[offset])
    assert prefix["signals"] == [s for s in full["signals"] if s["confirmed_on"] <= days[offset]]
    assert prefix["events"] == [e for e in full["events"] if e["date"] <= days[offset]]
    if offset <= 140:
        assert not prefix["signals"]


def test_future_prices_and_actions_cannot_change_past_or_current_week_trend():
    rows, days, index = fixture()
    before = run(rows, days, index, end=days[141])
    for row in rows[142:]:
        for key in ("open", "high", "low", "close", "preclose"):
            row[key] *= 10
    for row in index[142:]:
        for key in ("open", "high", "low", "close"):
            row[key] *= 10
    assert before == run(rows, days, index, end=days[141], ex_dates={days[150]})
    assert before["signals"][0]["trend"]["prior_week_end"] == days[139]


@pytest.mark.parametrize("close", [107.4, 107.5])
def test_intraday_break_or_close_touch_is_not_confirmation(close):
    rows, days, index = fixture()
    rows[141].update(high=110., close=close)
    assert not run(rows, days, index, end=days[141])["signals"]


def test_confirmation_level_does_not_roll_with_intervening_highs():
    rows, days, index = fixture()
    rows[141].update(open=107.0, high=110., low=106.5, close=107.4)
    rows[142].update(open=107.4, high=108., low=106.5, close=107.8, preclose=107.4)
    signal = run(rows, days, index, end=days[142])["signals"][0]
    assert signal["confirmation_high"] == 107.5 and signal["confirmed_on"] == days[142]


@pytest.mark.parametrize("offset,confirmed", [(5, True), (6, False)])
def test_five_day_confirmation_deadline_unchanged(offset, confirmed):
    rows, days, index = fixture()
    for i in range(141, 147):
        rows[i].update(open=107., close=107.1, low=106.5, high=107.4)
    rows[140+offset].update(close=107.9, high=108.)
    for a, b in zip(rows, rows[1:], strict=False):
        b["preclose"] = a["close"]
    result = run(rows, days, index, end=days[146])
    assert bool(result["signals"]) == confirmed
    if not confirmed:
        assert any(e["kind"] == "expired" for e in result["events"])


@pytest.mark.parametrize("fault", ["lower_low", "ex_date", "halt", "st", "missing", "reference", "benchmark"])
def test_existing_invalidation_and_data_filters_are_not_relaxed(fault):
    rows, days, index = fixture()
    kwargs = {}
    if fault == "lower_low":
        rows[141]["low"] = 105.2
    elif fault == "ex_date":
        kwargs["ex_dates"] = {days[141]}
    elif fault == "halt":
        rows[141]["vendor_trade_status"] = "0"
    elif fault == "st":
        rows[141]["vendor_is_st"] = "1"
    elif fault == "missing":
        rows.pop(141)
    elif fault == "reference":
        rows[141]["preclose"] -= 1
    else:
        index.pop(141)
    assert not run(rows, days, index, end=days[141], **kwargs)["signals"]


def test_v2_intents_use_original_entry_risk_and_historical_accounting():
    import pandas as pd

    rows, days, index = fixture()
    code = rows[0]["vendor_code"]
    signal = run(rows, days, index, end=days[141])["signals"][0]
    result = run_smc_accounting({code: pd.DataFrame(rows)}, [], {}, [signal], days, start=days[0], end=days[143])
    buys = [j for j in result["journal"] if j["kind"] == "fill" and j["side"] == "buy"]
    assert len(buys) == 1 and buys[0]["date"] == days[142]
    rejected = {**signal, "stop_reference": 95.}
    result = run_smc_accounting({code: pd.DataFrame(rows)}, [], {}, [rejected], days, start=days[0], end=days[143])
    assert result["counts"]["fills"] == 0
    assert result["counts"]["rejections"] == {"stop_distance_too_wide": 1}
    assert v1.entry_constraints(signal, days[143], 107.8)["reason"] == "not_exact_next_session"
    assert v1.entry_constraints(signal, days[142], 120.)["reason"] == "gap_above_chase_limit"


def test_protocol_prepares_without_scanning_or_mutating_baseline(monkeypatch):
    runner = module("confirmation_runner", "scripts/run_smc_confirmation_comparison.py")

    def forbidden(*args, **kwargs):
        raise AssertionError("preparation must not generate signals")

    monkeypatch.setattr(v1, "scan_symbol", forbidden)
    monkeypatch.setattr(v2, "scan_symbol", forbidden)
    protocol = runner.prepare_protocol()
    assert len(protocol["selected"]) == 100
    assert protocol["only_behavior_change"]["v2"] == v2.CONFIRMATION_RULE
    assert protocol["versions"] == ["v1", "v2"] and not protocol["parameter_search"]
    assert not protocol["read_2025_prices"]


def test_comparison_does_not_turn_unknown_valuation_into_zero_return():
    runner = module("confirmation_runner", "scripts/run_smc_confirmation_comparison.py")
    base = {"performance": None, "journal": [], "fees": 0., "modeled_slippage": 0.,
            "counts": {"entry_intents": 0, "fills": 0, "round_trips": 0, "rejections": {}},
            "final_account": {}, "first_unknown_valuation_date": "2020-01-03"}
    results = {v: {p: copy.deepcopy(base) for p in ("development", "exploratory_validation")} for v in ("v1", "v2")}
    report = runner.compare_results(results)
    row = report["periods"]["development"]
    assert row["v2"]["performance"] is None
    assert row["delta_v2_minus_v1"]["total_return_percentage_points"] is None
    json.dumps(report, allow_nan=False)
