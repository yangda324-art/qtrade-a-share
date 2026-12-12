from __future__ import annotations

import ast
import copy
import importlib.util
import inspect
from decimal import Decimal as D
from pathlib import Path

import pandas as pd
import pytest

from qtrade.backtest.smc_accounting import run_smc_accounting
from qtrade.backtest.smc_signal_funnel import Funnel, aggregate, execution_funnel, sizing_details
from qtrade.strategies import research_smc_trace as traced
from qtrade.strategies import research_smc_v2 as original

ROOT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def fixture():
    return module("funnel_fixture", "tests/test_research_smc_v2.py").fixture()


def test_trace_diff_is_observer_calls_only_not_strategy_logic():
    class StripObserver(ast.NodeTransformer):
        def visit_Expr(self, node):
            if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == "_observe":
                return None
            return self.generic_visit(node)

    first = ast.parse(inspect.getsource(original.scan_symbol))
    second = StripObserver().visit(ast.parse(inspect.getsource(traced.scan_symbol)))
    second.body[0].args.kwonlyargs.pop()
    second.body[0].args.kw_defaults.pop()
    assert ast.dump(first, include_attributes=False) == ast.dump(second, include_attributes=False)
    for name in ("RULES", "_bar", "_trend", "_week", "benchmark_regime"):
        assert getattr(traced, name) is getattr(original, name)


@pytest.mark.parametrize("fault", ["plain", "ex_date", "halt", "st", "missing", "reference", "benchmark", "invalid"])
def test_observer_preserves_signals_and_partitions_every_day(fault):
    rows, days, index = fixture()
    kw = {}
    if fault == "ex_date":
        kw["ex_dates"] = {days[141]}
    elif fault == "halt":
        rows[141]["vendor_trade_status"] = "0"
    elif fault == "st":
        rows[141]["vendor_is_st"] = "1"
    elif fault == "missing":
        rows.pop(141)
    elif fault == "reference":
        rows[141]["preclose"] -= 1
    elif fault == "benchmark":
        index.pop(141)
    elif fault == "invalid":
        rows[141]["amount"] = None
    before = copy.deepcopy((rows, index, original.RULES))
    observer = Funnel()
    scan = traced.scan_symbol(rows[0]["vendor_code"], rows, days, index, observe=observer.observe, **kw)
    assert scan == original.scan_symbol(rows[0]["vendor_code"], rows, days, index, **kw)
    record = observer.finish(scan, rows, days, None)
    out = record["periods"]["train"]
    assert sum(out["daily_destinations"].values()) == len(days)
    assert sum(out["coverage"].values()) == len(days)
    assert sum(out["trend_first_failure"].values()) == out["daily_destinations"].get("screen_filtered", 0)
    assert sum(out["sweep_first_failure"].values()) == out["daily_destinations"].get("no_sweep", 0)
    assert out["sweep_balance"].get("confirmed", 0) == len(scan["signals"])
    assert (rows, index, original.RULES) == before


def test_callback_can_mutate_received_diagnostics_but_not_scanner_context():
    rows, days, index = fixture()

    def callback(record):
        record.clear()

    assert traced.scan_symbol(rows[0]["vendor_code"], rows, days, index, observe=callback) == original.scan_symbol(
        rows[0]["vendor_code"], rows, days, index)


def test_future_prices_cannot_change_past_trace():
    rows, days, index = fixture()
    before, after = [], []
    traced.scan_symbol(rows[0]["vendor_code"], rows, days, index, observe=before.append, end=days[141])
    for r in rows[142:]:
        r["high"] *= 20
    for r in index[142:]:
        r["high"] *= 20
    traced.scan_symbol(rows[0]["vendor_code"], rows, days, index, observe=after.append, end=days[141], ex_dates={days[145]})
    assert before == after


def test_overlapping_filters_are_not_summed_as_distinct_filtered_days():
    observer = Funnel()
    observer.observe(dict(phase="trend", date="2020-01-02", pending=False, close=10., trend={},
                          reasons=("minimum_history_warmup", "weekly_trend_warmup", "activity_warmup")))
    out = observer.periods["train"]
    assert out["daily_destinations"]["screen_filtered"] == 1
    assert sum(out["trend_first_failure"].values()) == 1
    assert sum(out["trend_multiple_failures"].values()) == 3
    assert out["warmup_only_latest_reset"]["initial_dataset_start"] == 1
    observer.observe(dict(phase="trend", date="2020-01-03", pending=True, close=10., trend={}, reasons=("weekly_trend_warmup",)))
    assert out["daily_destinations"]["pending_evaluation"] == 1
    assert sum(out["trend_multiple_failures"].values()) == 3
    assert sum(out["legacy_skip_reasons"].values()) == 4


def test_post_ex_right_warmup_is_not_reported_as_missing_data():
    rows, days, index = fixture()
    observer = Funnel()
    scan = traced.scan_symbol(rows[0]["vendor_code"], rows, days, index, ex_dates={days[130]}, observe=observer.observe)
    out = observer.finish(scan, rows, days, None)["periods"]["train"]
    assert out["coverage"] == {"present": len(days)}
    assert out["weekly_warmup_latest_reset"]["ex_right_structure_reset"] > 0
    assert out["daily_destinations"]["reset:ex_right_structure_reset"] == 1


@pytest.mark.parametrize("delisted", [None, "2020-01-02"])
def test_missing_bars_are_classified_using_delisting_not_assumed_collectible(delisted):
    rows, days, index = fixture()
    rows.pop()
    observer = Funnel()
    scan = traced.scan_symbol(rows[0]["vendor_code"], rows, days, index, observe=observer.observe)
    out = observer.finish(scan, rows, days, delisted)["periods"]["train"]
    assert out["coverage"]["post_delisting_missing" if delisted else "unexplained_missing"] == 1


def test_cross_year_sweep_balances_include_carry_and_total_does_not_double_count():
    observer = Funnel()
    days = ["2022-12-30", "2023-01-03"]
    observer.observe(dict(phase="sweep", date=days[0], checks={"positive_atr": True}))
    observer.observe(dict(phase="trend", date=days[1], pending=True, close=10., trend={}, reasons=()))
    scan = dict(code="sh.600000", events=[dict(kind="sweep", date=days[0]),
                    dict(kind="confirmed", date=days[1], sweep_date=days[0])],
                signals=[dict(confirmed_on=days[1])], skip_reason_counts={}, pending_at_end=None)
    record = observer.finish(scan, [dict(session_date=d) for d in days], days, None)
    assert record["periods"]["train"]["sweep_balance"]["closing_pending"] == 1
    assert record["periods"]["validation"]["sweep_balance"]["opening_pending"] == 1
    total = aggregate([record])["all"]["sweep_balance"]
    assert total["created"] == total["confirmed"] == 1
    assert total["opening_pending"] == total["closing_pending"] == 0


def test_trace_reconciliation_rejects_missing_observations():
    rows, days, index = fixture()
    scan = original.scan_symbol(rows[0]["vendor_code"], rows, days, index)
    with pytest.raises(ValueError, match="Daily funnel"):
        Funnel().finish(scan, rows, days, None)


@pytest.mark.parametrize("mode", ["stop", "T1", "partial", "profit", "open"])
def test_archived_execution_links_buy_counts_and_separates_sell_retries(mode):
    f = module("entry_fixtures", "tests/test_smc_trade_review.py")
    result, scans, by_day = f.fixture(mode)
    saved = dict(accounting=result, intents=scans[0]["signals"])
    before = copy.deepcopy((saved, by_day))
    out = execution_funnel(saved, f.DAYS, by_day, {})
    assert out["signals"] == 1 and out["entry_status"] == {"filled": 1}
    assert not out["buy_rejections"]
    assert out["account_reconciled_days"] == 6
    assert out["completed_trades"] == (0 if mode == "open" else 1)
    if mode == "T1":
        assert out["sell_failures"] == {"T1_or_bonus_listing_lock": 1}
    assert (saved, by_day) == before


@pytest.mark.parametrize("reason", ["stop", "lot", "boundary"])
def test_rejected_and_boundary_intents_are_not_missing_signals(reason):
    f = module("entry_fixtures", "tests/test_smc_trade_review.py")
    _, scans, by_day = f.fixture("open")
    intent = scans[0]["signals"][0]
    if reason == "stop":
        intent["stop_reference"] = 8.
    elif reason == "lot":
        for rows in by_day.values():
            for r in rows.values():
                for k in ("open", "close", "low", "high", "preclose"):
                    r[k] *= 100
        intent.update(confirmation_close=1000., confirmation_atr14=100., stop_reference=950.)
    else:
        intent.update(confirmed_on=f.DAYS[-1], earliest_entry_session=None)
    frames = {f.CODE: pd.DataFrame([by_day[d][f.CODE] for d in f.DAYS])}
    result = run_smc_accounting(frames, [], {}, [intent], f.DAYS, start=f.DAYS[0], end=f.DAYS[-1])
    out = execution_funnel(dict(accounting=result, intents=[intent]), f.DAYS, by_day, {})
    assert out["signals"] == 1 and out["completed_trades"] == 0
    r = out["entry_records"][0]
    if reason == "lot":
        assert r["reason"] == "risk_cash_lot_or_prior_volume_limit"
        assert r["sizing"]["binding_caps"] == ["risk_budget"]
        assert r["sizing"]["quantity_after_fee_check"] == 0
    elif reason == "stop":
        assert r["reason"] == "stop_distance_too_wide" and r["stop_fraction"] > .08
    else:
        assert r["status"] == "period_boundary" and not out["buy_rejections"]


@pytest.mark.parametrize("fault", ["unknown", "action", "nav", "orphan"])
def test_unsupported_or_mismatched_accounts_are_not_guessed(fault):
    f = module("entry_fixtures", "tests/test_smc_trade_review.py")
    raw, scans, by_day = f.fixture()
    if fault == "unknown":
        raw["performance"] = None
    elif fault == "action":
        raw["journal"].append(dict(kind="dividend_paid"))
    elif fault == "nav":
        raw["daily_accounts"][-1]["cash"] += 1
    else:
        scans[0]["signals"].clear()
    with pytest.raises(ValueError):
        execution_funnel(dict(accounting=raw, intents=scans[0]["signals"]), f.DAYS, by_day, {})


@pytest.mark.parametrize("case", ["risk", "cash", "volume", "fees", "star"])
def test_composite_sizing_rejection_is_explained_by_fixed_cap_and_lot_rules(case):
    code, price, stop, cash, cap = "sh.600000", D(10), D(9.5), D(100000), 100000
    if case == "risk":
        price, stop = D(1000), D(950)
    elif case == "cash":
        cash = D(999)
    elif case == "volume":
        cap = 99
    elif case == "fees":
        cash = D(1000)
    else:
        code, cap = "sh.688001", 199
    detail = sizing_details(code, price, stop, D(100000), cash, cap, "2024-01-02")
    assert detail["quantity_after_fee_check"] == 0
    if case == "fees":
        assert detail["quantity_before_fee_check"] == 100 and not detail["individually_below_legal_lot"]
    elif case in {"volume", "star"}:
        assert "prior_volume" in detail["individually_below_legal_lot"]


def test_preparation_never_scans_or_backtests(monkeypatch):
    import qtrade.backtest.smc_accounting as engine

    def forbidden(*a, **kw):
        raise AssertionError("Preparation must not run strategy or accounting")
    monkeypatch.setattr(engine, "run_smc_accounting", forbidden)
    monkeypatch.setattr(traced, "scan_symbol", forbidden)
    monkeypatch.setattr(original, "scan_symbol", forbidden)
    p = module("funnel_runner", "scripts/study_smc_signal_funnel.py").prepare_protocol()
    assert p["account_backtests"] == 0 and not p["parameter_search"] and not p["strategy_changes"]
