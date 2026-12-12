from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

from qtrade.backtest.smc_parameter_search import PERIODS
from qtrade.backtest.smc_v3_comparison import ADOPTION_RULES, decide, reconcile_cycles, result_row

ROOT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def passing():
    return {p: {v: {"performance": {"total_return": .01 if v == "v2" else .02, "max_drawdown": -.02},
                    "unknown_since": None, "completed_trades": 10}
                for v in ("v2", "v3")} for p in PERIODS}


def test_adoption_requires_every_frozen_gate_and_never_switches_production():
    rows = passing()
    before = copy.deepcopy(rows)
    result = decide(rows)
    assert result["decision"] == "adopt_as_research_candidate"
    assert result["combined_completed_trades"] == 20
    assert not result["production_switched"] and not result["independent_out_of_sample"]
    assert not result["additional_candidate_authorized"]
    assert rows == before


@pytest.mark.parametrize("fault", ["loss", "flat", "equal_baseline", "drawdown", "few_each", "few_total",
                                   "unknown_v3", "unknown_v2", "unknown_train", "nan", "infinite"])
def test_failures_are_a_definite_nonadoption_not_a_new_search(fault):
    rows = passing()
    candidate = rows["validation"]["v3"]
    if fault == "loss":
        candidate["performance"]["total_return"] = -.01
    elif fault == "flat":
        candidate["performance"]["total_return"] = 0.
    elif fault == "equal_baseline":
        candidate["performance"]["total_return"] = .01
    elif fault == "drawdown":
        candidate["performance"]["max_drawdown"] = -.021
    elif fault == "few_each":
        candidate["completed_trades"] = 4
        rows["test"]["v3"]["completed_trades"] = 30
    elif fault == "few_total":
        candidate["completed_trades"] = 9
    elif fault in {"unknown_v3", "unknown_v2"}:
        rows["validation"][fault[-2:]]["performance"] = None
    elif fault == "unknown_train":
        rows["train"]["v3"]["unknown_since"] = "2021-01-04"
    elif fault == "nan":
        candidate["performance"]["total_return"] = float("nan")
    else:
        candidate["performance"]["max_drawdown"] = float("inf")
    out = decide(rows)
    assert out["decision"] == "do_not_adopt" and out["failed_gates"]
    assert not out["additional_candidate_authorized"]
    json.dumps(out, allow_nan=False)


def test_tiny_floating_noise_is_not_a_win_and_extra_periods_are_rejected():
    rows = passing()
    rows["test"]["v3"]["performance"]["total_return"] = .01 + 1e-13
    assert decide(rows)["decision"] == "do_not_adopt"
    rows["extra"] = rows["test"]
    with pytest.raises(ValueError):
        decide(rows)


@pytest.mark.parametrize("scenario", ["plain", "stop", "bonus", "cash", "delist", "coordinate", "fraction"])
def test_cycle_replay_supports_old_accounting_and_retains_unknowns(scenario):
    fixture = module("v3_account_fixture", "tests/test_smc_accounting.py")
    rows = [fixture.bar(d) for d in fixture.DAYS]
    events, delistings = [], {}
    if scenario == "stop":
        rows[1]["low"] = 9.4
    elif scenario in {"bonus", "cash", "fraction"}:
        amount = 1. if scenario == "cash" else 0.
        capital = 0. if scenario == "cash" else .001 if scenario == "fraction" else .1
        events = [fixture.event(cash_per_share_before_tax=amount, capitalization_per_share=capital,
                                bonus_listing_date=None if scenario == "cash" else fixture.DAYS[4])]
        price = 9. if scenario == "cash" else 9.99 if scenario == "fraction" else 9.09
        for i in range(2, len(rows)):
            rows[i].update(open=price, close=price, high=price+.1, low=price-.1, preclose=price)
    elif scenario == "delist":
        delistings = {fixture.CODE: fixture.DAYS[2]}
    else:
        if scenario == "coordinate":
            rows[2]["preclose"] = 9.8
    result = fixture.run(rows=rows, events=events, delistings=delistings)
    by_day = {r["session_date"]: {fixture.CODE: r} for r in rows}
    before = copy.deepcopy(result)
    replay = reconcile_cycles(result, events, fixture.DAYS, by_day, delistings)
    summary = result_row(result, replay)
    assert result == before and replay["reconciled_sessions"] == len(fixture.DAYS)
    if scenario == "stop":
        assert replay["mean_completed_holding_sessions"] == 2 and summary["completed_trades"] == 1
    else:
        assert replay["mean_completed_holding_sessions"] is None and replay["open_cycles"] == 1
    if scenario in {"delist", "coordinate", "fraction"}:
        assert summary["performance"] is None and summary["unknown_since"]


@pytest.mark.parametrize("fault", ["fee", "cash", "position", "pnl", "calendar", "unknown", "final"])
def test_reconciliation_rejects_tampered_audit_records(fault):
    fixture = module("v3_tamper_fixture", "tests/test_smc_accounting.py")
    rows = [fixture.bar(d) for d in fixture.DAYS]
    rows[1]["low"] = 9.4
    result = fixture.run(rows=rows)
    if fault == "fee":
        result["journal"][0]["fee"] = "0"
    elif fault == "cash":
        result["daily_accounts"][1]["cash"] += 1
    elif fault == "position":
        result["daily_accounts"][1]["positions"][0]["quantity"] += 1
    elif fault == "pnl":
        result["completed_trade_pnls"][0] += 1
    elif fault == "calendar":
        result["daily_accounts"].pop(0)
    elif fault == "unknown":
        result["daily_accounts"][1]["unknown_claims"].append({"status": "invented"})
    else:
        result["final_account"] = {}
    with pytest.raises(ValueError):
        reconcile_cycles(result, [], fixture.DAYS, {r["session_date"]: {fixture.CODE: r} for r in rows}, {})


def test_preparation_freezes_one_candidate_without_running_strategy_or_accounting(monkeypatch):
    import qtrade.backtest.smc_accounting as ledger
    import qtrade.strategies.research_smc_v3 as strategy

    def forbidden(*args, **kw):
        raise AssertionError("Preparation must not compute strategy results")

    monkeypatch.setattr(ledger, "run_smc_accounting", forbidden)
    monkeypatch.setattr(strategy, "scan_symbol", forbidden)
    runner = module("v3_preparation", "scripts/run_smc_v3_comparison.py")
    protocol = runner.prepare_protocol()
    assert protocol["versions"] == ["v2", "v3"] and protocol["adoption_rules"] == ADOPTION_RULES
    assert protocol["budget"]["account_backtests"] == 6 and not protocol["parameter_search"]
    assert not protocol["production_switched"] and protocol["llm_calls"] == protocol["network_calls"] == 0


@pytest.mark.parametrize("kind", ["memory", "case_time", "command_time"])
def test_resource_budgets_fail_closed(monkeypatch, kind):
    runner = module("v3_budget", "scripts/run_smc_v3_comparison.py")
    budget = runner.RunBudget()
    if kind == "memory":
        monkeypatch.setattr(runner, "peak_rss_mib", lambda: 1025.)
    elif kind == "case_time":
        budget.case_deadline = runner.time.monotonic() - 1
    else:
        budget.started -= 301
    with pytest.raises(RuntimeError, match="budget exceeded"):
        budget.check()
