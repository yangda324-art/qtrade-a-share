from __future__ import annotations

import ast
import copy
import importlib.util
import inspect
import json
from dataclasses import FrozenInstanceError, asdict
from pathlib import Path

import pandas as pd
import pytest

from qtrade.backtest.smc_accounting import run_smc_accounting
from qtrade.backtest.smc_parameter_search import (
    MIN_TRADES,
    PERIODS,
    choose,
    rank,
    shortlist,
    summarize,
)
from qtrade.data import research_smc_search_inputs as inputs
from qtrade.data.research_smc_inputs import SOURCES, STUDY, file_hash
from qtrade.strategies import research_smc_parameters as search
from qtrade.strategies import research_smc_v2 as original

ROOT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def runner():
    return module("search_runner", "scripts/run_smc_parameter_search.py")


def fixture():
    return module("parameter_fixtures", "tests/test_research_smc_v2.py").fixture()


def test_only_two_registered_expressions_differ_from_frozen_scanner():
    class Normalize(ast.NodeTransformer):
        def visit_Attribute(self, node):
            if isinstance(node.value, ast.Name) and node.value.id == "parameters":
                return ast.Subscript(value=ast.Name(id="RULES", ctx=ast.Load()),
                                     slice=ast.Constant(value=node.attr), ctx=ast.Load())
            return self.generic_visit(node)

    a = ast.parse(inspect.getsource(original.scan_symbol))
    b = Normalize().visit(ast.parse(inspect.getsource(search.scan_symbol)))
    b.body[0].args.kwonlyargs.pop()
    b.body[0].args.kw_defaults.pop()
    a.body[0].body.pop(0)
    b.body[0].body.pop(0)
    assert ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False)
    assert search.RULES is original.RULES


@pytest.mark.parametrize("params", search.GRID)
def test_grid_is_causal_and_never_mutates_inputs_or_original_rules(params):
    rows, days, benchmark = fixture()
    before = copy.deepcopy((rows, benchmark, search.RULES))
    result = search.scan_symbol(rows[0]["vendor_code"], rows, days, benchmark, parameters=params, end=days[141])
    assert (rows, benchmark, search.RULES) == before
    if params == search.BASELINE:
        assert result == original.scan_symbol(rows[0]["vendor_code"], rows, days, benchmark, end=days[141])
    signal = result["signals"][0]
    assert signal["stop_reference"] == pytest.approx(signal["sweep_low"] - params.stop_atr_buffer * signal["confirmation_atr14"])
    assert signal["earliest_entry_session"] == days[142]
    for row in rows[142:]:
        for key in ("open", "high", "low", "close", "preclose"):
            row[key] *= 20
    for row in benchmark[142:]:
        row["close"] *= 20
    changed = search.scan_symbol(rows[0]["vendor_code"], rows, days, benchmark, parameters=params,
                                 end=days[141], ex_dates={days[150]})
    assert result == changed


@pytest.mark.parametrize("offset,deadline,confirmed", [(3, 3, True), (4, 3, False), (5, 5, True), (6, 5, False)])
def test_deadline_includes_exact_last_allowed_session(offset, deadline, confirmed):
    rows, days, benchmark = fixture()
    for i in range(141, 147):
        rows[i].update(open=107., close=107.1, low=106.5, high=107.4)
    rows[140 + offset].update(close=107.9, high=108.)
    for a, b in zip(rows, rows[1:], strict=False):
        b["preclose"] = a["close"]
    result = search.scan_symbol(rows[0]["vendor_code"], rows, days, benchmark,
                                 parameters=search.Parameters(deadline, .5), end=days[146])
    assert bool(result["signals"]) == confirmed


@pytest.mark.parametrize("deadline,buffer", [(True, .5), (3., .5), (4, .5), (0, .5),
                                            (5, 1.), (5, True), (5, float("nan")), (5, float("inf")), (5, "0.5")])
def test_unregistered_and_ambiguous_parameters_rejected(deadline, buffer):
    with pytest.raises(ValueError):
        search.Parameters(deadline, buffer)


def test_parameters_are_immutable_and_grid_is_six_unique_cases():
    assert len({p.key for p in search.GRID}) == 6
    with pytest.raises(FrozenInstanceError):
        search.BASELINE.stop_atr_buffer = .25


def raw_result(ret=.01, trades=4, drawdown=-.02, turnover=.3):
    return dict(performance=dict(total_return=ret, max_drawdown=drawdown, turnover=turnover),
                first_unknown_valuation_date=None, counts=dict(round_trips=trades),
                fees=10., modeled_slippage=5., final_account=dict(positions=[]))


def training():
    return {p.key: summarize(raw_result(i / 1000), "train") for i, p in enumerate(search.GRID)}


@pytest.mark.parametrize("fault", ["unknown", "none", "nan", "infinite", "missing", "no_trades"])
def test_unknown_and_cash_only_results_do_not_win_ranking(fault):
    raw = raw_result(ret=999.)
    if fault == "unknown":
        raw["first_unknown_valuation_date"] = "2021-01-04"
    elif fault == "none":
        raw["performance"] = None
    elif fault == "no_trades":
        raw["counts"]["round_trips"] = 0
    elif fault == "missing":
        raw["performance"].pop("turnover")
    else:
        raw["performance"]["total_return"] = float("nan" if fault == "nan" else "inf")
    bad = summarize(raw, "train")
    assert bad["ranking_exclusions"] and not bad["sample_sufficient"]
    assert rank({"d3_b25": bad, "d5_b50": summarize(raw_result(), "train")}) == ["d5_b50"]


def test_ranking_ties_use_drawdown_turnover_then_baseline_not_iteration_order():
    rows = {p.key: summarize(raw_result(), "train") for p in reversed(search.GRID)}
    assert rank(rows)[0] == search.BASELINE.key
    rows["d3_b25"] = summarize(raw_result(drawdown=-.001), "train")
    rows["d5_b25"] = summarize(raw_result(drawdown=-.001, turnover=.1), "train")
    assert rank(rows)[:2] == ["d5_b25", "d3_b25"]


def test_validation_cannot_choose_outside_training_shortlist_or_promote_small_sample():
    train = training()
    picked = shortlist(train)
    assert picked == ["d5_b75", "d5_b50"]
    val = {key: summarize(raw_result(.02 if key == picked[0] else .03), "validation") for key in picked}
    result = choose(train, val)
    assert result["nominee"] == "d5_b50"
    assert not result["train_validation_sample_sufficient"] and not result["promote_strategy"]
    with pytest.raises(ValueError):
        choose(train, val | {"d3_b25": summarize(raw_result(.9), "validation")})
    with pytest.raises(ValueError):
        shortlist({"d5_b50": train["d5_b50"]})


def test_no_rankable_nominee_does_not_force_an_arbitrary_winner():
    train = {p.key: summarize(raw_result(trades=0), "train") for p in search.GRID}
    val = {search.BASELINE.key: summarize(raw_result(trades=0), "validation")}
    assert choose(train, val)["nominee"] is None


@pytest.mark.parametrize("stage", PERIODS)
def test_sample_flags_are_not_profit_or_statistical_significance_claims(stage):
    assert not summarize(raw_result(trades=MIN_TRADES[stage]-1), stage)["sample_sufficient"]
    assert summarize(raw_result(ret=-.2, trades=MIN_TRADES[stage]), stage)["sample_sufficient"]


def save_stage(folder, stage, rows):
    r = runner()
    writer = r.module("test_writer", "scripts/run_smc_backtest.py")
    target = folder / stage
    target.mkdir()
    hashes, summaries = {}, {}
    for key, raw in rows.items():
        path = target / f"{key}.json"
        raw["period"] = PERIODS[stage]
        params = next(p for p in search.GRID if p.key == key)
        writer.write_new(path, {"accounting": raw, "parameters": asdict(params)})
        hashes[key] = file_hash(path)
        summaries[key] = summarize(raw, stage)
    writer.write_new(target / "stage.json", dict(stage=stage, period=PERIODS[stage], protocol_sha256="test",
                                                 rows=summaries, result_sha256=hashes))


def locked_folder(tmp_path):
    r = runner()
    save_stage(tmp_path, "train", {p.key: raw_result(i/1000) for i, p in enumerate(search.GRID)})
    candidates = r.stage_candidates(tmp_path, "validation", "test")
    save_stage(tmp_path, "validation", {key: raw_result(.05 if key == "d5_b75" else .01) for key in candidates})
    lock = r.selection_lock(tmp_path, "test")
    (tmp_path / "selection_lock.json").write_text(json.dumps(lock))
    return r


def test_test_runs_only_locked_nominee_and_baseline_never_ranks_test_returns(tmp_path):
    r = locked_folder(tmp_path)
    assert r.stage_candidates(tmp_path, "test", "test") == ["d5_b50", "d5_b75"]
    (tmp_path / "test").mkdir()
    (tmp_path / "test/stage.json").write_text("not even valid JSON: selection must never open this")
    assert r.stage_candidates(tmp_path, "test", "test") == ["d5_b50", "d5_b75"]


@pytest.mark.parametrize("target", ["lock", "train_result", "validation_result", "summary", "protocol"])
def test_mutated_selection_or_antecedents_fail_closed_before_test(tmp_path, target):
    r = locked_folder(tmp_path)
    if target == "lock":
        path = tmp_path / "selection_lock.json"
        value = json.loads(path.read_bytes())
        value["nominee"] = "d3_b25"
        path.write_text(json.dumps(value))
    elif target in {"train_result", "validation_result"}:
        path = tmp_path / target.removesuffix("_result") / "d5_b50.json"
        path.write_text(path.read_text() + " ")
    elif target == "summary":
        path = tmp_path / "train/stage.json"
        value = json.loads(path.read_bytes())
        value["rows"]["d5_b50"]["performance"]["total_return"] = 99
        path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        r.stage_candidates(tmp_path, "test", "changed" if target == "protocol" else "test")


def test_test_requires_lock_and_validation_requires_training(tmp_path):
    r = runner()
    with pytest.raises(FileNotFoundError):
        r.stage_candidates(tmp_path, "validation", "test")
    r = locked_folder(tmp_path)
    (tmp_path / "selection_lock.json").unlink()
    with pytest.raises(FileNotFoundError):
        r.stage_candidates(tmp_path, "test", "test")


def test_protocol_preparation_does_not_read_prices_or_evaluate(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("prepare must only fingerprint, not decode/evaluate prices")
    monkeypatch.setattr(inputs, "load_prefix", forbidden)
    monkeypatch.setattr(search, "scan_symbol", forbidden)
    monkeypatch.setattr(pd, "read_parquet", forbidden)
    p = runner().prepare_protocol()
    assert len(p["selected"]) == 100 and len(p["grid"]) == 6
    assert p["periods"] == PERIODS and p["budget"]["max_backtests"] == 11
    assert not p["independent_out_of_sample"] and not p["read_2025_prices"]


@pytest.fixture
def prefix_fixture(tmp_path, monkeypatch):
    days = [d for period in PERIODS.values() for d in period]
    records = []
    for i in range(100):
        code = f"sh.{600000+i}"
        path = tmp_path / STUDY / f"normalization_v1/bars/{code}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([dict(vendor_code=code, adjustflag="3", session_date=d, close=i+1) for d in days]).to_parquet(path)
        records.append(dict(code=code, file=f"bars/{code}.parquet", file_sha256=file_hash(path), rows=len(days)))
    values = {k: {} for k in SOURCES}
    values["bars"] = dict(records=records)
    values["events"] = [dict(code="sh.600000", record_date="2022-12-30", ex_date="2023-01-03", cash_pay_date="2023-01-03"),
                        dict(code="sh.600000", record_date="2024-01-02", ex_date="2024-01-03")]
    for key, path in SOURCES.items():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(values[key]))
    target = tmp_path / SOURCES["benchmarks"]
    target.write_text(json.dumps(dict(review_sha256=file_hash(tmp_path / SOURCES["benchmark_review"]),
                                     series=dict(sh000300=[dict(date=d, close=1.) for d in days]))))
    hashes = {k: file_hash(tmp_path / p) for k, p in SOURCES.items()}
    audit = tmp_path / inputs.EVENT_AUDIT
    audit.parent.mkdir(parents=True)
    audit.write_text(json.dumps(dict(blockers=[], input_sha256={"bars": hashes["bars"]},
                                     delistings={"sh.600001": "2023-01-03"})))
    protocol = dict(input_sha256=hashes, event_audit_sha256=file_hash(audit), periods=PERIODS,
                    selected=[dict(code=r["code"], sha256=r["file_sha256"]) for r in records])
    monkeypatch.setattr(inputs, "calendar_sessions", lambda c: days)
    return tmp_path, protocol


def test_prefix_loader_does_not_return_future_prices_or_drop_recorded_unpaid_claims(prefix_fixture):
    root, protocol = prefix_fixture
    frames, events, delistings, days, index = inputs.load_prefix(root, protocol, "train")
    assert len(frames) == 100 and sum(len(f) for f in frames.values()) == 200
    assert all(f.session_date.max() == "2022-12-30" for f in frames.values())
    assert [e["record_date"] for e in events] == ["2022-12-30"]
    assert events[0]["cash_pay_date"] > PERIODS["train"][1]
    assert delistings == {} and all(r["date"] <= "2022-12-30" for r in index)
    # Exchange dates are not future prices; they preserve next-session semantics.
    assert days[-1] == "2024-12-31"
    frames, _, delistings, _, _ = inputs.load_prefix(root, protocol, "test")
    assert len(frames) == 100 and delistings == {"sh.600001": "2023-01-03"}


@pytest.mark.parametrize("fault", ["bar", "events", "audit", "cohort"])
def test_prefix_loader_rejects_fingerprint_or_universe_changes(prefix_fixture, fault):
    root, p = prefix_fixture
    if fault == "cohort":
        p["selected"].pop()
    else:
        path = (root / STUDY / "normalization_v1/bars/sh.600000.parquet" if fault == "bar" else
                root / (inputs.EVENT_AUDIT if fault == "audit" else SOURCES["events"]))
        path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        inputs.load_prefix(root, p, "train")


def test_accounting_cannot_borrow_next_split_fill_or_carry_training_position():
    f = module("parameter_accounting_fixtures", "tests/test_smc_profit_protection.py")
    rows, days, code = f.rows(), f.DAYS, f.CODE
    signal = dict(code=code, confirmed_on=days[0], earliest_entry_session=days[1], confirmation_close=10.,
                  confirmation_atr14=1., stop_reference=9.5, kind="historical_research_intent_not_order")
    frames = {code: pd.DataFrame(rows)}
    train = run_smc_accounting(frames, [], {}, [signal], days, start=days[0], end=days[1])
    assert train["final_account"]["positions"] and train["counts"]["round_trips"] == 0
    assert train["daily_accounts"][-1]["date"] == days[1]
    val = run_smc_accounting(frames, [], {}, [signal], days, start=days[2], end=days[-1])
    assert val["final_account"]["cash"] == 100000 and not val["final_account"]["positions"]
    assert val["counts"]["fills"] == 0
    boundary = dict(signal, confirmed_on=days[1], earliest_entry_session=days[2])
    train = run_smc_accounting(frames, [], {}, [boundary], days, start=days[0], end=days[1])
    assert train["counts"]["fills"] == 0
    rows[-1].update(high=999., low=1.)
    other = run_smc_accounting({code: pd.DataFrame(rows)}, [], {}, [boundary], days, start=days[0], end=days[1])
    assert train == other
