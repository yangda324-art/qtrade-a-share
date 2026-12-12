"""The fixed comparison must not refresh data, see holdout prices or hide gaps."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.reversal_portfolio import (
    portfolio_diagnostic_to_markdown,
    run_reversal_portfolio_diagnostic,
)
from qtrade.data.research_audit import audit_daily_cache
from qtrade.data.research_snapshot import research_sessions

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "research/short_term_reversal"


@pytest.fixture
def study():
    plan = json.loads((STUDY / "plan.json").read_text())
    plan["symbols"] = plan["symbols"][:6]
    plan["data_start"], plan["data_end"] = "2024-01-01", "2024-06-30"
    plan["periods"] = {
        "train": {"start": "2024-01-01", "end": "2024-03-31"},
        "validation": {"start": "2024-04-01", "end": "2024-05-31"},
        "reserved_test": {"start": "2024-06-01", "end": "2024-06-30"},
    }
    sessions = research_sessions(json.loads((STUDY / "exchange_calendar.json").read_text()),
                                 start=date(2024, 1, 1), end=date(2024, 6, 30))
    frames = {}
    for i, symbol in enumerate(plan["symbols"]):
        rng = np.random.default_rng(i)
        close = 10 * np.exp(np.cumsum(rng.normal(0, .01, len(sessions))))
        frames[symbol] = pd.DataFrame({
            "date": sessions, "close": close, "open": close * .999,
            "high": close * 1.01, "low": close * .99, "volume": 1000., "amount": close * 1000,
            "symbol": symbol, "adjust": "qfq",
        })
    return dict(plan=plan, protocol=json.loads((STUDY / "portfolio_protocol.json").read_text()),
                sessions=sessions, frames=frames)


def test_fixed_comparison_is_offline_and_costs_apply_to_both_portfolios(study, monkeypatch):
    from qtrade.data.loader import DataLoader

    def forbidden(*args, **kwargs):
        raise AssertionError("must not use production loader")

    monkeypatch.setattr(DataLoader, "get_daily_bars", forbidden)
    before = {s: f.copy() for s, f in study["frames"].items()}
    report = run_reversal_portfolio_diagnostic(**study)
    for symbol, frame in before.items():
        pd.testing.assert_frame_equal(frame, study["frames"][symbol])
    assert not report["reserved_test_evaluated"]
    assert not report["tradability_verified"]
    assert not report["adjustment_independently_verified"]
    for name, part in report["periods"].items():
        rows = part["scenarios"]
        assert [r["cost_bps"] for r in rows] == [0, 10, 30]
        for leg in ("strategy", "equal_weight"):
            returns = [r[leg]["metrics"]["total_return"] for r in rows]
            assert returns[0] > returns[1] > returns[2]
            assert rows[0][leg]["gross_turnover_weight_sum"] == pytest.approx(rows[2][leg]["gross_turnover_weight_sum"])
            for row in rows:
                stats = row[leg]
                assert stats["last_valuation"] <= study["plan"]["periods"][name]["end"]
                assert stats["first_signal"] < stats["first_execution"]
                assert stats["metrics"]["n_trades"] is None
                assert stats["metrics"]["win_rate"] is None
    assert "NOT an executable-profit claim" in portfolio_diagnostic_to_markdown(report)
    json.dumps(report, allow_nan=False)


def test_holdout_poison_cannot_change_results(study):
    first = run_reversal_portfolio_diagnostic(**study)
    for frame in study["frames"].values():
        frame.loc[frame.date >= "2024-06-01", ["open", "close", "high", "low", "volume"]] = np.nan
    assert run_reversal_portfolio_diagnostic(**study) == first


def test_validation_changes_do_not_change_training(study):
    first = run_reversal_portfolio_diagnostic(**study)
    for frame in study["frames"].values():
        frame.loc[frame.date >= "2024-04-01", ["open", "close", "high", "low"]] *= 1.5
    second = run_reversal_portfolio_diagnostic(**study)
    assert first["periods"]["train"] == second["periods"]["train"]


@pytest.mark.parametrize("change", ["one_gap", "shared_gap", "zero_volume", "bad_open"])
def test_incomplete_data_stops_entire_study_not_survivor_filter(study, change):
    symbol = study["plan"]["symbols"][0]
    if change == "one_gap":
        study["frames"][symbol] = study["frames"][symbol].drop(index=15)
    elif change == "shared_gap":
        study["frames"] = {s: f.drop(index=15) for s, f in study["frames"].items()}
    elif change == "zero_volume":
        study["frames"][symbol].loc[15, "volume"] = 0
    else:
        study["frames"][symbol].loc[15, "open"] = np.nan
    with pytest.raises(ValueError, match="incomplete calendar|invalid study input"):
        run_reversal_portfolio_diagnostic(**study)


def test_protocol_rejects_tuning_or_holdout(study):
    for name, value in (("direction", "high"), ("periods", ["reserved_test"]),
                        ("cost_bps_per_gross_notional", [0, 1]), ("rebalance_offset", 1)):
        changed = copy.deepcopy(study)
        changed["protocol"][name] = value
        with pytest.raises(ValueError, match="unsupported portfolio protocol"):
            run_reversal_portfolio_diagnostic(**changed)


def test_runner_uses_temp_snapshots_and_stdout_only(study, tmp_path):
    for symbol, frame in study["frames"].items():
        directory = tmp_path / "bars" / symbol / "daily"
        directory.mkdir(parents=True)
        frame.to_parquet(directory / "qfq.parquet", index=False)
    plan = study["plan"]
    audit = audit_daily_cache(cache_dir=tmp_path, symbols=plan["symbols"],
                              start=date(2024, 1, 1), end=date(2024, 6, 30))
    for name, content in (("plan.json", plan), ("portfolio_protocol.json", study["protocol"]),
                          (plan["data_snapshot"], audit)):
        (tmp_path / name).write_text(json.dumps(content))
    (tmp_path / "exchange_calendar.json").write_bytes((STUDY / "exchange_calendar.json").read_bytes())
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.rglob("*") if p.is_file()}
    result = subprocess.run([
        sys.executable, str(ROOT / "scripts/run_reversal_portfolio.py"),
        "--plan", str(tmp_path / "plan.json"), "--cache-dir", str(tmp_path),
    ], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["reserved_test_evaluated"] is False
    assert set(report["periods"]) == {"train", "validation"}
    assert "protocol" in report["reproducibility"]["input_sha256"]
    after = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.rglob("*") if p.is_file()}
    assert after == before


def test_lazy_public_exports_preserve_existing_api():
    from qtrade import backtest, data, risk
    from qtrade.backtest.engine import BACKTEST_METRICS_MODEL, BacktestEngine, BacktestResult
    from qtrade.backtest.metrics import BACKTEST_METRICS_MODEL as METRICS_MODEL
    from qtrade.data.loader import DataLoader, get_loader
    from qtrade.risk.engine import RiskDecision, RiskEngine

    assert backtest.BacktestEngine is BacktestEngine
    assert backtest.BacktestResult is BacktestResult
    assert data.DataLoader is DataLoader
    assert data.get_loader is get_loader
    assert risk.RiskEngine is RiskEngine
    assert risk.RiskDecision is RiskDecision
    assert BACKTEST_METRICS_MODEL == METRICS_MODEL
    for module in (backtest, data, risk):
        with pytest.raises(AttributeError):
            _ = module.not_an_export
