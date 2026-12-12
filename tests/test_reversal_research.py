"""Frozen reversal protocol: no look-ahead, no silent refresh, no held-out metrics."""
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

from qtrade.backtest.reversal_research import (
    run_reversal_diagnostics,
    validate_reversal_plan,
)
from qtrade.data.research_audit import audit_daily_cache
from qtrade.data.research_snapshot import load_frozen_daily_bars, research_sessions

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "research/short_term_reversal"


def _plan():
    plan = json.loads((STUDY / "plan.json").read_text())
    plan["symbols"] = ["000001.SZ", "000333.SZ", "600031.SH", "600036.SH", "600519.SH"]
    plan["data_start"] = "2024-01-01"
    plan["data_end"] = "2024-06-30"
    plan["periods"] = {
        "train": {"start": "2024-01-01", "end": "2024-03-31"},
        "validation": {"start": "2024-04-01", "end": "2024-05-31"},
        "reserved_test": {"start": "2024-06-01", "end": "2024-06-30"},
    }
    return plan


def _inputs(plan):
    calendar = json.loads((STUDY / "exchange_calendar.json").read_text())
    sessions = research_sessions(
        calendar, start=date.fromisoformat(plan["data_start"]), end=date.fromisoformat(plan["data_end"]),
    )
    frames = {}
    for i, symbol in enumerate(plan["symbols"]):
        rng = np.random.default_rng(i)
        close = 10 * np.exp(np.cumsum(rng.normal(0, .01, len(sessions))))
        frames[symbol] = pd.DataFrame({
            "date": sessions, "close": close, "open": close,
            "high": close * 1.01, "low": close * .99, "volume": 1000., "amount": close * 1000,
            "symbol": symbol, "adjust": "qfq",
        })
    return sessions, frames


def test_calendar_matches_exchange_counts_and_special_cny_closure():
    calendar = json.loads((STUDY / "exchange_calendar.json").read_text())
    sessions = research_sessions(calendar, start=date(2023, 1, 1), end=date(2025, 12, 31))
    assert {y: int((sessions.year == y).sum()) for y in (2023, 2024, 2025)} == {2023: 242, 2024: 242, 2025: 243}
    assert pd.Timestamp("2024-02-09") not in sessions
    assert pd.Timestamp("2024-02-08") in sessions
    assert pd.Timestamp("2024-02-19") in sessions
    assert (sessions.weekday < 5).all()
    with pytest.raises(ValueError, match="no verified"):
        research_sessions(calendar, start=date(2026, 1, 1), end=date(2026, 1, 10))
    calendar["years"]["2024"]["session_count"] += 1
    with pytest.raises(ValueError, match="count mismatch"):
        research_sessions(calendar, start=date(2024, 1, 1), end=date(2024, 12, 31))


def test_reserved_prices_never_affect_diagnostics_and_labels_are_purged():
    plan = _plan()
    sessions, frames = _inputs(plan)
    first = run_reversal_diagnostics(plan=plan, frames=frames, sessions=sessions)
    for frame in frames.values():
        frame.loc[frame.date >= "2024-06-01", "close"] = np.nan
    second = run_reversal_diagnostics(plan=plan, frames=frames, sessions=sessions)
    assert first == second
    assert not first["reserved_test_evaluated"]
    assert first["evaluated_data_end"] == "2024-05-31"
    for horizon, periods in first["diagnostics"].items():
        assert set(periods) == {"train", "validation"}
        for stats in periods.values():
            assert stats["latest_label_end"] <= stats["end"]
            assert stats["boundary_excluded_observations"] == int(horizon) * 5
            assert stats["potential_observations"] == sum(stats[k] for k in (
                "missing_feature_observations", "boundary_excluded_observations",
                "missing_label_observations", "scored_observations",
            ))


def test_validation_price_changes_do_not_leak_into_train_labels():
    plan = _plan()
    sessions, frames = _inputs(plan)
    first = run_reversal_diagnostics(plan=plan, frames=frames, sessions=sessions)
    for i, frame in enumerate(frames.values()):
        frame.loc[frame.date >= "2024-04-01", "close"] *= i + 2
    second = run_reversal_diagnostics(plan=plan, frames=frames, sessions=sessions)
    for horizon in ("5", "1"):
        assert first["diagnostics"][horizon]["train"] == second["diagnostics"][horizon]["train"]


def test_gap_is_not_compressed_and_groups_are_not_refit_on_future_availability():
    plan = _plan()
    sessions, frames = _inputs(plan)
    baseline = run_reversal_diagnostics(plan=plan, frames=frames, sessions=sessions)
    symbol = plan["symbols"][0]
    frames[symbol] = frames[symbol][frames[symbol].date != sessions[20]]
    result = run_reversal_diagnostics(plan=plan, frames=frames, sessions=sessions)
    assert result["session_count"] == baseline["session_count"]
    assert result["missing_or_zero_volume_cells"] == 1
    stats = result["diagnostics"]["5"]["train"]
    assert stats["missing_feature_observations"] == 5 * 5 + 6
    assert stats["missing_label_observations"] == 5
    assert stats["group_days"] == baseline["diagnostics"]["5"]["train"]["group_days"] - 11


def test_signal_direction_and_label_horizon_with_hand_computed_prices():
    plan = _plan()
    sessions, frames = _inputs(plan)
    # For five-symbol exponential trends, past winners keep winning: reversal
    # must have Rank IC -1, proving the fixed sign was not selected ex post.
    for i, frame in enumerate(frames.values()):
        frame["close"] = 10 * (1 + .001 * (i + 1)) ** np.arange(len(frame))
    report = run_reversal_diagnostics(plan=plan, frames=frames, sessions=sessions)
    for horizon, periods in report["diagnostics"].items():
        for stats in periods.values():
            assert stats["rank_ic_mean"] == pytest.approx(-1)
            assert stats["top_minus_bottom"] == pytest.approx(1.001 ** int(horizon) - 1.005 ** int(horizon))


def test_zero_volume_is_unavailable_not_a_filled_price():
    plan = _plan()
    sessions, frames = _inputs(plan)
    frame = frames[plan["symbols"][0]]
    frame.loc[20, "volume"] = 0
    report = run_reversal_diagnostics(plan=plan, frames=frames, sessions=sessions)
    assert report["missing_or_zero_volume_cells"] == 1


def test_plan_rejects_overlap_and_parameter_search():
    plan = _plan()
    overlap = copy.deepcopy(plan)
    overlap["periods"]["validation"]["start"] = "2024-03-01"
    with pytest.raises(ValueError, match="overlap"):
        validate_reversal_plan(overlap)
    plan["signal"]["direction"] = "high"
    with pytest.raises(ValueError, match="fixed reversal"):
        validate_reversal_plan(plan)


def _snapshot(tmp_path, plan):
    _, frames = _inputs(plan)
    for symbol, frame in frames.items():
        directory = tmp_path / "bars" / symbol / "daily"
        directory.mkdir(parents=True)
        frame.to_parquet(directory / "qfq.parquet", index=False)
    snapshot = audit_daily_cache(
        cache_dir=tmp_path, symbols=plan["symbols"], start=date(2024, 1, 1), end=date(2024, 6, 30),
    )
    return snapshot


def test_snapshot_is_readonly_fingerprinted_and_truncated_before_holdout(tmp_path, monkeypatch):
    from qtrade.data.loader import DataLoader

    def forbidden(*args, **kwargs):
        raise AssertionError("no network-backed loader is allowed")

    monkeypatch.setattr(DataLoader, "get_daily_bars", forbidden)
    plan = _plan()
    snapshot = _snapshot(tmp_path, plan)
    paths = list(tmp_path.rglob("*.parquet"))
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in paths}
    kwargs = dict(cache_dir=tmp_path, snapshot=snapshot, symbols=plan["symbols"], start=date(2024, 1, 1), end=date(2024, 5, 31))
    frames = load_frozen_daily_bars(**kwargs)
    assert all(f.date.max() <= pd.Timestamp("2024-05-31") for f in frames.values())
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in paths} == before
    changed = pd.read_parquet(paths[0])
    changed.loc[0, "close"] += .01
    changed.to_parquet(paths[0], index=False)
    with pytest.raises(ValueError, match="fingerprint changed"):
        load_frozen_daily_bars(**kwargs)


def test_snapshot_missing_path_never_uses_other_layout(tmp_path):
    plan = _plan()
    snapshot = _snapshot(tmp_path, plan)
    selected = tmp_path / snapshot["records"][0]["path"]
    selected.rename(selected.parent.parent / "qfq.parquet")
    with pytest.raises(FileNotFoundError):
        load_frozen_daily_bars(cache_dir=tmp_path, snapshot=snapshot, symbols=plan["symbols"], start=date(2024, 1, 1), end=date(2024, 5, 31))


def test_runner_executes_with_only_temporary_inputs_and_has_no_holdout_option(tmp_path):
    plan = _plan()
    snapshot = _snapshot(tmp_path, plan)
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    (tmp_path / plan["data_snapshot"]).write_text(json.dumps(snapshot))
    (tmp_path / "exchange_calendar.json").write_bytes((STUDY / "exchange_calendar.json").read_bytes())
    result = subprocess.run([
        sys.executable, str(ROOT / "scripts/run_reversal_research.py"),
        "--plan", str(tmp_path / "plan.json"), "--cache-dir", str(tmp_path),
    ], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["reserved_test_evaluated"] is False
    assert "plan_sha256" in report["reproducibility"]
    assert report["diagnostics"]["5"]["validation"]["ic_days"] > 0
