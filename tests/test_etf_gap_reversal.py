from dataclasses import replace
from datetime import datetime
from decimal import Decimal

import pytest

from qtrade.backtest.etf_gap_reversal import evaluate, observation
from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI, EtfBar
from qtrade.strategies.etf_gap_reversal import reversal
from scripts import run_etf_gap_reversal as runner


def bar(d: int, i: int, o: int, c: int) -> EtfBar:
    ts = datetime.combine(datetime(2026, 1, d).date(), BAR_ENDS[i], SHANGHAI)
    return EtfBar(ts, Decimal(o), Decimal(max(o, c)), Decimal(min(o, c)), Decimal(c), 100)


def row(signal: int, y: int) -> dict:
    return {
        "signal": signal,
        "gap_bp": -signal,
        "remaining_bp": y,
        "first_bp": signal,
        "full_bp": signal,
    }


def test_gap_uses_previous_close_and_first_open_only() -> None:
    prev = bar(5, -1, 80, 100)
    morning = (bar(6, 0, 90, 102),) + tuple(bar(6, i, 101, 99) for i in range(1, 6))
    obs = observation(prev, morning)
    assert obs["signal"] == 1
    assert obs["first_bp"] > 0 and obs["full_bp"] > 0
    assert obs["remaining_bp"] < 0 and obs["jump_bp"] < 0
    assert obs["full_bp"] == pytest.approx(obs["first_bp"] + obs["jump_bp"] + obs["remaining_bp"])
    update = (replace(morning[0], close=Decimal("98")), *morning[1:])
    assert observation(prev, update)["remaining_bp"] == obs["remaining_bp"]
    assert observation(prev, update)["signal"] == 1
    with pytest.raises(ValueError, match="clock"):
        observation(prev, morning[::-1])
    with pytest.raises(ValueError, match="clock"):
        observation(bar(6, -1, 80, 100), morning)
    assert reversal(Decimal("4.01"), Decimal("4.02")) == -1
    assert reversal(Decimal(4), Decimal(4)) == 0
    with pytest.raises(ValueError):
        reversal(Decimal(0), Decimal(4))


def test_early_mechanical_reversal_cannot_pass() -> None:
    panel = [[row(s, -s)] for s in [1, -1] * 20]
    result = evaluate(panel, "train")
    assert result["full_bp"]["ba"]["value"] == 1
    assert result["remaining_bp"]["ba"]["value"] == 0
    assert not result["passed"]


def test_abstentions_flat_labels_and_equal_etf_weights() -> None:
    # First ETF has perfect directions; second always calls up on a rising sample.
    days = [
        [row(1, 2), row(1, 1)],
        [row(-1, -1), row(1, 1)],
        [row(1, 0), row(1, 1)],
        [row(0, 42), row(1, -1)],
    ]
    score = evaluate(days * 20, "validation")["remaining_bp"]
    assert score["ba_by_etf"] == [1, 0.5]
    assert score["ba"]["value"] == 0.75
    assert score["hit_rate"] == pytest.approx(5 / 6)
    assert score["counts_up_flat_down"]["low"] == [80, 20, 20]
    assert score["low_bp"]["value"] == pytest.approx(4 / 6)
    assert score["trials"] == 120


def test_missing_outcome_class_does_not_drop_etf() -> None:
    panel = [[row(s, s), row(1, 1)] for s in [1, -1] * 15]
    result = evaluate(panel, "train")
    assert result["remaining_bp"]["ba"]["value"] is None
    assert not result["passed"]


def test_block_interval_and_gate_are_deterministic() -> None:
    panel = [[row(s, s)] for s in [1, -1] * 20]
    result = evaluate(panel, "review")
    assert result == evaluate(panel, "review")
    assert result["passed"] and result["remaining_bp"]["ba"]["ci95"] == [1, 1]
    noisy = [[row(s, s if i < 22 else -s)] for i, s in enumerate([1, -1] * 20)]
    assert evaluate(noisy, "validation")["passed"]
    assert not evaluate(noisy, "train")["passed"]
    assert not evaluate(noisy, "review")["passed"]


@pytest.mark.parametrize("fail_at", ["train", "validation", "review"])
def test_failed_stage_never_reads_next_window(tmp_path, monkeypatch, fail_at: str) -> None:
    seen = []

    def stub(out, entries, calendar, window):
        seen.append(window.name)
        return {"passed": window.name != fail_at}

    monkeypatch.setattr(runner, "run_stage", stub)
    result = runner.sequential(tmp_path, [], ())
    assert list(result) == seen
    assert seen[-1] == fail_at
