from __future__ import annotations

from decimal import Decimal

import pytest

from scripts import run_etf_bos_cohort as cohort
from scripts import run_etf_bos_exit_grid as grid
from tests.test_etf_bos_volume import CONFIRM, PRIOR, bar, intent


def test_pair_changes_exits_only_and_warmup_is_not_an_evaluation_day() -> None:
    warmup = (bar("2026-01-05T14:55"), PRIOR)
    bars = (
        CONFIRM,
        bar("2026-01-06T10:05", "10", "10.08", "9.96", "10"),
        bar("2026-01-06T14:55", "10.02", "10.02", "10.02", "10.02"),
    )
    # Even flat/decreasing volume is a pure BOS intent.
    signal = intent(volumes=(3_000_000, 3_000_000, 2_000_000))
    base = grid.replay_pair(bars, warmup, (signal,), grid.BASELINE)
    fast = grid.replay_pair(bars, warmup, (signal,), grid.GRID[4])
    (old,), (new,) = base["trades"], fast["trades"]
    assert old["reason"] == "time" and old["exit_at_open"] == bars[-1].start
    assert new["reason"] == "target" and new["exit"]["reference"] == Decimal("10.05")
    assert old["stop"] == new["stop"] == Decimal("9.95")
    assert old["entry"] == new["entry"]
    buy = new["entry"]
    assert buy["quantity"] == 9900
    assert buy["fee"] == Decimal("9.90")
    assert buy["slippage_charge"] == Decimal("14.85")
    assert len(base["equity"]) == 2
    assert base["equity"][0][1] == cohort.PER_ETF_CASH
    assert base["equity"][1][0] == bars[-1].end
    basket = cohort.Basket(tuple(b.end for b in bars))
    basket.add(bars, base)
    assert basket.report()["net_pnl"] == old["net_pnl"]
    assert grid.replay_pair(bars, (), (signal,), grid.BASELINE)["summary"]["skip_counts"] == {
        "missing_previous_close": 1,
    }
    with pytest.raises(ValueError, match="outside the evaluation window"):
        grid.replay_pair(bars, warmup, (intent(PRIOR),), grid.BASELINE)


def make_result(net: int, drawdown: float = 0.0) -> dict:
    return {
        "status": "ok",
        "portfolio": {"net_pnl": Decimal(net), "metrics": {"max_drawdown": drawdown}},
    }


def test_train_winner_validation_winner_and_retained_pair_are_distinct_fields() -> None:
    a, b = grid.GRID[:2]
    calls = []

    def evaluate(window: grid.Window, pairs: tuple[grid.ExitPair, ...]) -> dict:
        calls.append((window, pairs))
        scores = {
            grid.TRAIN: {a: 120, b: 100},
            grid.VALIDATION: {a: 20, b: 30, grid.BASELINE: 10},
            grid.REVIEW: {b: 40, grid.BASELINE: 20},
        }[window]
        return {p.key: make_result(scores.get(p, -1)) for p in pairs}

    result = grid.search(evaluate)
    assert calls == [
        (grid.TRAIN, grid.GRID),
        (grid.VALIDATION, (a, b, grid.BASELINE)),
        (grid.REVIEW, (b, grid.BASELINE)),
    ]
    assert sum(len(pairs) for _, pairs in calls) == grid.MAX_REPLAYS == 21
    assert result["training_best"] == a.key
    assert result["retained"] == result["selected_for_review"] == b.key


def test_baseline_in_top_two_is_not_replaced_and_losing_validation_stops() -> None:
    a, b = grid.GRID[:2]
    calls = []

    def evaluate(window: grid.Window, pairs: tuple[grid.ExitPair, ...]) -> dict:
        calls.append((window, pairs))
        if window == grid.TRAIN:
            return {
                p.key: make_result(3 if p == grid.BASELINE else 2 if p == a else 1) for p in pairs
            }
        assert window == grid.VALIDATION
        return {a.key: make_result(-1), grid.BASELINE.key: make_result(-2)}

    result = grid.search(evaluate)
    assert calls == [(grid.TRAIN, grid.GRID), (grid.VALIDATION, (grid.BASELINE, a))]
    assert b not in calls[1][1]
    assert result["decision"] == "validation_not_passed" and result["retained"] is None


def test_failed_review_does_not_try_other_passed_validation_candidate() -> None:
    a, b, *_ = grid.GRID
    calls = []

    def evaluate(window: grid.Window, pairs: tuple[grid.ExitPair, ...]) -> dict:
        calls.append((window, pairs))
        if window == grid.REVIEW:
            return {a.key: make_result(10), grid.BASELINE.key: make_result(10)}
        return {p.key: make_result({a: 3, b: 2}.get(p, 1)) for p in pairs}

    result = grid.search(evaluate)
    assert result["validation_passed"] == [a.key, b.key]
    assert calls[-1] == (grid.REVIEW, (a, grid.BASELINE)) and len(calls) == 3
    assert result["decision"] == "review_not_passed" and result["retained"] is None


def test_same_pnl_ranks_lower_drawdown_first_and_invalid_ledger_cannot_pass() -> None:
    a, b, c = grid.GRID[:3]
    rows = {
        a.key: make_result(1, -0.03),
        b.key: make_result(1, -0.01),
        c.key: {"status": "invalid"},
    }
    assert grid.rank((c, a, b), rows) == [b, a]
    assert not grid.qualified(rows[a.key], rows[c.key])
