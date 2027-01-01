"""Synthetic checks only, no real price feed or account."""

import os
from decimal import Decimal as D

import pytest

from qtrade.backtest.g150_capacity import can_finish


def test_close_only_capacity_screen():
    row = dict(volume=100000, vendor_trade_status="1", observed_activity_blocked=False, close=10)
    args = ("2024-01-04", "sh.600000", row)
    assert can_finish(*args, row, 1000, D(10010))
    assert not can_finish(*args, row, 900, D(10010))
    assert not can_finish(*args, row, 1000, D(11010))
    assert not can_finish(*args, row, 1000, D(1000))
    assert not can_finish(*args, dict(row, observed_activity_blocked=True), 1000, D(10010))
    assert not can_finish("2024-01-04", "sh.688084", row, row, 1000, D(1500))


@pytest.fixture
def runner():
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    from scripts import replay_g150_holding

    return replay_g150_holding


def test_shortfall_split_and_rejections(runner):
    order = dict(quantity=200, budget="10050", reason=None)
    f = runner.diag.shortfall
    args = ("sh.600000", "2024-01-04", D(10), D(8300))
    x = f(*args, order, 600, False)
    assert x == dict(volume=4000, shared=4000, rounding=50, unbudgeted=250)
    assert f(*args, {}, 0, True) == dict(blocked=8300)
    assert f(*args, {}, 0, False) == dict(unbudgeted=8300)
    assert f(*args, dict(order, quantity=0, reason="ex_date_entry"), 0, False) == dict(blocked=8300)


def test_more_exposure_alone_cannot_pass(runner):
    base = dict(
        later=0.60,
        exposure=0.54,
        cagr=0.10,
        sharpe=0.91,
        drawdown=0.14,
        annual=dict(a=1.0, b=0.5, c=0.8, d=0.9),
        sessions=970,
    )
    new = dict(base, later=0.63, exposure=0.55)
    assert runner.compare(new, base)["passed"]
    for change in (
        dict(later=0.605),
        dict(exposure=0.53),
        dict(cagr=0.099),
        dict(sharpe=0.909),
        dict(drawdown=0.151),
        dict(annual=dict(a=0.9, b=0.4, c=0.9, d=1.0)),
    ):
        assert not runner.compare(new | change, base)["passed"]


@pytest.mark.skipif(not os.environ.get("HOLDOUT_ROOT"), reason="dedicated isolated ledger process")
def test_conditional_ledger(runner):
    from qtrade.backtest import batch_swing as batch
    from qtrade.backtest import size_diversification as auditor
    from tests.test_g150_continuous import toy

    runner.study.mpt.engine()
    runner.study.extend()
    args, opts = toy()
    original = batch.batch_replay(*args, **opts, window=2)
    runner.stage()
    assert original == batch.batch_replay(*args, **opts, window=2)

    for case in ("normal", "too_small", "halt", "limit", "exit_shortage"):
        args, opts = toy()
        tape, actions, _, _, days, plan = args
        code = plan[days[0]][0]
        tape[days[2]][code]["volume"] = 100000 if case == "too_small" else 4000000
        # The original toy's exit window can only sell 8,000 shares.
        if case != "exit_shortage":
            tape[days[20]][code]["volume"] = 4000000
        if case == "halt":
            tape[days[3]][code].update(
                observed_activity_blocked=True, vendor_trade_status="0", volume=0
            )
        if case == "limit":
            tape[days[3]][code]["open"] = 11
        stats, book = batch.batch_replay(*args, **opts, window=3)
        if case == "exit_shortage":
            assert stats["invalid"] == "unsettled_claim" and stats["pending"] == [code]
            continue
        assert "invalid" not in stats
        stats.update(unpaid=0, total_cost=round(sum(stats["costs"].values()), 2))
        ex = {(e["code"], e["ex_date"]) for e in actions}
        auditor.audit(book, stats, tape, ex, 20, window=3)
        attempts = [a for a in book["attempts"] if a["side"] == "buy" and a["date"] >= days[3]]
        assert len(attempts) == int(case != "too_small")
        if attempts:
            assert attempts[0]["date"] == days[3]
            assert attempts[0]["code"] == code
            assert bool(attempts[0]["quantity"]) == (case == "normal")
