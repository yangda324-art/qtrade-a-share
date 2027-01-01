"""No market input. Ledger tests run only in the staged Phase 21 workspace."""

import inspect
import os

import pandas as pd
import pytest


@pytest.fixture
def runner():
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    from scripts import replay_g150_continuous as study

    return study


def test_selection_keeps_default_and_checks_stability(runner):
    b = dict(
        sharpe=1.0,
        annual=dict(a=1.0, b=1.0, c=1.0, d=1.0),
        sessions=970,
        cagr=0.05,
        exposure=0.6,
        drawdown=0.2,
    )
    group = dict.fromkeys(["1", "2", "3", "5"], b)
    group["1"] = dict(b, sharpe=2.0)
    assert runner.select(group)["pick"] == 2
    group["5"] = dict(b, sharpe=1.1, annual=dict(a=2.0, b=2.0, c=2.0, d=0.0))
    assert runner.select(group)["pick"] == 5
    group["3"] = dict(group["5"], sharpe=1.08)
    assert runner.select(group)["pick"] == 3
    group["3"]["drawdown"] = 0.22
    assert runner.select(group)["pick"] == 5


def test_calendar_keeps_twenty_and_exit_reserve(runner):
    days = pd.bdate_range("2022-12-19", periods=67).strftime("%Y-%m-%d").tolist()
    assert runner.feed.schedule(days, days[0]) == days[::20]
    assert runner.feed.schedule(days[:-1], days[0]) == days[:60:20]


def test_next_year_starts_at_previous_close(runner):
    book = {
        "marks": [
            dict(date=d, net_assets=v, market_value=0)
            for d, v in [("2022-12-30", 3850000), ("2023-01-03", 3465000)]
        ]
    }
    assert runner.daily_path(book).net_return.tolist() == pytest.approx([0.1, -0.1])


def toy():
    from scripts.replay_g150_exposure import equal_weights

    days = pd.bdate_range("2022-12-28", periods=29).strftime("%Y-%m-%d").tolist()
    names = [f"sh.60{i:04}" for i in range(20)]
    plan = {days[0]: names, days[20]: []}
    prev = "2022-12-27"
    tape = {
        d: {
            c: dict(
                open=10,
                close=10,
                preclose=10,
                vendor_trade_status="1",
                vendor_is_st="0",
                observed_activity_blocked=False,
                volume=100000 if c == names[0] else 4000000,
            )
            for c in names
        }
        for d in [prev, *days]
    }
    action = dict(
        event_id="test",
        code=names[1],
        record_date=days[2],
        ex_date=days[3],
        cash_pay_date=days[4],
        bonus_listing_date=None,
        cash_per_share_before_tax="0.1",
        bonus_per_share="0",
        capitalization_per_share="0",
    )
    return (tape, [action], {}, [prev, *days], days, plan), dict(
        caps={days[0]: 0.8}, weights=equal_weights(plan)
    )


@pytest.mark.skipif(not os.environ.get("HOLDOUT_ROOT"), reason="requires historical sandbox")
def test_staged_windows(runner):
    from qtrade.backtest import batch_swing as b
    from qtrade.backtest import size_diversification as a

    runner.mpt.engine()
    assert "window" not in inspect.signature(b.batch_replay).parameters
    args, opts = toy()
    original = b.batch_replay(*args, **opts)
    runner.extend()
    for n in runner.WINDOWS:
        args, opts = toy()
        stats, book = b.batch_replay(*args, **opts, window=n)
        if n == 2:
            assert (stats, book) == original
        fills = [
            e
            for e in book["journal"]
            if e["kind"] == "fill" and e["side"] == "buy" and e["code"] == "sh.600000"
        ]
        assert [e["date"] for e in fills] == args[4][1 : n + 1]
        assert all(e["quantity"] == 1000 for e in fills)
        assert book["marks"][3]["receivables"] > 0
        assert book["marks"][4]["receivables"] == 0
        stats.update(unpaid=0, total_cost=round(sum(stats["costs"].values()), 2))
        a.audit(book, stats, args[0], {("sh.600001", args[4][3])}, 20, window=n)
    with pytest.raises(ValueError):
        b.batch_replay(*args, **opts, window=4)
