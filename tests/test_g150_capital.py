"""Offline starting balances, account scoping and budget attribution."""

import os
from copy import deepcopy

import pytest


@pytest.fixture
def runner():
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    from scripts import replay_g150_capital

    return replay_g150_capital


def test_execution_bottleneck_is_not_a_performance_verdict(runner):
    a = dict(buy_ratio=0.96, later=0.76, volume_gap=0.02, cagr=0.1, sharpe=1)
    b = dict(a, buy_ratio=0.8, later=0.7, volume_gap=0.08, cagr=0.08)

    def compare(**kwargs):
        return runner.assess({"2000000": a, "3500000": b | kwargs})

    assert compare()["size_issue"]
    assert not compare()["performance_issue"]
    assert compare(sharpe=0.9)["performance_issue"]
    assert not compare(volume_gap=0.01)["size_issue"]
    assert not compare(buy_ratio=0.94)["size_issue"]
    assert not compare(later=0.75)["size_issue"]


@pytest.mark.skipif(not os.environ.get("HOLDOUT_ROOT"), reason="requires staged Phase 25 ledger")
def test_four_separate_accounts_and_reconciliation(runner):
    from qtrade.backtest import batch_swing, size_diversification, swing_study
    from tests.test_g150_continuous import toy

    runner.study.mpt.engine()
    runner.study.extend()
    args, opts = toy()
    tape, actions, _, _, days, plan = args
    for day in tape:
        for row in tape[day].values():
            row["amount"] = row["volume"] * 10
    expected = batch_swing.batch_replay(*args, **opts, window=2)
    for capital in runner.CAPITALS:
        with runner.principal(capital):
            stats, book = batch_swing.batch_replay(*args, **opts, window=2)
            if capital == runner.REFERENCE:
                assert (stats, book) == expected
            assert "invalid" not in stats
            assert book["marks"][0]["cash"] == capital
            assert book["schedule"] == plan
            stats.update(unpaid=0, total_cost=round(sum(stats["costs"].values()), 2))
            size_diversification.audit(
                book, stats, tape, {(a["code"], a["ex_date"]) for a in actions}, 20, window=2
            )
            runner.study.r.old.metrics.check_metrics(book["marks"], days, stats)
            total, _, path, rot = runner.summarize([(book, stats)], tape, capital)
            assert path.net_return.iloc[0] == 0
            assert total["requested"] == pytest.approx(0.8 * capital)
            assert total["bought"] == pytest.approx(rot.d1_amount.iloc[0] + rot.d2_amount.iloc[0])
            assert 0 < total["buy_ratio"] <= 1
            assert total["profit"] == pytest.approx(total["net"] * capital, abs=0.01)
            assert total["fee_floor"] >= 0
            broken = deepcopy(book)
            broken["journal"][0]["notional"] = str(capital)
            with pytest.raises(ValueError, match="exceeds original budget"):
                runner.execution(broken, tape)
        assert swing_study.START == batch_swing.START == runner.REFERENCE
    with pytest.raises(RuntimeError), runner.principal(500000):
        raise RuntimeError("expected")
    assert runner.base.START == runner.study.START == runner.REFERENCE
    with pytest.raises(ValueError), runner.principal(1234):
        pytest.fail("unapproved balance")
