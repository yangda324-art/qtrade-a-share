"""Synthetic opening baskets: no historical archive access."""

from decimal import Decimal as D
from itertools import permutations

import pytest

from qtrade.backtest.batch_swing import batch_replay
from qtrade.execution.historical_batch import Demand, allocate
from scripts.study_turnover_alpha import settle_year

DAY = "2023-03-01"


def test_shared_budget_redistributed_after_volume_constraint():
    a, b, c = "sh.600001", "sz.000001", "sz.000002"
    orders = {
        a: Demand(D(10), D(50000), 200),
        b: Demand(D(10), D(50000), 5000),
        c: Demand(D(10), D(100000), 10000),
    }
    for keys in permutations(orders):
        actual = allocate(DAY, {k: orders[k] for k in keys}, D(32030), 3)
        assert actual == {a: 200, b: 1000, c: 2000}
    assert sum(allocate(DAY, orders, D(32030), 1).values()) in (200, 3200)
    assert allocate(DAY, orders, D(2000), 1) == allocate(
        DAY, dict(reversed(list(orders.items()))), D(2000), 1
    )


def test_lots_fees_and_no_overspend():
    code = "sh.688001"
    single = {code: Demand(D(10), D(50000), 5000)}
    assert allocate(DAY, single, D(2000), 1)[code] == 0
    assert allocate(DAY, single, D(2006), 1)[code] == 200
    assert allocate(DAY, single, D(3006), 1)[code] == 300
    with pytest.raises(ValueError):
        allocate(DAY, single, D(-1), 1)


def test_one_partial_topup_blocked_orders_and_sale_retry():
    days = [f"2023-03-{i:02}" for i in range(1, 21)]
    codes = [f"sh.60{i:04}" for i in range(20)]
    tape = {
        d: {
            c: dict(
                open=10,
                close=10,
                preclose=10,
                vendor_trade_status="1",
                vendor_is_st="0",
                observed_activity_blocked=False,
                volume=2000000,
            )
            for c in codes
        }
        for d in days
    }
    tape["2023-02-28"] = {}
    tape[days[0]][codes[0]]["volume"] = 100000
    tape[days[1]][codes[1]]["open"] = 11
    tape[days[11]][codes[0]]["open"] = 9

    def run(names):
        stats, ledger = batch_replay(
            tape, [], {}, ["2023-02-28", *days], days, {days[0]: names, days[10]: []}
        )
        obj = dict(stats=stats, ledger=ledger)
        assert settle_year(obj, days, tape, set())["audit"]["topups"] == 1
        assert stats["missed"]["opening_price_limit_queue_unknown"] == 2
        assert stats["retry"] == 1
        assert [x["quantity"] for x in ledger["journal"] if x["code"] == codes[0]] == [
            1000,
            12900,
            13900,
        ]
        return stats, ledger["marks"], ledger["journal"], ledger["attempts"]

    assert run(codes) == run(codes[::-1])
    with pytest.raises(ValueError, match="duplicate"):
        run(codes[:-1] + codes[:1])
