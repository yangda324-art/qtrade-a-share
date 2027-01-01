"""Isolated deterministic tests; no market reads."""

import json
import os
from decimal import Decimal as D

import numpy as np
import pandas as pd
import pytest

from scripts import study_g150_reset as s


def test_signal_clocks() -> None:
    for mode, n in zip(s.MODES[1:4], (20, 60, 120), strict=True):
        assert [i for i in range(121) if s.trigger(mode, i, D(1), D(1))] == list(range(n, 121, n))
    assert not s.trigger("band", 1, D(4), D(6))
    assert s.trigger("band", 1, D(4), D("6.01"))
    assert s.trigger("band", 1, D("6.01"), D(4))
    assert not s.trigger("drift", 20, D(8), D(1))


def test_cannot_transfer_a_claim_or_reserve() -> None:
    left = dict(net_assets=800, cash=130, receivables=210, tax_reserve=20)
    right = dict(net_assets=300, cash=280, tax_reserve=0)
    assert s.transfer(left, right) == (-250, -110)
    assert s.transfer(right, left) == (250, 110)
    assert s.transfer(left | {"cash": 10}, right) == (-250, 0)
    assert s.transfer(left | {"net_assets": 301.01}, right) == (D("-.50"), D("-.50"))


def test_no_reselection_and_marginal_changes() -> None:
    def example(count, ratio, rate):
        return dict(
            count=count,
            cagr=rate,
            sharpe=np.float64(ratio),
            drawdown=0.20,
            years={y: {"sharpe": ratio} for y in range(4)},
        )

    rows = {k: example(0, 1, 0.10) for k in s.MODES}
    rows["d20"] = example(47, 1.1, 0.108)
    rows["d60"] = example(15, 1.09, 0.106)
    assert s.choose(rows) == "d60"
    rows["d60"]["years"][2]["sharpe"] = rows["d60"]["years"][3]["sharpe"] = 0
    assert s.choose(rows) == "d20"
    rows["d20"]["cagr"] = 0.104
    gate = s.judge(rows["d20"], rows["drift"])
    assert not json.loads(json.dumps(gate))["passed"]
    with pytest.raises(ValueError):
        s.choose({"drift": rows["drift"], "d20": rows["d20"]})


def make_tape(side: int) -> tuple:
    days = pd.bdate_range("2021-03-01", periods=49).strftime("%Y-%m-%d").tolist()
    names = [f"sh.60{i + side * 100:04d}" for i in range(20)]
    cal = ["2021-02-26", *days]
    plan = {days[0]: names, days[20]: names, days[40]: []}
    quotes = {}
    price = 10.0
    for i, d in enumerate(cal):
        prev = price
        if side == 0 and 4 <= i <= 13:
            price = round(prev * 1.07, 2)
        quotes[d] = {
            c: dict(
                open=prev,
                close=price,
                preclose=prev,
                vendor_trade_status="1",
                vendor_is_st="0",
                observed_activity_blocked=False,
                volume=4000000,
                amount=prev * 4000000,
            )
            for c in names
        }
    return (quotes, [], {}, cal, days, plan), {}, {}


@pytest.mark.skipif(
    not os.environ.get("HOLDOUT_ROOT"), reason="requires isolated historical engine"
)
def test_flow_on_next_open_and_independent_reconciliation() -> None:
    from scripts import replay_g150_capital as funds

    funds.study.mpt.engine()
    funds.study.extend()
    s.stage()
    tapes = {leg: make_tape(i) for i, leg in enumerate(s.LEGS)}
    days = tapes["g150"][0][4]
    with funds.principal(500000):
        for mode in ("drift", "d20", "band"):
            results, moves = s.pair(mode, tapes)
            if mode == "drift":
                assert not moves
            elif mode == "d20":
                assert len(moves) == 1 and moves[0]["date"] == days[21]
                assert D(moves[0]["shortfall"]) > 0
            else:
                assert moves[0]["off_cycle"] and moves[0]["date"] < days[20]
                assert D(moves[0]["flow"]) < 0
            for m in moves:
                assert days.index(m["signal"]) + 1 == days.index(m["date"])
            net = 0
            for i, (acct, book) in enumerate(results):
                tape = tapes[s.LEGS[i]]
                stats = s.audit(acct, book, tape, moves, 1 if not i else -1)
                assert stats["total_cost"] > 0
                net += stats["net"]
                if i == 0 and moves:
                    with pytest.raises(ValueError, match="Unpaired cash"):
                        s.audit(acct, book, tape, [], 1)
            assert sum(b["marks"][-1]["net_assets"] for _, b in results) == pytest.approx(
                1000000 + net
            )
            assert len(tapes["g150"][0][-1]) == 3
