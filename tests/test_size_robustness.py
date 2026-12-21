from datetime import date, timedelta
from decimal import Decimal as D

import pytest

from qtrade.backtest.size_robustness import audit, concentration
from qtrade.backtest.swing_runoff import replay_reserved
from qtrade.execution.historical_swing import SwingAccount, costs

CODES = [f"sh.60{i:04}" for i in range(10)]
DAYS = [(date(2023, 1, 1) + timedelta(days=i)).isoformat() for i in range(20)]


def sample(multiplier=1, limited=False):
    tape = {
        d: {
            c: dict(
                vendor_trade_status="1",
                observed_activity_blocked=False,
                open=10,
                preclose=10,
                close=10,
                vendor_is_st="0",
                volume=10000000,
            )
            for c in CODES
        }
        for d in DAYS
    }
    if limited:
        tape[DAYS[1]][CODES[0]]["volume"] = 100000
    for d in DAYS:
        # A 27,900-share lot just fits the normal 280,000 budget, not the doubled one.
        tape[d][CODES[1]].update(open=10.031, close=10.031, preclose=10.031)
    stats, ledger = replay_reserved(
        tape,
        [],
        {},
        DAYS,
        DAYS[1],
        DAYS[-1],
        {DAYS[1]: CODES, DAYS[11]: []},
        cost_multiplier=multiplier,
    )
    stats["total_cost"] = sum(D(str(v)) for v in stats["costs"].values())
    return stats, ledger, tape


def test_rounding_fees_and_budget_change_before_fill() -> None:
    for side in ("buy", "sell"):
        book = SwingAccount(D(100000), [], cost_multiplier=2)
        book.begin_day(DAYS[0])
        assert book.fill_costs(D("1000"), side) == {
            k: v * 2 for k, v in costs(DAYS[0], D(1000), side).items()
        }
        assert book.fill_costs(D("1000"), side)["commission"] == D(10)
    with pytest.raises(ValueError):
        SwingAccount(D(1000), [], cost_multiplier=0)
    result, normal, _ = sample()
    stress, double, tape = sample(2)
    assert normal["schedule"] == double["schedule"]
    assert normal["journal"][1]["quantity"] == 27900
    assert double["journal"][1]["quantity"] == 27800
    assert stress["net"] < result["net"]
    audit(double, stress, tape, set(), 2)
    with pytest.raises(ValueError, match="Cost mismatch"):
        audit(double, stress, tape, set(), 1)


def test_position_attribution_and_next_open_are_diagnostic() -> None:
    result, ledger, tape = sample(limited=True)
    diag = audit(ledger, result, tape, set(), 1)
    u = diag["utilization"]
    assert u["limited"] == 1 and u["openings"] == 10 and u["next_open"][0]["slots"] == 1
    assert sum(u["gaps"].values()) == pytest.approx(0.8 - result["exposure"])
    assert sum(diag["concentration"]["by_symbol"].values()) == pytest.approx(result["net"])
    assert len(ledger["journal"]) == 20
    ledger["marks"][1]["cash"] += 1
    with pytest.raises(ValueError, match="Ledger mismatch"):
        audit(ledger, result, tape, set(), 1)


def test_gain_share_not_confused_with_net_share() -> None:
    stats = concentration({"a": D(60), "b": D(40), "c": D(-70)})
    assert stats["top"]["1"] == dict(amount=60, net_share=2, gains_share=0.6, remaining=-30)
    assert stats["top"]["5"]["remaining"] == -70
    assert concentration({"a": D(-1)})["top"]["1"]["net_share"] is None
