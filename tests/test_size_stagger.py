from datetime import date, timedelta
from decimal import Decimal as D

import pytest

from qtrade.backtest.size_stagger import audit, checks
from qtrade.backtest.swing_runoff import replay_reserved
from qtrade.backtest.swing_study import replay

CODES = [f"sh.60{i:04}" for i in range(10)]
A, B = CODES[:2]
DAYS = [
    d.isoformat() for i in range(27) if (d := date(2023, 2, 1) + timedelta(days=i)).weekday() < 5
]


@pytest.fixture
def tape():
    rows = {
        d: {
            c: dict(
                vendor_trade_status="1",
                observed_activity_blocked=False,
                open=10,
                preclose=10,
                close=10,
                volume=10000000,
                vendor_is_st="0",
            )
            for c in CODES
        }
        for d in DAYS
    }
    rows[DAYS[1]][A]["volume"] = 100000
    return rows


def run(tape, *, enabled=True, events=None):
    stats, ledger = replay_reserved(
        tape,
        events or [],
        {},
        DAYS,
        DAYS[1],
        DAYS[-1],
        {DAYS[1]: CODES, DAYS[11]: []},
        staggered_entry=enabled,
    )
    assert "invalid" not in stats
    return stats, ledger, [x for x in ledger["attempts"] if x.get("topup")]


def test_first_buy_friday_topup_monday_one_cycle(tape):
    base, old, no_topups = run(tape, enabled=False)
    stats, new, topups = run(tape)
    assert no_topups == []
    assert stats["cycles"] == base["cycles"] == 10
    assert new["schedule"] == old["schedule"] and new["runoff"] == old["runoff"]
    assert new["journal"][:10] == old["journal"][:10]
    assert [(e["date"], e["code"], e["quantity"]) for e in topups] == [("2023-02-06", A, 26900)]
    first, second, exit_fill = [f for f in new["journal"] if f["code"] == A]
    assert first["date"] == "2023-02-03" and first["quantity"] == 1000
    assert exit_fill["quantity"] == 27900
    remaining = D(280000) - D(first["notional"]) - D(first["fee"])
    assert D(topups[0]["remainder"]) == remaining
    assert D(second["notional"]) + D(second["fee"]) <= remaining
    assert stats["exposure"] > base["exposure"] and stats["net"] < base["net"]


def test_new_volume_cap_once_even_if_still_short_and_sells_retry(tape):
    tape[DAYS[2]][A]["volume"] = 55555
    tape[DAYS[3]][A]["volume"] = 10000
    tape[DAYS[11]][A]["volume"] = 100000
    stats, ledger, topups = run(tape)
    assert [x["quantity"] for x in topups] == [500]
    assert stats["retry"] == 1
    assert [
        (a["date"], a["quantity"])
        for a in ledger["attempts"]
        if a["code"] == A and a["side"] == "sell"
    ] == [(DAYS[12], 1000), (DAYS[13], 500)]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (dict(open=11), "opening_price_limit_queue_unknown"),
        (dict(vendor_trade_status="0"), "halt_or_ambiguous_activity"),
        (dict(vendor_is_st="1"), "st_new_buy_blocked"),
    ],
)
def test_blocked_second_session_does_not_roll(tape, change, reason):
    tape[DAYS[3]][A].update(change)
    _, _, extra = run(tape)
    assert [(a["date"], a["quantity"], a["reason"]) for a in extra] == [(DAYS[3], 0, reason)]


def test_ex_date_skips_topup_and_keeps_original_entitlement(tape):
    action = dict(
        event_id="cash",
        code=A,
        record_date=DAYS[2],
        ex_date=DAYS[3],
        cash_pay_date=DAYS[4],
        bonus_listing_date=None,
        cash_per_share_before_tax="0.1",
        bonus_per_share=0,
        capitalization_per_share=0,
    )
    stats, _, extra = run(tape, events=[action])
    assert [a["reason"] for a in extra] == ["ex_date_entry"]
    assert stats["dividends"] == 100 and stats["reserve"] == 20


def test_zero_fills_and_rounding_dont_qualify(tape):
    tape[DAYS[2]][A]["open"] = 11
    tape[DAYS[1]][B]["volume"] = 9500
    _, old, _ = run(tape, enabled=False)
    _, new, extra = run(tape)
    assert not extra and new == old


def test_new_exit_supersedes_topup(tape):
    result, ledger = replay(
        tape, [], {}, DAYS, DAYS[1], DAYS[-1], {DAYS[1]: CODES, DAYS[2]: []}, staggered_entry=True
    )
    assert "invalid" not in result
    assert all(a["side"] == "sell" for a in ledger["attempts"] if a["date"] > DAYS[2])


def test_price_increase_limits_new_weight(tape):
    tape[DAYS[1]][A]["volume"] = 2700000
    tape[DAYS[3]][A]["open"] = 10.8
    _, _, extra = run(tape)
    assert [a["quantity"] for a in extra] == [0]


def test_diagnostics_reject_delayed_topups_and_wrong_marks(tape):
    stats, ledger, extra = run(tape)
    stats["total_cost"] = round(sum(stats["costs"].values()), 2)
    result = audit(ledger, stats, tape, set())
    assert result["attempts"] == result["fills"] == 1
    assert result["notional"] == 269000
    extra[0]["date"] = DAYS[4]
    with pytest.raises(ValueError, match="out-of-order"):
        audit(ledger, stats, tape, set())
    extra[0]["date"] = DAYS[3]
    ledger["marks"][5]["tax_reserve"] += 1
    with pytest.raises(ValueError, match="Daily reconciliation"):
        audit(ledger, stats, tape, set())


def test_gates_compare_unrounded_differences():
    old = dict(exposure=0.52, annualized=0.1, sharpe=0.8, drawdown=0.2)
    new = dict(exposure=0.54, annualized=0.105, sharpe=0.8, drawdown=0.22)
    top = dict(net_share=0.7, remaining=1)
    assert all(checks(old, new, top, dict(net_share=0.75, remaining=1)).values())
    worse = dict(exposure=0.539999, annualized=0.104999, sharpe=0.799999, drawdown=0.220001)
    assert not any(checks(old, worse, top, dict(net_share=0.750001, remaining=0)).values())
