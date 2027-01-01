"""Synthetic research fixtures only. No archived runs or market data required."""

from decimal import Decimal

import pytest

from qtrade.backtest import batch_swing
from qtrade.execution.historical_swing import SwingAccount
from scripts.stress_elastic_history import CODE, DATE, LOSS, QTY, isolated, prefix, write_off


def position() -> tuple:
    account = SwingAccount(Decimal(3500000), [])
    account.begin_day("2024-07-05")
    account.trade(CODE, "buy", QTY, Decimal(".99"))
    account.close_day()
    account.begin_day("2024-08-27")
    account.close_day()
    row = dict(session_date=account.day, vendor_trade_status="0", close=0.78)
    return account, {CODE: row}, {CODE: DATE}


def test_mark_only_no_fictitious_sale() -> None:
    account, prior, endings = position()
    before = account.valuation(prior, endings)
    account.begin_day(DATE)
    assert account.valuation({}, endings)["net_assets"] is None
    pending = {CODE, "sh.600000"}
    write_off(account, pending, prior, endings)
    account.close_day()
    after = account.valuation({}, endings)
    assert after["cash"] == before["cash"] == 3396221.02
    assert after["net_assets"] == before["net_assets"] - 81744
    assert account.completed_pnls() == [-103778.98]
    assert pending == {"sh.600000"}
    assert [e["kind"] for e in account.journal] == ["fill", "delisting_zero_recovery"]
    assert account.journal[-1] == LOSS
    with pytest.raises(ValueError):
        write_off(account, {CODE}, prior, endings)


@pytest.mark.parametrize("bad", ["date", "qty", "pending", "price", "rights"])
def test_fail_closed(bad: str) -> None:
    account, prior, endings = position()
    pending = {CODE}
    account.begin_day(DATE)
    if bad == "date":
        endings[CODE] = "2024-08-29"
    elif bad == "qty":
        account.lots[CODE][0].quantity -= 100
    elif bad == "pending":
        pending.clear()
    elif bad == "price":
        prior[CODE]["close"] = 0.77
    else:
        account.fractions.append({"code": CODE})
    with pytest.raises(ValueError, match="Unexpected delisting"):
        write_off(account, pending, prior, endings)
    assert CODE in account.active_cycles and len(account.journal) == 1


def test_original_unaffected_and_prefix_protected() -> None:
    before = batch_swing.batch_replay
    engine, auditor = isolated()
    assert engine.batch_replay is not before and before is batch_swing.batch_replay
    assert callable(auditor.audit)
    old = dict(journal=[], attempts=[], marks=[], schedule={}, runoff={})
    new = old | dict(journal=[LOSS])
    prefix(new, old)
    with pytest.raises(ValueError):
        prefix(new | dict(marks=[{"date": "2024-08-27"}]), old)
    with pytest.raises(ValueError):
        prefix(new | dict(journal=[LOSS | {"cash": 81744}]), old)
