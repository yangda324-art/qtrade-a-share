from decimal import Decimal as D

import numpy as np
import pytest

from qtrade.data.research_carry_rights import extend_coverage
from qtrade.data.research_training_panel import Panel
from qtrade.execution.historical_account import CorporateAction
from qtrade.execution.historical_swing import SwingAccount
from scripts import repair_verified_carry as retry


@pytest.fixture(params=["synthetic", "archive"])
def inputs(request) -> tuple:
    if request.param == "archive":
        if not retry.r.study.PLAN.with_name("carry_notice.json").is_file():
            pytest.skip("Local carry notice not included in public checkout")
        notice = retry.notice()
    else:
        notice = dict(
            code="sh.600001",
            notice="2024-07-03",
            record="2024-07-09",
            ex="2024-07-10",
            payment="2024-07-10",
            listing="2024-07-10",
            cash="0.1",
            bonus="0",
            cap="0.3",
            differential=False,
        )
    code, ex = key = (notice["code"], notice["ex"])
    days = ["2024-06-06", "2024-06-07", "2024-07-08", "2024-07-09", ex]
    bars = np.ones((1, len(days), 9))
    cash, mult = np.zeros((1, len(days))), np.ones((1, len(days)))
    cash[0, -1], mult[0, -1] = 0.1, 1.3
    panel = Panel([code], days, bars, {}, cash, mult, np.zeros_like(cash, bool), {})
    tape = {days[-2]: {code: {"close": 22.28}}, ex: {code: {"preclose": 17.06}}}
    args = (tape, [], {}, days, days, {days[0]: [code], days[1]: []})
    unknown = {key: (22.28, 17.06), ("other", ex): (1, 1)}
    terms = dict(
        record=days[-2], notice="2024-07-03", cash=D(".1"), bonus=D(0), cap=D(".3"), rows=1
    )
    return (args, unknown, {}), panel, {key: terms}, {key: terms["notice"]}, notice


@pytest.mark.parametrize("balance", [500, 1000, 0])
def test_delayed_rights_follow_real_position_not_failed_fills(balance: int, inputs) -> None:
    data = inputs
    prepared = extend_coverage(*data)
    args, remaining, _ = prepared
    code, ex = data[-1]["code"], data[-1]["ex"]
    assert remaining == {("other", ex): (1, 1)}
    assert (code, ex) in data[0][1] and not data[0][0][1]
    assert args[-1] == data[0][0][-1]
    with pytest.raises(ValueError):
        extend_coverage(prepared, *data[1:])

    account = SwingAccount(D(200000), [CorporateAction.from_event(args[1][0])])
    for day, side, qty in [
        ("2024-06-07", "buy", 4900),
        ("2024-07-08", "sell", 1900),
        ("2024-07-09", "sell", 3000 - balance),
    ]:
        account.begin_day(day)
        account.trade(code, side, qty, D(22))
        account.close_day()
    account.begin_day(ex)
    assert account.available(code) == balance * 13 // 10
    assert account.receivables == D("0.1") * balance
    assert account.tax_reserve == D("0.02") * balance
    if balance:
        account.trade(code, "sell", account.available(code), D("16.79"))
    before = account.cash
    account.close_day()
    assert account.cash == before + balance * D(".1")
    assert account.receivables == 0 and not account.active_cycles
    assert len(account.claims) == int(balance > 0)


@pytest.mark.parametrize("case", ["unlisted", "wrong_price", "flag", "late", "wrong_cap"])
def test_unverified_event_stays_blocked(case: str, inputs) -> None:
    prepared, panel, events, listed, row = inputs
    key = (row["code"], row["ex"])
    if case == "unlisted":
        listed.clear()
    elif case == "wrong_price":
        prepared[1][key] = (22.28, 17.05)
        prepared[0][0][key[1]][key[0]]["preclose"] = 17.05
    elif case == "flag":
        panel.anomalies[0, -1] = True
    elif case == "late":
        row["notice"] = events[key]["notice"] = listed[key] = row["ex"]
    else:
        events[key]["cap"] = D(".2")
    with pytest.raises(ValueError):
        extend_coverage(prepared, panel, events, listed, row)
    assert key in prepared[1] and not prepared[0][1]
