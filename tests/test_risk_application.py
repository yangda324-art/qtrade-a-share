from decimal import Decimal as D

import pandas as pd
import pytest

from qtrade.backtest import risk_application as risk

CODES = [f"sh.60{i:04d}" for i in range(21)]


def test_weight_conservation_and_rejection():
    names = CODES[:20]
    low = set(names[:7])
    w = risk.targets(names, low, "half")
    assert abs(sum(w.values()) - D(".8")) < D("1e-20")
    assert w[names[0]] == D(".02") and w[names[-1]] > D(".04")
    assert set(risk.targets(names, low, "base").values()) == {D(".04")}
    with pytest.raises(ValueError):
        risk.targets(names, low, "screen")
    with pytest.raises(ValueError):
        risk.targets(names, set(names), "half")


def scenario(mode: str) -> tuple:
    dates = pd.bdate_range("2024-03-01", periods=49).strftime("%Y-%m-%d").tolist()
    tape = {
        d: {
            c: dict(
                open=10,
                close=10,
                preclose=10,
                volume=10000000,
                vendor_is_st="0",
                vendor_trade_status="1",
                observed_activity_blocked=False,
            )
            for c in CODES
        }
        for d in dates
    }
    plan = {
        dates[1]: CODES[:20],
        dates[21]: CODES[1:] if mode == "screen" else CODES[:20],
        dates[41]: [],
    }
    weights = {
        k: {
            c: str(v)
            for c, v in risk.targets(names, {CODES[0]} if k == dates[21] else set(), mode).items()
        }
        if names
        else {}
        for k, names in plan.items()
    }
    labels = {
        dates[1]: dict.fromkeys(CODES, "other"),
        dates[21]: dict.fromkeys(CODES, "other") | {CODES[0]: "low"},
    }
    return tape, dates, plan, weights, labels


def play(inputs: tuple, events: list | None = None) -> tuple:
    tape, dates, plan, weights, labels = inputs
    stats, book = risk.replay(
        tape, events or [], {}, dates, dates[1:], plan, weights=weights, labels=labels
    )
    risk.audit(book, tape, events or [], stats)
    assert book["marks"][-1]["market_value"] == 0
    return stats, book


def test_rebalance_existing_position_without_using_same_open_sale():
    inputs = scenario("half")
    _, days, *_ = inputs
    stats, book = play(inputs)
    trades = [e for e in book["journal"] if e["kind"] == "fill"]
    fills = [e for e in trades if e["date"] == days[22]]
    reduction = [e for e in fills if e["side"] == "sell"]
    prior = next(m for m in book["marks"] if m["date"] == days[21])
    before = D(str(prior["net_assets"])) * risk.CAP - D(str(prior["market_value"]))
    used = sum(D(e["notional"]) + D(e["fee"]) for e in fills if e["side"] == "buy")
    assert 0 < used <= before
    assert (
        len(reduction) == 1 and reduction[0]["code"] == CODES[0] and reduction[0]["side"] == "sell"
    )
    assert 6500 <= reduction[0]["quantity"] <= 7100
    assert stats["topups"] > 0
    assert any(e["date"] == days[23] and e["side"] == "buy" for e in trades)
    assert not any(days[23] < e["date"] < days[42] for e in trades)
    assert stats["low_value"] < play(scenario("base"))[0]["low_value"]


def test_blocked_sale_and_only_one_retry():
    inputs = scenario("screen")
    tape, days, *_ = inputs
    for d in days[22:24]:
        tape[d][CODES[0]]["open"] = 9
    _, book = play(inputs)
    attempts = [a for a in book["attempts"] if a["code"] == CODES[-1]]
    assert len(attempts) == 2 and not any(a["quantity"] for a in attempts)
    assert any(
        e["date"] == days[24] and e["code"] == CODES[0] and e["side"] == "sell"
        for e in book["journal"]
    )


def test_volume_rejection_and_st_block():
    args = scenario("base")
    tape, days, *_ = args
    tape[days[1]][CODES[0]]["volume"] = 50000
    tape[days[2]][CODES[1]]["vendor_is_st"] = "1"
    _, book = play(args)
    a = [e for e in book["attempts"] if e["date"] <= days[3] and e["code"] == CODES[0]]
    assert a[0]["quantity"] == 500 and a[1]["quantity"] > 0
    assert not any(e["date"] == days[3] and e["code"] == CODES[1] for e in book["attempts"])


def test_entitlement_and_fee_reconciliation():
    args = scenario("half")
    tape, days, *_ = args
    event = dict(
        code=CODES[0],
        event_id="ex",
        record_date=days[8],
        ex_date=days[9],
        cash_pay_date=days[12],
        bonus_listing_date=days[9],
        cash_per_share_before_tax="0.4",
        bonus_per_share="0",
        capitalization_per_share="0.4",
    )
    stats, book = play(args, [event])
    marks = {m["date"]: m for m in book["marks"]}
    assert marks[days[10]]["receivables"] > 0 and marks[days[12]]["receivables"] == 0
    assert stats["events"] == 1 and stats["reserve"] > 0
    book["journal"][0]["fee"] = "0"
    with pytest.raises(ValueError, match="costs"):
        risk.audit(book, tape, [event], stats)
