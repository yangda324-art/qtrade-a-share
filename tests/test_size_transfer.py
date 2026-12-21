"""Synthetic-only regression tests for the frozen size transfer study."""

import json

import pytest

from qtrade.backtest.size_transfer import contribution, verdict
from qtrade.data.research_amihud_size import known_size
from qtrade.data.research_size_transfer import action_rows, distribution, equity_rows
from scripts.audit_size_transfer import issuer_payments, rights_check
from scripts.collect_size_transfer import get, store


def test_acceptance_is_joint_and_uses_unrounded_gates():
    ref = {"dev": 0.2, "review": 0.2}
    results = {stage: dict(combined=dict(annualized=0.15), new=dict(net=1)) for stage in ref}
    assert verdict(results, ref)["passed"]
    for key, value in [
        ("combined", dict(annualized=0.1499999)),
        ("new", dict(net=0)),
        ("new", dict(invalid="unsettled")),
        ("combined", dict(invalid="gap")),
    ]:
        changed = results | {"review": results["review"] | {key: value}}
        assert not verdict(changed, ref)["passed"]


def test_incomplete_or_late_history_cannot_enter_rankings():
    rows = [
        dict(
            SECUCODE="000001.SZ",
            SECURITY_CODE="000001",
            END_DATE="2024-04-02",
            NOTICE_DATE="2024-04-03",
            LISTING_DATE="2024-04-05",
            TOTAL_SHARES=1000,
            LISTED_A_SHARES=500,
        )
    ]

    def feed():
        return json.dumps(dict(result=dict(count=1, pages=1, data=rows))).encode()

    events = equity_rows(feed(), ["sz.000001"])["sz.000001"]
    assert known_size(events, "2024-04-03", 2)["status"] == "no_disclosure"
    assert known_size(events, "2024-04-04", 2)["status"] == "no_disclosure"
    assert known_size(events, "2024-04-05", 2)["float"] == "1000"
    rows[0]["NOTICE_DATE"] = "2024-12-02"
    with pytest.raises(ValueError):
        equity_rows(feed(), ["sz.000001"])


def test_rounded_dividend_requires_matching_per_ten_description():
    row = dict(
        SECURITY_CODE="002824",
        SECUCODE="002824.SZ",
        EX_DIVIDEND_DATE="2023-07-06",
        NOTICE_DATE="2023-06-29",
        EQUITY_RECORD_DATE="2023-07-05",
        PRETAX_BONUS_RMB=3.131637,
        IT_RATIO=4.002092,
        BONUS_RATIO=None,
    )
    pay = dict(
        code="sz.002824",
        dividPlanDate="2023-06-29",
        dividRegistDate="2023-07-05",
        dividOperateDate="2023-07-06",
        dividPayDate="2023-07-06",
        dividStockMarketDate="2023-07-06",
        dividCashPsBeforeTax="0.313164",
        dividStocksPs="",
        dividReserveToStockPs="0.400209",
        dividCashStock="10转4.002092派3.131637元",
    )
    event = distribution(pay["code"], row, pay)
    assert event["share_multiplier"] == 1.4002092
    assert event["cash_per_share_before_tax"] == 0.3131637
    with pytest.raises(ValueError):
        distribution(pay["code"], row, pay | dict(dividCashStock="10派3.13元"))
    with pytest.raises(ValueError):
        action_rows(
            json.dumps(dict(result=dict(count=2, pages=1, data=[row, row]))).encode(), [pay["code"]]
        )


def test_issuer_listing_date_and_rights_guard():
    paid = issuer_payments(
        {
            d: dict(NOTICE_DATE=n)
            for d, n in [
                ("2020-05-22", "2020-05-18"),
                ("2021-07-05", "2021-06-29"),
                ("2022-05-19", "2022-05-13"),
                ("2023-05-25", "2023-05-19"),
                ("2024-05-21", "2024-05-15"),
            ]
        }
    )
    assert paid[1]["dividStockMarketDate"] == "2021-07-06"
    assert paid[4]["dividStockMarketDate"] == "2024-05-21"
    with pytest.raises(ValueError):
        rights_check({"combined": {"small_total": {"2021-07-19": ["sh.601236"]}}})


def test_holdings_are_not_target_counts():
    ledger = dict(
        schedule={"d": ["a", "b"]},
        marks=[dict(date="d", market_value=20), dict(date="e", market_value=0)],
        journal=[
            dict(kind="fill", side=side, code="a", quantity=2, date=day)
            for day, side in [("d", "buy"), ("e", "sell")]
        ],
    )
    stats = dict(audit=dict(concentration=dict(by_symbol={"a": -5})))
    result = contribution(ledger, {"d": {"a": {"close": 10}}}, stats, {"a"})
    assert result["new_slots"] == 1 and result["selected"] == 2
    assert result["new_holding_share"] == 1 and result["new_net"] == -5


def test_archives_refuse_overwrite_and_corruption(tmp_path):
    store(tmp_path, "input", b"sample")
    assert get(tmp_path, "input") == b"sample"
    with pytest.raises(FileExistsError):
        store(tmp_path, "input", b"changed")
    (tmp_path / "input.json.gz").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        get(tmp_path, "input")
