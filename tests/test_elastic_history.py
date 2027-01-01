"""Synthetic checks only: the archived accounts are never started by tests."""

from __future__ import annotations

import pandas as pd
import pytest

from scripts import prepare_elastic_history as prep
from scripts import study_elastic_history as study

CODE = "sh.600001"


def test_boundary_row_must_match(monkeypatch) -> None:
    dates = pd.bdate_range("2023-01-03", "2024-02-15").strftime("%Y-%m-%d").tolist()

    def frame(obj, code, clock):
        return pd.DataFrame(dict(session_date=clock)), dict(missing_sessions=[], quality_issues=[])

    monkeypatch.setattr(prep, "normalize", frame)
    monkeypatch.setattr(prep, "read", lambda _: dict(rows=[[prep.OVERLAP, "1.000"]]))
    with pytest.raises(ValueError, match="Overlap"):
        prep.align(CODE, dict(rows=[[prep.OVERLAP, "0.999"]]), dates, None)
    result = prep.align(CODE, dict(rows=[[prep.OVERLAP, "1.000"]]), dates, None)
    assert result.session_date.tolist() == dates


def test_special_dividend_uses_actual_total(monkeypatch) -> None:
    dates = ["2023-05-08", "2023-05-09"]
    f = pd.DataFrame(dict(session_date=dates, preclose=[10, 8.2], close=[10.0, 8.2]))
    data = dict(
        code=CODE,
        dividOperateDate=dates[1],
        dividRegistDate=dates[0],
        dividPlanDate="2023-05-05",
        dividCashPsBeforeTax="1.30",
        dividStocksPs="0",
        dividReserveToStockPs="0",
        dividPayDate=dates[1],
        dividStockMarketDate="",
    )
    monkeypatch.setattr(prep, "payments", lambda c: {dates[1]: data})
    rows = [
        dict(
            SECURITY_CODE=CODE[3:],
            EX_DIVIDEND_DATE=dates[1],
            NOTICE_DATE="2023-05-05",
            EQUITY_RECORD_DATE=dates[0],
            PRETAX_BONUS_RMB=13,
            BONUS_RATIO=None,
            IT_RATIO=None,
        )
    ]
    with pytest.raises(ValueError, match="Unresolved reference"):
        prep.rows_for(CODE, f, rows, {}, dates)
    evidence = dict(
        code=CODE,
        record=dates[0],
        ex=dates[1],
        pay=dates[1],
        base=1.3,
        special=0.5,
        total=1.8,
        url="https://example.org/notice",
    )
    (event,) = prep.rows_for(CODE, f, rows, dict(special=[evidence]), dates)
    assert event["cash_per_share_before_tax"] == 1.8
    assert rows[0]["PRETAX_BONUS_RMB"] == 13
    with pytest.raises(ValueError, match="Unverified special"):
        prep.rows_for(CODE, f, rows, dict(special=[evidence | dict(total=2.3)]), dates)


def test_cash_reference_and_supplement(monkeypatch) -> None:
    dates = ["2022-06-28", "2022-06-29"]
    payment = dict(
        code=CODE,
        dividOperateDate=dates[1],
        dividRegistDate=dates[0],
        dividPlanDate="2022-06-22",
        dividCashPsBeforeTax="0.10505",
        dividStocksPs="0",
        dividReserveToStockPs="0",
        dividPayDate=dates[1],
        dividStockMarketDate="",
    )
    monkeypatch.setattr(prep, "payments", lambda c: {dates[1]: payment})
    frame = pd.DataFrame(dict(session_date=dates, preclose=[25.48, 25.38], close=[25.48, 25.38]))
    notice = dict(
        code=CODE,
        notice=payment["dividPlanDate"],
        record=dates[0],
        ex=dates[1],
        cash=0.10505,
        pay=dates[1],
        url="https://example.org/actions",
    )
    ref = dict(
        code=CODE,
        ex=dates[1],
        total=452756901,
        participating=452542384,
        virtual_cash="0.10500",
        url=notice["url"],
    )
    notes = dict(notices=[notice], differential=[ref])
    (event,) = prep.rows_for(CODE, frame, [], notes, dates)
    assert event["cash_per_share_before_tax"] == 0.10505
    with pytest.raises(ValueError, match="Payment record"):
        prep.rows_for(CODE, frame, [], notes | dict(notices=[notice, notice]), dates)
    with pytest.raises(ValueError, match="notice supplement"):
        prep.rows_for(CODE, frame, [], notes | dict(notices=[notice | dict(pay=dates[0])]), dates)
    with pytest.raises(ValueError, match="reference rounding"):
        prep.rows_for(
            CODE, frame, [], notes | dict(differential=[ref | dict(virtual_cash="0.10501")]), dates
        )


def test_historical_repeat_and_exit() -> None:
    trading = pd.bdate_range("2023-01-03", periods=242).strftime("%Y-%m-%d").tolist()
    dates = trading[5:226:10]

    def model():
        return {d: [str(i) for i in range(20)] for d in dates[:-1]} | {dates[-1]: []}

    plans = {m: model() for m in study.cross.MODELS}
    study.validate_plans(plans, dates, trading)
    plans["elastic"][dates[1]][-1] = "other"
    with pytest.raises(ValueError, match="repeat mismatch"):
        study.validate_plans(plans, dates, trading)
    plans["elastic"] = model()
    plans["ols"][dates[-1]] = ["other"]
    with pytest.raises(ValueError, match="liquidation"):
        study.validate_plans(plans, dates, trading)


def test_release_date_avoids_new_shares() -> None:
    from qtrade.data.research_amihud_size import known_size

    entry = dict(
        change="2022-12-01",
        notice="2022-12-01",
        effective="2022-12-01",
        shares=10000000,
        listed=8000000,
    )
    later = entry | dict(
        change="2023-01-03", effective="2023-01-03", notice="2023-01-10", shares=11000000
    )
    assert known_size([entry, later], "2023-01-10", 3.5)["shares"] == 10000000
    assert known_size([entry, later], "2023-01-11", 3.5)["shares"] == 11000000


def test_late_restructuring_needs_settled_account() -> None:
    review = {"restructuring": [{"record": "2023-12-26"}]}
    mark = dict(date="2023-12-26", market_value=0, receivables=0)
    ledger = dict(schedule={"2023-12-07": []}, journal=[], marks=[mark])
    study.confirm_flat("2023", ledger, review)
    with pytest.raises(ValueError, match="Unsettled"):
        study.confirm_flat("2023", ledger | dict(marks=[mark | dict(market_value=1000)]), review)
    with pytest.raises(ValueError, match="Late execution"):
        study.confirm_flat(
            "2023", ledger | dict(journal=[dict(kind="fill", date="2023-12-26")]), review
        )
