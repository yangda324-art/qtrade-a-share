import json

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.amihud_size import compare, within_groups
from qtrade.data.research_amihud_size import (
    equity_query,
    known_size,
    parse,
    query,
    share_events,
    validate,
)
from scripts.study_amihud_size import coverage

CODE = "sh.600020"
DAY = "2023-01-17"


@pytest.mark.parametrize("fn", [query, equity_query])
def test_bounded_queries(fn) -> None:
    assert DAY in fn([CODE], [DAY])["filter"]
    with pytest.raises(ValueError):
        fn([CODE], ["2024-01-02"])
    with pytest.raises(ValueError):
        fn([CODE], [])


def test_price_and_units() -> None:
    row = dict(
        CLOSE_PRICE=10,
        TOTAL_SHARES=100,
        FREE_SHARES_A=50,
        TOTAL_MARKET_CAP=1000,
        NOTLIMITED_MARKETCAP_A=500,
    )
    assert validate(row, 10)["float"] == 500
    for change in (
        dict(CLOSE_PRICE=9),
        dict(TOTAL_MARKET_CAP=100),
        dict(FREE_SHARES_A=120),
        dict(NOTLIMITED_MARKETCAP_A=None),
    ):
        with pytest.raises(ValueError):
            validate(row | change, 10)


def response(rows):
    return json.dumps({"result": {"count": len(rows), "data": rows}}).encode()


def test_reject_duplicate_and_unrequested_days() -> None:
    row = dict(SECURITY_CODE=CODE[3:], TRADE_DATE=DAY)
    with pytest.raises(ValueError):
        parse(response([row, row]), [CODE], [DAY])
    with pytest.raises(ValueError):
        parse(response([row | {"TRADE_DATE": "2023-01-18"}]), [CODE], [DAY])


def test_late_disclosure_and_listing() -> None:
    old = dict(
        SECUCODE="600020.SH",
        SECURITY_CODE=CODE[3:],
        END_DATE="2022-12-10",
        NOTICE_DATE="2022-12-20",
        LISTING_DATE=None,
        TOTAL_SHARES=100,
        LISTED_A_SHARES=60,
    )
    new = old | dict(END_DATE="2022-12-31", NOTICE_DATE=DAY, LISTED_A_SHARES=70)
    later = old | dict(END_DATE="2023-01-16", LISTING_DATE="2023-01-19", LISTED_A_SHARES=90)
    events = share_events(response([later, new, old]), [CODE], [DAY, "2023-02-07"])[CODE]
    assert known_size(events, DAY, 3)["listed"] == 60
    assert known_size(events, "2023-01-18", 3)["listed"] == 70
    assert known_size(events, "2023-01-19", 3)["float"] == "270"
    assert known_size(events, "2022-12-10", 3)["status"] == "no_disclosure"
    assert known_size(events + [events[-1] | dict(listed=99)], DAY, 3)["status"] == "ambiguous"


def test_missing_eligible_stops() -> None:
    with pytest.raises(ValueError, match="Missing eligible"):
        coverage(
            {CODE: {DAY: {"status": "no_disclosure"}}},
            {CODE: {DAY: {"status": "source_missing"}}},
            {"train": {DAY: {"labels": {CODE: 0}}}},
        )


def test_future_labels_do_not_affect_selection() -> None:
    rng = np.random.default_rng(117)
    frame = pd.DataFrame(
        rng.normal(size=(80, 5)),
        columns=["amihud", "low_amount", "small_total", "small_float", "label"],
    )
    frame["label"] = frame["amihud"]
    baseline = compare(frame)
    assert baseline["stats"]["net_both"]["ic"] == pytest.approx(1)
    frame["label"] *= -1
    revised = compare(frame)
    for key, x in baseline["stats"].items():
        assert x["top"] == revised["stats"][key]["top"]
    frame["amihud"] = frame["small_total"]
    with pytest.raises(ValueError, match="Unidentified"):
        compare(frame)


def test_within_size_groups() -> None:
    x = np.arange(50)
    assert within_groups(x, x, x) == pytest.approx(4)
    assert within_groups(x, x, x // 10) == pytest.approx(0)
