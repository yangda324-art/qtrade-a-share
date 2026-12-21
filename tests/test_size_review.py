import json

import pytest

from qtrade.backtest.size_review import evaluate
from qtrade.data.research_amihud_size import known_size
from qtrade.data.research_size_review import LAST_SIGNAL, params, parse

CODE = "sh.600368"
OLD = dict(
    change="2023-06-14", notice="2023-06-08", effective="2023-06-14", shares=1000, listed=800
)
FIRST = dict(
    SECUCODE="600368.SH",
    SECURITY_CODE="600368",
    END_DATE=OLD["change"],
    NOTICE_DATE=OLD["notice"],
    LISTING_DATE=None,
    TOTAL_SHARES=1000,
    LISTED_A_SHARES=800,
)


def history(*rows, pages=1):
    blob = json.dumps(dict(result=dict(data=rows, pages=pages, count=len(rows)))).encode()
    return parse(blob, [CODE], {CODE: [OLD]})[CODE]


def test_late_notice_and_actual_listing_date():
    late = FIRST | dict(END_DATE="2023-12-10", NOTICE_DATE="2024-01-02", LISTED_A_SHARES=850)
    lock = FIRST | dict(
        END_DATE="2024-01-05",
        NOTICE_DATE="2024-01-04",
        LISTING_DATE="2024-01-17",
        LISTED_A_SHARES=900,
    )
    events = history(lock, FIRST, late)
    assert known_size(events, "2024-01-02", 2)["listed"] == 800
    assert known_size(events, "2024-01-16", 2)["listed"] == 850
    assert known_size(events, "2024-01-17", 2)["listed"] == 900
    assert f"NOTICE_DATE<'{LAST_SIGNAL}'" in params([CODE])["filter"]


def test_revisions_unregistered_names_and_missing_pages_fail_closed():
    with pytest.raises(ValueError, match="changed"):
        history(FIRST | dict(LISTED_A_SHARES=900))
    with pytest.raises(ValueError, match="Unexpected symbol"):
        history(FIRST | dict(SECUCODE="600369.SH"))
    with pytest.raises(ValueError, match="Truncated"):
        history(FIRST, pages=2)
    with pytest.raises(ValueError, match="Unexpected date"):
        history(FIRST, FIRST | dict(NOTICE_DATE=LAST_SIGNAL))


def account(share, sharpe=0.8, **other):
    top = dict(net_share=share, remaining=1)
    return (
        dict(
            audit=dict(concentration=dict(top={"3": top})),
            exposure=0.5,
            annualized=0.04,
            sharpe=sharpe,
            drawdown=0.17,
        )
        | other
    )


def test_review_gates_do_not_pass_undefined_metrics():
    new = account(0.7, annualized=0.045, exposure=0.52)
    assert evaluate(account(0.65), new)["passed"]
    assert not evaluate(account(0.65), new | dict(annualized=0.044999))["passed"]
    assert not evaluate(account(0.65), new | dict(drawdown=0.19001))["passed"]
    assert not evaluate(account(0.65, sharpe=None), new)["checks"]["sharpe"]
    assert not evaluate(account(None), new)["checks"]["concentration"]
    assert not evaluate(account(0.65), account(None))["checks"]["concentration"]
    assert not evaluate(account(0.65), {"invalid": "unsettled_claim"})["passed"]
