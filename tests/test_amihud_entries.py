from datetime import date, timedelta
from decimal import Decimal

import pytest

from research.amihud_sources_v1.audit_entries import audit


def test_entry_group_carries_through_partial_sale_and_entitlement() -> None:
    days = [(date(2022, 1, 1) + timedelta(days=i)).isoformat() for i in range(63)]
    stocks = [f"sh.60{i:04}" for i in range(11)]
    a, b = stocks[0], stocks[-1]
    history = {
        c: [
            dict(session_date=d, open=10, close=10, amount=i + 1, observed_activity_blocked=False)
            for d in days
        ]
        for i, c in enumerate(stocks)
    }
    signal, buy, sale, end = days[-4:]
    marks = [
        dict(date=d, market_value=v) for d, v in zip(days[-4:], [0, 3000, 2000, 1000], strict=True)
    ]
    ledger = {
        "marks": marks,
        "schedule": {signal: [a, b]},
        "journal": [
            dict(kind="fill", date=buy, side="buy", code=a, notional=2000, quantity=200, fee=5),
            dict(kind="fill", date=buy, side="buy", code=b, notional=1000, quantity=100, fee=5),
            dict(
                kind="ex_entitlement",
                date=sale,
                code=a,
                whole_shares=0,
                cash_receivable=10,
                tax_reserve=2,
            ),
            dict(kind="fill", date=sale, side="sell", code=a, notional=1010, quantity=100, fee=5),
            dict(kind="fill", date=end, side="sell", code=a, notional=1020, quantity=100, fee=5),
        ],
    }
    result = {
        "periods": [{"date": signal, "stats": {"low_amount": {"overlap": 1}}}],
        "contribution": {a: 23, b: -5},
    }
    panel = {signal: {"labels": stocks}}
    groups = audit(ledger, panel, history, result)
    assert groups["both"]["closed_net"] == Decimal(23)
    assert groups["both"]["market_value_days"] == 3000
    assert groups["only_amihud"]["closed"] == 0
    assert groups["only_amihud"]["marked_net"] == -5
    marks[-1]["market_value"] = 0
    with pytest.raises(ValueError, match="exposure"):
        audit(ledger, panel, history, result)
