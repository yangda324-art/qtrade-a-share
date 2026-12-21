"""Check attribution on explicit, synthetic, event-linked marks."""

import pytest

from qtrade.backtest.low_vol_robustness import (
    _advance,
    benchmark_stats,
    control_stats,
    matched_path,
    paired_blocks,
    random_schedule,
)


def test_overnight_precedes_switch_and_fill_price_not_close_determines_weight():
    days = ["a", "b", "c", "d"]
    tape = {
        "b": {"H": dict(open=10, close=11), "A": dict(open=8, close=10)},
        "c": {
            "H": dict(open=11, close=12),
            "A": dict(open=9, preclose=10),
            "B": dict(open=20, close=22),
        },
        "d": {"B": dict(open=22, preclose=22)},
    }
    journal = [
        dict(
            kind="fill", side="buy", date="b", code="H", quantity=100000, notional=1000000, fee=100
        ),
        dict(
            kind="fill", side="sell", date="d", code="H", quantity=100000, notional=1200000, fee=100
        ),
    ]
    ledger = dict(
        schedule={"a": ["H"], "b": ["H"], "c": []},
        marks=[
            dict(date=d, market_value=mv, net_assets=nav)
            for d, mv, nav in zip(
                days, [0, 1100000, 1200000, 0], [3500000, 3599900, 3699900, 3699800], strict=True
            )
        ],
        journal=journal,
    )
    eligible = {"a": ["A"], "b": ["B"]}
    path = matched_path(ledger, eligible, tape, {}, {})
    assert path[1]["overnight_weight"] == 0
    assert path[1]["benchmark"] == pytest.approx(0.25 * 1000000 / 3499900)
    w = 1100000 / 3599900
    assert path[2]["benchmark"] == pytest.approx((1 - w * 0.1) * (1 + w * 0.1) - 1)
    assert path[3]["intraday_weight"] == 0
    controls = {"example": dict(exposure=0.5, turnover=3, **{"return": 0.03})}
    account = {"return": 3699800 / 3500000 - 1, "exposure": (w + 1200000 / 3699900) / 4}
    assert benchmark_stats(path, account, controls)["controls"]["beat"] == 1
    ledger["marks"][1]["net_assets"] += 100
    with pytest.raises(ValueError, match="Unreconciled"):
        matched_path(ledger, eligible, tape, {}, {})


def test_drifting_weights_and_cash_is_not_reinvested_in_ex_dividend_name():
    basket = {"A": 1.0, "B": 1.0}
    tape = {
        "b": {"A": dict(open=5, close=10), "B": dict(open=10, close=10)},
        "c": {"A": dict(open=4.5, close=9), "B": dict(open=10, close=10, preclose=10)},
    }
    actions = {
        ("A", "c"): dict(
            record_date="b",
            announcement_date="a",
            share_multiplier=2,
            cash_per_share_before_tax=1,
        )
    }

    def advance(d, overnight):
        return _advance(basket, tape, d, {}, overnight=overnight, previous="b", actions=actions)

    assert advance("b", False) == pytest.approx(0.5)
    assert advance("c", True) == pytest.approx(0)
    assert basket == pytest.approx(dict(A=1.8, B=1))
    assert advance("c", False) == pytest.approx(1.8 / 2.8)
    actions["A", "c"]["announcement_date"] = "c"
    with pytest.raises(ValueError, match="entitlement"):
        advance("c", True)


def test_opening_rights_tax_and_receivable_dont_double_count():
    journal = [
        dict(kind="fill", date="b", code="H", quantity=100000, side="buy", notional=1000000, fee=0),
        dict(
            kind="ex_entitlement",
            date="c",
            code="H",
            whole_shares=100000,
            cash_receivable=100000,
            tax_reserve=20000,
        ),
        dict(kind="dividend_paid", date="c", code="H", cash=100000),
        dict(kind="fill", date="d", code="H", quantity=200000, side="sell", notional=900000, fee=0),
    ]
    tape = {
        "b": {"H": dict(open=10, close=10)},
        "c": {"H": dict(open=4.5, close=4.5)},
        "d": {"H": dict(open=4.5, preclose=4.5)},
    }
    actions = {
        ("H", "c"): dict(
            record_date="b",
            announcement_date="a",
            share_multiplier=2,
            cash_per_share_before_tax=1,
        )
    }
    ledger = dict(
        schedule={"a": ["H"], "c": []},
        journal=journal,
        marks=[
            dict(date=d, market_value=mv, net_assets=nav)
            for d, mv, nav in zip(
                "abcd", [0, 1000000, 900000, 0], [3500000, 3500000, 3480000, 3480000], strict=True
            )
        ],
    )
    path = matched_path(ledger, {"a": ["H"]}, tape, actions, {})
    assert path[2]["intraday_weight"] == pytest.approx(900000 / 3480000)
    assert path[2]["strategy"] < 0 and path[2]["benchmark"] == 0


def test_neutral_draw_is_repeatable_and_does_not_use_future_names():
    names = [str(i) for i in range(80)]
    eligible = {"a": names, "b": names}
    plan = {"a": names[:20], "b": names[7:27], "c": []}
    result = random_schedule("pool", "0", eligible, plan)
    assert result == random_schedule("pool", "0", dict(a=names[::-1], b=names), plan)
    assert len(set(result["a"]) & set(result["b"])) == 13
    assert result["c"] == []
    plan["b"] = names[30:50]
    assert result["a"] == random_schedule("pool", "0", eligible, plan)["a"]


def test_blocks_weight_years_equally_and_missing_accounts_are_not_discarded():
    paths = {
        y: [dict(strategy=v, benchmark=0.001)] * 242 for y, v in [("2023", 0.001), ("2024", 0.003)]
    }
    assert paired_blocks(paths)["ci95"] == pytest.approx([0.252] * 2)
    paths["2023"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        paired_blocks(paths)
    assert "invalid" in control_stats({"bad": {"invalid": "unsettled"}}, 0.1)
