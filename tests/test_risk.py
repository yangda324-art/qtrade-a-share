"""风控引擎测试。"""
from datetime import datetime
from decimal import Decimal

from qtrade.execution.account import Account
from qtrade.risk.engine import RiskEngine
from qtrade.risk.policies import OrderPolicy, PositionPolicy, RiskPolicies


def _engine(**override):
    return RiskEngine(policies=RiskPolicies(**override))


def test_max_order_value_blocks_large_orders():
    e = _engine()
    acct = Account(initial_cash=Decimal("1000000"))
    d = e.check_pre_trade(symbol="600519.SH", side="BUY", quantity=100, price=2000.0, account=acct)
    # 单笔 200000 > 默认 50000 上限
    assert not d.passed
    assert d.rule == "max_order_value"


def test_lot_size_must_be_100x():
    e = _engine()
    acct = Account(initial_cash=Decimal("1000000"))
    d = e.check_pre_trade(symbol="600519.SH", side="BUY", quantity=150, price=10.0, account=acct)
    assert not d.passed
    assert d.rule == "lot_size"


def test_sell_allows_odd_lot_cleanup():
    e = _engine()
    acct = Account(initial_cash=Decimal("100000"))
    pos = acct.positions.get("000001.SZ")
    pos.quantity = 150
    pos.available = 150
    pos.avg_cost = Decimal("10")
    pos.market_price = Decimal("10")

    d = e.check_pre_trade(symbol="000001.SZ", side="SELL", quantity=150, price=10.0, account=acct)
    assert d.passed, d.detail


def test_min_cash_reserve_blocks_full_position():
    e = _engine()
    acct = Account(initial_cash=Decimal("10000"))
    # 全仓买 → 无现金保留 → 失败
    d = e.check_pre_trade(symbol="000001.SZ", side="BUY", quantity=900, price=10.0, account=acct)
    assert not d.passed
    assert d.rule in {"min_cash_reserve", "max_pct_per_symbol"}


def test_passes_normal_order():
    e = _engine()
    acct = Account(initial_cash=Decimal("100000"))
    d = e.check_pre_trade(symbol="000001.SZ", side="BUY", quantity=200, price=10.0, account=acct)
    assert d.passed, d.detail


def test_final_recheck_does_not_consume_or_hit_daily_order_count():
    e = _engine(order=OrderPolicy(max_orders_per_day=1))
    acct = Account(initial_cash=Decimal("100000"))

    submitted = e.check_pre_trade(
        symbol="000001.SZ",
        side="BUY",
        quantity=200,
        price=10.0,
        account=acct,
    )
    final_check = e.check_pre_trade(
        symbol="000001.SZ",
        side="BUY",
        quantity=200,
        price=10.0,
        account=acct,
        record_order=False,
    )
    next_order = e.check_pre_trade(
        symbol="000002.SZ",
        side="BUY",
        quantity=200,
        price=10.0,
        account=acct,
    )

    assert submitted.passed
    assert final_check.passed
    assert not next_order.passed
    assert next_order.rule == "max_orders_per_day"


def test_trailing_stop_uses_position_high_water():
    e = _engine(
        position=PositionPolicy(
            stop_loss_pct=0.50,
            trailing_stop_pct=0.10,
            take_profit_pct=0.90,
        )
    )
    acct = Account(initial_cash=Decimal("100000"))
    pos = acct.positions.get("000001.SZ")
    pos.quantity = 100
    pos.available = 100
    pos.avg_cost = Decimal("10")
    pos.market_price = Decimal("12")

    assert e.check_in_trade(acct.positions).actions == []
    pos.market_price = Decimal("10.70")
    actions = e.check_in_trade(acct.positions).actions

    assert len(actions) == 1
    assert actions[0]["type"] == "trailing_stop"
    assert actions[0]["quantity"] == 100


def test_account_circuit_allows_only_explicit_reduce_only_sell():
    e = _engine()
    acct = Account(initial_cash=Decimal("0"))
    pos = acct.positions.get("000001.SZ")
    pos.quantity = 100
    pos.available = 100
    pos.avg_cost = Decimal("10")
    pos.market_price = Decimal("10")
    ts = datetime(2026, 7, 10, 2, 0)
    assert e.check_account(acct, ts=ts).passed

    pos.market_price = Decimal("8")
    tripped = e.check_account(acct, ts=ts)
    blocked = e.check_pre_trade(
        symbol="000001.SZ",
        side="SELL",
        quantity=100,
        price=8.0,
        account=acct,
    )
    reduce_only = e.check_pre_trade(
        symbol="000001.SZ",
        side="SELL",
        quantity=100,
        price=8.0,
        account=acct,
        reduce_only=True,
    )

    assert not tripped.passed
    assert not blocked.passed
    assert reduce_only.passed
