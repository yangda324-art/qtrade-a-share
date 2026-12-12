from __future__ import annotations

from sqlalchemy import select

from qtrade.persistence import session_scope
from qtrade.persistence.models import OrderRecord, OrderStatus, TickLog
from qtrade.runtime.paper_smoke import run_paper_smoke_check


def test_paper_smoke_exercises_strategy_market_limit_and_stale_paths():
    report = run_paper_smoke_check(symbol="000001", isolated=False)

    assert report.overall_status == "PASS"
    assert not report.has_failures
    assert [item.name for item in report.items] == [
        "双均线策略链路",
        "市价单链路",
        "限价单挂单/成交",
        "过期行情保护",
    ]
    assert all(item.status == "PASS" for item in report.items)

    with session_scope() as s:
        orders = s.scalars(select(OrderRecord)).all()
        ticks = s.scalars(select(TickLog)).all()

    assert len(orders) == 3
    assert len(ticks) == 5
    ma_order = next(order for order in orders if order.strategy_id == "paper_smoke_ma_cross_v1")
    assert ma_order.status == OrderStatus.FILLED
    assert ma_order.filled_quantity == 1300
    assert any(tick.per_symbol_json[0].get("skip_reason") == "stale_quote" for tick in ticks)


def test_paper_smoke_ma_cross_scales_order_with_initial_cash():
    report = run_paper_smoke_check(
        symbol="000001",
        initial_cash=50_000.0,
        isolated=False,
    )

    assert report.overall_status == "PASS"
    with session_scope() as s:
        ma_order = s.scalars(
            select(OrderRecord).where(OrderRecord.strategy_id == "paper_smoke_ma_cross_v1")
        ).one()

    assert ma_order.status == OrderStatus.FILLED
    assert ma_order.filled_quantity == 600
