"""手动模拟交易服务测试。"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest
from sqlalchemy import select

from qtrade.core import config as cfg
from qtrade.core.exceptions import DataError, QtradeError, RiskRejected, RunAlreadyActiveError
from qtrade.core.time import MARKET_TZ, utcnow
from qtrade.data.adapters.base import Quote
from qtrade.persistence import session_scope
from qtrade.persistence.models import (
    AccountSnapshot,
    OrderRecord,
    OrderStatus,
    PositionSnapshot,
    StrategyRun,
    TradeFill,
)
from qtrade.runtime.manual_trading import MANUAL_STRATEGY_ID, ManualTradingService
from qtrade.runtime.run_lock import RunProcessLock

SYM = "000001.SZ"


def _market_dt_to_utc_naive(year: int, month: int, day: int, hour: int, minute: int):
    return datetime(year, month, day, hour, minute, tzinfo=MARKET_TZ).astimezone(timezone.utc).replace(tzinfo=None)


def _shift_run_audit_times(run_id: int, delta: timedelta) -> None:
    """整体移动一个 run 的快照与成交时间，保持审计时序一致。"""
    with session_scope() as s:
        for snap in s.scalars(select(AccountSnapshot).where(AccountSnapshot.run_id == run_id)).all():
            snap.ts += delta
        for snap in s.scalars(select(PositionSnapshot).where(PositionSnapshot.run_id == run_id)).all():
            snap.ts += delta
        for fill in s.scalars(
            select(TradeFill).join(OrderRecord).where(OrderRecord.run_id == run_id)
        ).all():
            fill.filled_at += delta


def _set_run_audit_time(run_id: int, ts: datetime) -> None:
    """把一个 run 的快照与成交放到同一测试时点。"""
    with session_scope() as s:
        for snap in s.scalars(select(AccountSnapshot).where(AccountSnapshot.run_id == run_id)).all():
            snap.ts = ts
        for snap in s.scalars(select(PositionSnapshot).where(PositionSnapshot.run_id == run_id)).all():
            snap.ts = ts
        for fill in s.scalars(
            select(TradeFill).join(OrderRecord).where(OrderRecord.run_id == run_id)
        ).all():
            fill.filled_at = ts


class _QuoteLoader:
    def __init__(
        self,
        *,
        price: float = 11.0,
        empty: bool = False,
        source: str = "test",
        quote_age_seconds: int = 0,
    ) -> None:
        self.price = price
        self.empty = empty
        self.source = source
        self.quote_age_seconds = quote_age_seconds
        self.calls: list[list[str]] = []

    def get_quotes(self, symbols: list[str]) -> dict[str, Quote]:
        self.calls.append(symbols)
        if self.empty:
            return {}
        now = utcnow()
        fetched_at = now - timedelta(seconds=self.quote_age_seconds)
        return {
            sym: Quote(
                symbol=sym,
                price=self.price,
                open=self.price,
                high=self.price * 1.01,
                low=self.price * 0.99,
                prev_close=self.price,
                volume=1_000_000,
                amount=self.price * 1_000_000,
                ts=fetched_at,
                fetched_at=fetched_at,
                source=self.source,
            )
            for sym in symbols
        }

    def set_price(self, price: float) -> None:
        self.price = price


@pytest.fixture(autouse=True)
def _mock_open_trading_session(monkeypatch):
    """手动交易单元测默认在盘中运行；盘外拦截由专门用例覆盖。"""
    monkeypatch.setattr("qtrade.runtime.manual_trading.realtime_session_reject_reason", lambda now=None: None)
    monkeypatch.setattr("qtrade.data.adapters.base.realtime_session_reject_reason", lambda now=None: None)


def test_manual_market_buy_writes_order_and_snapshot():
    service = ManualTradingService(loader=_QuoteLoader(price=11.0), initial_cash=100_000.0)

    result = service.place_market_order(symbol="000001", side="buy", quantity=1000)

    assert result.ok
    assert result.symbol == SYM
    assert result.side == "BUY"
    assert result.filled_quantity == 1000
    assert result.avg_fill_price is not None
    assert result.account["cash"] < 100_000

    with session_scope() as s:
        orders = s.scalars(
            select(OrderRecord).where(OrderRecord.strategy_id == MANUAL_STRATEGY_ID)
        ).all()
        assert len(orders) == 1
        assert orders[0].status == OrderStatus.FILLED
        assert orders[0].run_id == result.run_id

        snaps = s.scalars(
            select(AccountSnapshot).where(AccountSnapshot.run_id == result.run_id)
        ).all()
        assert len(snaps) == 1
        assert snaps[0].cash < Decimal("100000")


def test_manual_sell_without_available_shares_is_rejected():
    service = ManualTradingService(loader=_QuoteLoader(price=11.0), initial_cash=100_000.0)

    with pytest.raises(RiskRejected) as exc:
        service.place_market_order(symbol="000001", side="SELL", quantity=1000)

    assert exc.value.rule == "risk_check"
    assert "可卖" in exc.value.detail


def test_manual_position_unlocks_after_overnight_snapshot():
    service = ManualTradingService(loader=_QuoteLoader(price=11.0), initial_cash=100_000.0)
    buy = service.place_market_order(symbol="000001", side="BUY", quantity=1000)

    _shift_run_audit_times(buy.run_id, -timedelta(days=1))

    service_next_day = ManualTradingService(loader=_QuoteLoader(price=11.5), initial_cash=100_000.0)
    sell = service_next_day.place_market_order(symbol="000001", side="SELL", quantity=1000)

    assert sell.ok
    assert sell.side == "SELL"
    assert sell.filled_quantity == 1000


def test_manual_t1_does_not_unlock_when_only_utc_date_changed(monkeypatch):
    market_day = datetime(2026, 5, 10).date()
    same_market_day_utc = _market_dt_to_utc_naive(2026, 5, 10, 0, 30)
    monkeypatch.setattr("qtrade.runtime.state.market_today", lambda: market_day)
    monkeypatch.setattr("qtrade.runtime.manual_trading.market_today", lambda: market_day)

    service = ManualTradingService(loader=_QuoteLoader(price=11.0), initial_cash=100_000.0)
    buy = service.place_market_order(symbol="000001", side="BUY", quantity=1000)

    _set_run_audit_time(buy.run_id, same_market_day_utc)

    service_same_market_day = ManualTradingService(loader=_QuoteLoader(price=11.5), initial_cash=100_000.0)
    with pytest.raises(RiskRejected) as exc:
        service_same_market_day.place_market_order(symbol="000001", side="SELL", quantity=1000)

    assert "可卖" in exc.value.detail


def test_manual_quote_missing_raises_data_error():
    service = ManualTradingService(loader=_QuoteLoader(empty=True))

    with pytest.raises(DataError):
        service.get_quote("000001")


def test_manual_limit_buy_pending_freezes_cash():
    service = ManualTradingService(loader=_QuoteLoader(price=11.0), initial_cash=100_000.0)

    result = service.place_limit_order(symbol="000001", side="BUY", quantity=1000, limit_price=10.5)

    assert result.pending
    assert result.order_type == "LIMIT"
    assert result.limit_price == 10.5

    with session_scope() as s:
        order = s.get(OrderRecord, result.order_id)
        assert order.status == OrderStatus.SUBMITTED
        assert float(order.limit_price) == 10.5

        snap = s.scalars(
            select(AccountSnapshot)
            .where(AccountSnapshot.run_id == result.run_id)
            .order_by(AccountSnapshot.ts.desc())
        ).first()
        assert snap.frozen_cash > Decimal("0")
        assert snap.cash < Decimal("100000")


def test_manual_limit_buy_matches_after_price_crosses():
    loader = _QuoteLoader(price=11.0)
    service = ManualTradingService(loader=loader, initial_cash=100_000.0)
    pending = service.place_limit_order(symbol="000001", side="BUY", quantity=1000, limit_price=10.5)

    loader.set_price(10.0)
    matched = service.match_open_limit_orders()

    assert len(matched) == 1
    assert matched[0].order_id == pending.order_id
    assert matched[0].ok
    assert matched[0].avg_fill_price == 10.0

    with session_scope() as s:
        order = s.get(OrderRecord, pending.order_id)
        assert order.status == OrderStatus.FILLED
        assert order.filled_quantity == 1000
        fills = s.scalars(select(TradeFill).where(TradeFill.order_id == pending.order_id)).all()
        assert len(fills) == 1

        snap = s.scalars(
            select(AccountSnapshot)
            .where(AccountSnapshot.run_id == pending.run_id)
            .order_by(AccountSnapshot.ts.desc())
        ).first()
        assert snap.frozen_cash == Decimal("0.0000")


def test_manual_day_limit_expires_on_next_market_date_and_releases_cash():
    loader = _QuoteLoader(price=11.0)
    service = ManualTradingService(loader=loader, initial_cash=100_000.0)
    pending = service.place_limit_order(symbol="000001", side="BUY", quantity=1000, limit_price=10.5)

    with session_scope() as s:
        order = s.get(OrderRecord, pending.order_id)
        order.created_at -= timedelta(days=1)

    assert service.match_open_limit_orders() == []
    with session_scope() as s:
        order = s.get(OrderRecord, pending.order_id)
        assert order.status == OrderStatus.EXPIRED
        latest = s.scalars(
            select(AccountSnapshot)
            .where(AccountSnapshot.run_id == pending.run_id)
            .order_by(AccountSnapshot.ts.desc())
        ).first()
        assert latest.cash == Decimal("100000.0000")
        assert latest.frozen_cash == Decimal("0.0000")


def test_manual_limit_fill_rechecks_aggregate_position_risk():
    loader = _QuoteLoader(price=11.0)
    service = ManualTradingService(loader=loader, initial_cash=100_000.0)
    first = service.place_limit_order(symbol="000001", side="BUY", quantity=2000, limit_price=10.5)
    second = service.place_limit_order(symbol="000001", side="BUY", quantity=2000, limit_price=10.5)
    assert first.pending and second.pending

    loader.set_price(10.0)
    processed = service.match_open_limit_orders()

    assert sorted(result.status for result in processed) == [OrderStatus.FILLED.value, OrderStatus.REJECTED.value]
    filled = next(result for result in processed if result.ok)
    rejected = next(result for result in processed if result.status == OrderStatus.REJECTED.value)
    assert filled.filled_quantity == 2000
    assert "final risk rejected" in (rejected.reject_reason or "")
    assert rejected.account["frozen_cash"] == 0.0


def test_manual_pending_and_cancel_are_scoped_to_current_run():
    loader = _QuoteLoader(price=11.0)
    old_service = ManualTradingService(loader=loader, initial_cash=100_000.0)
    old_order = old_service.place_limit_order(
        symbol="000001",
        side="BUY",
        quantity=1000,
        limit_price=10.5,
    )
    with session_scope() as s:
        old_run = s.get(StrategyRun, old_order.run_id)
        old_run.ended_at = utcnow()

    current_service = ManualTradingService(loader=loader, initial_cash=100_000.0)
    current_order = current_service.place_limit_order(
        symbol="000001",
        side="BUY",
        quantity=1000,
        limit_price=9.0,
    )
    loader.set_price(10.0)

    assert current_service.match_open_limit_orders() == []
    with pytest.raises(QtradeError, match="当前 run"):
        current_service.cancel_order(old_order.order_id)
    with session_scope() as s:
        assert s.get(OrderRecord, old_order.order_id).status == OrderStatus.SUBMITTED
        assert s.get(OrderRecord, current_order.order_id).status == OrderStatus.SUBMITTED


def test_manual_limit_order_rejects_cached_quote():
    loader = _QuoteLoader(price=9.0, source="cache_daily_close")
    service = ManualTradingService(loader=loader, initial_cash=100_000.0)

    with pytest.raises(DataError, match="缓存价不能用于实时模拟成交"):
        service.place_limit_order(symbol="000001", side="BUY", quantity=1000, limit_price=10.5)
    with session_scope() as s:
        orders = s.scalars(select(OrderRecord)).all()
        assert orders == []


def test_manual_market_order_rejects_cached_quote():
    loader = _QuoteLoader(price=9.0, source="cache_daily_close")
    service = ManualTradingService(loader=loader, initial_cash=100_000.0)

    with pytest.raises(DataError, match="缓存价不能用于市价模拟成交"):
        service.place_market_order(symbol="000001", side="BUY", quantity=1000)


def test_manual_market_order_rejects_stale_quote():
    loader = _QuoteLoader(price=9.0, quote_age_seconds=120)
    service = ManualTradingService(loader=loader, initial_cash=100_000.0)

    with pytest.raises(DataError, match="行情已过期"):
        service.place_market_order(symbol="000001", side="BUY", quantity=1000)


def test_manual_market_order_rejects_price_deviation_from_displayed_quote():
    loader = _QuoteLoader(price=10.10)
    service = ManualTradingService(loader=loader, initial_cash=100_000.0, max_price_deviation_bps=50)

    with pytest.raises(DataError, match="价格偏离过大"):
        service.place_market_order(
            symbol="000001",
            side="BUY",
            quantity=1000,
            expected_price=10.00,
        )


def test_manual_price_deviation_threshold_comes_from_settings(monkeypatch):
    monkeypatch.setenv("QTRADE_TRADING__REALTIME__MAX_PRICE_DEVIATION_BPS", "25")
    cfg.get_settings.cache_clear()

    loader = _QuoteLoader(price=10.03)
    service = ManualTradingService(loader=loader, initial_cash=100_000.0)

    assert service.max_price_deviation_bps == 25
    with pytest.raises(DataError, match="价格偏离过大"):
        service.place_market_order(
            symbol="000001",
            side="BUY",
            quantity=1000,
            expected_price=10.00,
        )


def test_manual_limit_immediate_fill_rejects_price_deviation_from_displayed_quote():
    loader = _QuoteLoader(price=10.00)
    service = ManualTradingService(loader=loader, initial_cash=100_000.0, max_price_deviation_bps=50)

    with pytest.raises(DataError, match="价格偏离过大"):
        service.place_limit_order(
            symbol="000001",
            side="BUY",
            quantity=1000,
            limit_price=10.50,
            expected_price=11.00,
        )


def test_manual_pending_limit_order_allows_display_price_deviation():
    loader = _QuoteLoader(price=11.00)
    service = ManualTradingService(loader=loader, initial_cash=100_000.0, max_price_deviation_bps=50)

    result = service.place_limit_order(
        symbol="000001",
        side="BUY",
        quantity=1000,
        limit_price=10.50,
        expected_price=10.00,
    )

    assert result.pending


def test_manual_limit_order_rejects_stale_quote():
    loader = _QuoteLoader(price=9.0, quote_age_seconds=120)
    service = ManualTradingService(loader=loader, initial_cash=100_000.0)

    with pytest.raises(DataError, match="行情已过期"):
        service.place_limit_order(symbol="000001", side="BUY", quantity=1000, limit_price=10.5)
    with session_scope() as s:
        orders = s.scalars(select(OrderRecord)).all()
        assert orders == []


def test_manual_orders_are_rejected_outside_trading_session(monkeypatch):
    loader = _QuoteLoader(price=11.0)
    service = ManualTradingService(loader=loader, initial_cash=100_000.0)
    monkeypatch.setattr(
        "qtrade.runtime.manual_trading.realtime_session_reject_reason",
        lambda now=None: "outside_trading_session",
    )

    with pytest.raises(DataError, match="当前不在 A 股交易时段"):
        service.place_market_order(symbol="000001", side="BUY", quantity=1000)
    with pytest.raises(DataError, match="当前不在 A 股交易时段"):
        service.place_limit_order(symbol="000001", side="BUY", quantity=1000, limit_price=10.5)

    assert loader.calls == []


def test_manual_mutation_is_blocked_when_another_process_owns_run_lock():
    loader = _QuoteLoader(price=11.0)
    service = ManualTradingService(loader=loader, initial_cash=100_000.0)
    blocker = RunProcessLock(strategy_id=service.state.strategy_id, mode=service.state.mode)

    with blocker, pytest.raises(RunAlreadyActiveError):
        service.place_market_order(symbol="000001", side="BUY", quantity=1000)

    assert loader.calls == []


def test_manual_limit_match_is_skipped_outside_trading_session(monkeypatch):
    loader = _QuoteLoader(price=11.0)
    service = ManualTradingService(loader=loader, initial_cash=100_000.0)
    pending = service.place_limit_order(symbol="000001", side="BUY", quantity=1000, limit_price=10.5)
    calls_before = len(loader.calls)
    monkeypatch.setattr(
        "qtrade.runtime.manual_trading.realtime_session_reject_reason",
        lambda now=None: "outside_trading_session",
    )

    loader.set_price(10.0)
    assert service.match_open_limit_orders() == []
    assert len(loader.calls) == calls_before
    with session_scope() as s:
        assert s.get(OrderRecord, pending.order_id).status == OrderStatus.SUBMITTED


def test_manual_cancel_limit_buy_releases_frozen_cash():
    service = ManualTradingService(loader=_QuoteLoader(price=11.0), initial_cash=100_000.0)
    pending = service.place_limit_order(symbol="000001", side="BUY", quantity=1000, limit_price=10.5)

    cancelled = service.cancel_order(pending.order_id)

    assert cancelled.status == OrderStatus.CANCELLED.value
    with session_scope() as s:
        order = s.get(OrderRecord, pending.order_id)
        assert order.status == OrderStatus.CANCELLED
        snap = s.scalars(
            select(AccountSnapshot)
            .where(AccountSnapshot.run_id == pending.run_id)
            .order_by(AccountSnapshot.ts.desc())
        ).first()
        assert snap.frozen_cash == Decimal("0.0000")
        assert snap.cash == Decimal("100000.0000")


def test_manual_limit_buy_write_failure_rolls_back_freeze():
    service = ManualTradingService(loader=_QuoteLoader(price=11.0), initial_cash=100_000.0)
    original_write = service._write_order
    calls = 0

    def fail_once(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("db write failed")
        return original_write(**kwargs)

    service._write_order = fail_once
    result = service.place_limit_order(symbol="000001", side="BUY", quantity=1000, limit_price=10.5)

    assert result.status == OrderStatus.REJECTED.value
    assert result.account["cash"] == 100000.0
    assert result.account["frozen_cash"] == 0.0


def test_manual_limit_sell_write_failure_rolls_back_available_lock():
    loader = _QuoteLoader(price=11.0)
    service = ManualTradingService(loader=loader, initial_cash=100_000.0)
    buy = service.place_market_order(symbol="000001", side="BUY", quantity=1000)

    _shift_run_audit_times(buy.run_id, -timedelta(days=1))

    service_next_day = ManualTradingService(loader=loader, initial_cash=100_000.0)
    original_write = service_next_day._write_order
    calls = 0

    def fail_once(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("db write failed")
        return original_write(**kwargs)

    service_next_day._write_order = fail_once
    result = service_next_day.place_limit_order(
        symbol="000001",
        side="SELL",
        quantity=600,
        limit_price=12.0,
    )

    assert result.status == OrderStatus.REJECTED.value
    assert result.account["positions"][SYM]["available"] == 1000


def test_manual_limit_sell_reserves_then_fills_after_t1():
    loader = _QuoteLoader(price=11.0)
    service = ManualTradingService(loader=loader, initial_cash=100_000.0)
    buy = service.place_market_order(symbol="000001", side="BUY", quantity=1000)

    _shift_run_audit_times(buy.run_id, -timedelta(days=1))

    service_next_day = ManualTradingService(loader=loader, initial_cash=100_000.0)
    pending = service_next_day.place_limit_order(
        symbol="000001",
        side="SELL",
        quantity=1000,
        limit_price=12.0,
    )

    assert pending.pending
    loader.set_price(12.5)
    matched = service_next_day.match_open_limit_orders()

    assert len(matched) == 1
    assert matched[0].ok
    assert matched[0].side == "SELL"
