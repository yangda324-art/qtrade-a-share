"""LiveRunner 集成测试：用 fake adapter + fake strategy 验证全链路。

测试设计原则：
- **不耦合具体策略**——用一个"按需返回 BUY/SELL/HOLD 信号"的可控 strategy
- **不耦合真实数据源**——用 fake adapter 返回固定快照
- 重点验证：行情→策略→风控→OMS→Broker→SQLite 的数据流是否正确
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select

from qtrade.core import config as cfg
from qtrade.core.exceptions import RunAlreadyActiveError
from qtrade.core.time import MARKET_TZ, market_today
from qtrade.data import cache as bar_cache
from qtrade.data.adapters.base import DataAdapter, Quote
from qtrade.data.loader import DataLoader
from qtrade.data.schema import AdjustMode
from qtrade.execution.account import Account
from qtrade.execution.broker.paper import PaperBroker
from qtrade.persistence import init_db, session_scope
from qtrade.persistence.models import (
    AccountSnapshot,
    AgentDecision,
    DecisionAction,
    OrderRecord,
    OrderSide,
    OrderStatus,
    OrderType,
    PositionSnapshot,
    StrategyRun,
    TickLog,
    TradeFill,
)
from qtrade.risk.engine import RiskEngine
from qtrade.risk.policies import AccountPolicy, OrderPolicy, RiskPolicies
from qtrade.runtime.live_runner import LiveRunner
from qtrade.runtime.state import StateManager
from qtrade.strategies.base import Signal, Strategy, StrategyContext

SYM = "000001.SZ"


def _market_dt_to_utc_naive(year: int, month: int, day: int, hour: int, minute: int):
    return datetime(year, month, day, hour, minute, tzinfo=MARKET_TZ).astimezone(timezone.utc).replace(tzinfo=None)


# -------------------- Fakes --------------------


def _flat_history(n: int = 30) -> pd.DataFrame:
    """平价历史数据，仅用作 strategy ctx.history 的占位。

    注意用 freq="D"（自然日）而不是 "B"（业务日）：
    某些 pandas 版本下 `freq="B"` + `end + periods` 会返回 != periods 的项，
    导致和价格数组长度对不齐。策略只看 price 序列不在乎是不是周末，无影响。
    """
    dates = pd.date_range(end=date.today() - timedelta(days=1), periods=n, freq="D")
    prices = np.full(n, 10.0)
    return pd.DataFrame({
        "date": dates,
        "open": prices, "high": prices, "low": prices,
        "close": prices, "volume": np.full(n, 1e7), "amount": prices * 1e7,
        "symbol": SYM, "adjust": "qfq",
    })


class _FakeAdapter(DataAdapter):
    name = "fake"

    def __init__(
        self,
        current_price: float = 11.0,
        *,
        source: str = "fake",
        quote_age_seconds: int = 0,
    ) -> None:
        self.current_price = current_price
        self.source = source
        self.quote_age_seconds = quote_age_seconds
        self.quote_calls = 0

    def fetch_daily_bars(self, symbol, start, end, adjust: AdjustMode = "qfq"):
        return _flat_history()

    def fetch_quotes(self, symbols):
        from qtrade.core.time import utcnow
        self.quote_calls += 1
        now = utcnow()
        fetched_at = now - timedelta(seconds=self.quote_age_seconds)
        return {
            sym: Quote(
                symbol=sym, price=self.current_price,
                open=self.current_price, high=self.current_price * 1.01,
                low=self.current_price * 0.99, prev_close=self.current_price,
                volume=1e6, amount=self.current_price * 1e6,
                ts=fetched_at,
                fetched_at=fetched_at,
                source=self.source,
            )
            for sym in symbols
        }


class _ScriptedStrategy(Strategy):
    """按预设脚本依次返回信号；调试 / 测试 LiveRunner 专用。"""
    id = "scripted_test"

    def __init__(self, signals_per_call: list[list[Signal]], universe: list[str]) -> None:
        super().__init__(universe=universe)
        self._scripted = list(signals_per_call)
        self.calls = 0

    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        if self.calls >= len(self._scripted):
            self.calls += 1
            return []
        out = self._scripted[self.calls]
        self.calls += 1
        return out


def _buy(qty: int = 1000) -> Signal:
    return Signal(symbol=SYM, action="BUY", quantity=qty, confidence=0.8, reason="scripted buy")


def _buy_with_reference(qty: int = 1000, reference_price: float = 10.0) -> Signal:
    return Signal(
        symbol=SYM,
        action="BUY",
        quantity=qty,
        confidence=0.8,
        reason="scripted buy with reference",
        metadata={"reference_price": reference_price},
    )


def _sell(qty: int = 1000) -> Signal:
    return Signal(symbol=SYM, action="SELL", quantity=qty, confidence=0.8, reason="scripted sell")


def _limit_buy(
    qty: int = 1000,
    limit_price: float = 10.5,
    reference_price: float | None = None,
) -> Signal:
    metadata = {"order_type": "LIMIT", "limit_price": limit_price}
    if reference_price is not None:
        metadata["reference_price"] = reference_price
    return Signal(
        symbol=SYM,
        action="BUY",
        quantity=qty,
        confidence=0.8,
        reason="scripted limit buy",
        metadata=metadata,
    )


# -------------------- Helper --------------------


def _build_runner(
    strategy: Strategy,
    *,
    current_price: float = 11.0,
    source: str = "fake",
    decision_interval_seconds: int = 0,
    quote_age_seconds: int = 0,
    max_price_deviation_bps: int | None = None,
    risk_policies: RiskPolicies | None = None,
    observe_only: bool = False,
) -> tuple[LiveRunner, _FakeAdapter]:
    init_db()
    bar_cache.save_bars(_flat_history(), SYM)

    adapter = _FakeAdapter(
        current_price=current_price,
        source=source,
        quote_age_seconds=quote_age_seconds,
    )
    loader = DataLoader(adapters=[adapter])
    state = StateManager(
        strategy_id=strategy.id,
        mode="observe" if observe_only else "paper",
    )
    risk = RiskEngine(policies=risk_policies or RiskPolicies())
    broker = PaperBroker(account=Account())

    return LiveRunner(
        strategy=strategy,
        state=state,
        risk=risk,
        broker=broker,
        loader=loader,
        decision_interval_seconds=decision_interval_seconds,
        max_price_deviation_bps=max_price_deviation_bps,
        enforce_trading_session=False,
        enforce_single_process=False,
        observe_only=observe_only,
        run_config={"observe_only": True} if observe_only else {},
    ), adapter


# -------------------- Tests --------------------


def test_initial_state_is_clean():
    strat = _ScriptedStrategy(signals_per_call=[[]], universe=[SYM])
    runner, _ = _build_runner(strat)
    session = runner.start(initial_cash=100_000.0)
    assert session.account.cash == Decimal("100000")
    assert session.account.total_assets == Decimal("100000")
    assert len(list(session.account.positions)) == 0


def test_observe_only_records_signal_without_order_or_fill(monkeypatch):
    """观察模式只审计信号，不得进入 OMS、挂单管理或成交路径。"""
    strat = _ScriptedStrategy(signals_per_call=[[_buy(1000)]], universe=[SYM])
    runner, adapter = _build_runner(
        strat,
        current_price=11.0,
        observe_only=True,
    )
    session = runner.start(initial_cash=100_000.0)

    assert runner._oms is None
    assert runner._limit_orders is None
    monkeypatch.setattr(
        runner,
        "_submit",
        lambda *args, **kwargs: pytest.fail("observe mode must not submit an order"),
    )

    report = runner.tick()

    assert adapter.quote_calls == 1
    assert report.signals_generated == 1
    assert report.orders_placed == 0
    assert report.limit_orders_submitted == 0
    assert report.limit_orders_matched == 0
    assert report.risk_rejected == 0
    assert report.observed_signals == [
        {
            "symbol": SYM,
            "action": "BUY",
            "quantity": 1000,
            "target_pct": None,
            "confidence": 0.8,
            "reason": "scripted buy",
            "reference_price": 11.0,
            "reference_ts": report.ts.isoformat(),
            "order_type": "MARKET",
            "limit_price": None,
        }
    ]
    assert session.account.cash == Decimal("100000")
    assert session.account.frozen_cash == Decimal("0")
    assert len(list(session.account.positions)) == 0

    with session_scope() as s:
        run = s.get(StrategyRun, session.run_id)
        assert run is not None
        assert run.mode == "observe"
        assert run.config_json == {"observe_only": True}
        assert s.scalars(
            select(OrderRecord).where(OrderRecord.run_id == session.run_id)
        ).all() == []
        assert s.scalars(
            select(TradeFill).join(OrderRecord).where(OrderRecord.run_id == session.run_id)
        ).all() == []
        tick = s.scalars(
            select(TickLog).where(TickLog.run_id == session.run_id)
        ).one()
        assert tick.orders_placed == 0
        assert tick.per_symbol_json[0]["observed_signals"] == report.observed_signals

    runner.stop(note="observe test done")


def test_observe_only_tolerates_invalid_optional_limit_price():
    signal = _limit_buy(limit_price=10.5)
    signal.metadata["limit_price"] = "invalid"
    strat = _ScriptedStrategy(signals_per_call=[[signal]], universe=[SYM])
    runner, _ = _build_runner(strat, current_price=11.0, observe_only=True)
    runner.start(initial_cash=100_000.0)

    report = runner.tick()

    assert report.errors == []
    assert report.orders_placed == 0
    assert report.observed_signals[0]["order_type"] == "LIMIT"
    assert report.observed_signals[0]["limit_price"] is None
    runner.stop(note="observe invalid metadata test done")


def test_buy_signal_flows_to_broker_and_db():
    """注入一个 BUY 信号，验证：策略 → 风控 → OMS → Broker → SQLite 全链路。"""
    strat = _ScriptedStrategy(signals_per_call=[[_buy(1000)]], universe=[SYM])
    runner, adapter = _build_runner(strat, current_price=11.0)
    session = runner.start(initial_cash=100_000.0)

    report = runner.tick()

    assert adapter.quote_calls == 1
    assert report.quotes_count == 1
    assert report.signals_generated == 1
    assert report.orders_placed == 1
    assert report.risk_rejected == 0

    pos = session.account.positions.get(SYM)
    assert pos.quantity == 1000
    assert pos.avg_cost > 0
    assert session.account.cash < Decimal("100000")    # 现金确实扣了

    with session_scope() as s:
        orders = s.scalars(select(OrderRecord).where(OrderRecord.run_id == session.run_id)).all()
        assert len(orders) == 1
        assert orders[0].status == OrderStatus.FILLED
        assert orders[0].filled_quantity == 1000

        snaps = s.scalars(select(AccountSnapshot).where(AccountSnapshot.run_id == session.run_id)).all()
        assert len(snaps) >= 1
        tick = s.scalars(select(TickLog).where(TickLog.run_id == session.run_id)).one()
        assert tick.tradeable_quotes == 1
        assert tick.signals_generated == 1
        assert tick.orders_placed == 1
        assert tick.per_symbol_json[0]["strategy_executed"] is True


def test_signal_decision_id_is_linked_to_order():
    """LLM 策略产出的 decision_id 应贯穿到订单表，保证事后审计能从订单回看决策。"""
    strat = _ScriptedStrategy(signals_per_call=[[]], universe=[SYM])
    runner, _ = _build_runner(strat, current_price=11.0)
    session = runner.start(initial_cash=100_000.0)

    with session_scope() as s:
        decision = AgentDecision(
            run_id=session.run_id,
            strategy_id=strat.id,
            symbol=SYM,
            action=DecisionAction.BUY,
            confidence=Decimal("0.8000"),
            target_position_pct=Decimal("0.2000"),
            reasoning="scripted decision",
            trace_json={},
        )
        s.add(decision)
        s.flush()
        decision_id = decision.id

    strat._scripted = [[Signal(
        symbol=SYM,
        action="BUY",
        quantity=1000,
        confidence=0.8,
        reason="scripted buy with decision",
        metadata={"decision_id": decision_id},
    )]]
    strat.calls = 0

    report = runner.tick()

    assert report.orders_placed == 1
    with session_scope() as s:
        order = s.scalars(select(OrderRecord).where(OrderRecord.run_id == session.run_id)).one()
        assert order.decision_id == decision_id


def test_risk_blocks_oversized_order():
    """200000 元单笔触发 max_order_value 上限（默认 50000），应被风控拒。"""
    strat = _ScriptedStrategy(signals_per_call=[[_buy(20000)]], universe=[SYM])
    runner, _ = _build_runner(strat, current_price=11.0)
    session = runner.start(initial_cash=1_000_000.0)

    report = runner.tick()

    assert report.signals_generated == 1
    assert report.orders_placed == 0
    assert report.risk_rejected == 1
    assert session.account.positions.get(SYM).quantity == 0
    assert "超过" in report.errors[0]
    with session_scope() as s:
        tick = s.scalars(select(TickLog).where(TickLog.run_id == session.run_id)).one()
        assert "超过" in tick.errors_json[0]
        assert "超过" in tick.per_symbol_json[0]["order_rejections"][0]["reason"]


def test_blocked_signal_updates_agent_decision_execution_reason():
    """AI 决策产出的信号被风控拦截时，AgentDecision 应记录执行失败原因。"""
    strat = _ScriptedStrategy(signals_per_call=[[]], universe=[SYM])
    runner, _ = _build_runner(strat, current_price=11.0)
    session = runner.start(initial_cash=1_000_000.0)

    with session_scope() as s:
        decision = AgentDecision(
            run_id=session.run_id,
            strategy_id=strat.id,
            symbol=SYM,
            action=DecisionAction.BUY,
            confidence=Decimal("0.8000"),
            target_position_pct=Decimal("0.5000"),
            reasoning="scripted decision oversized",
            trace_json={},
        )
        s.add(decision)
        s.flush()
        decision_id = decision.id

    strat._scripted = [[Signal(
        symbol=SYM,
        action="BUY",
        quantity=20000,
        confidence=0.8,
        reason="scripted oversized buy",
        metadata={"decision_id": decision_id},
    )]]
    strat.calls = 0

    report = runner.tick()

    assert report.risk_rejected == 1
    with session_scope() as s:
        row = s.get(AgentDecision, decision_id)
        assert row.risk_passed is False
        assert "超过" in row.risk_reject_reason
        assert row.trace_json["execution"]["status"] == "risk"
        assert "超过" in row.trace_json["execution"]["reason"]


def test_skip_if_traded_today_blocks_repeat():
    """同一个 symbol 一天内只下一单，第二个 tick 即使有信号也跳过。"""
    strat = _ScriptedStrategy(
        signals_per_call=[[_buy(1000)], [_buy(500)], [_buy(500)]],
        universe=[SYM],
    )
    runner, _ = _build_runner(strat, current_price=11.0)
    session = runner.start(initial_cash=100_000.0)

    runner.tick()
    qty_after_1st = session.account.positions.get(SYM).quantity

    runner.tick()
    runner.tick()
    assert session.account.positions.get(SYM).quantity == qty_after_1st
    # strategy 因为 skip_if_traded_today，第 2/3 次 tick 根本没被调到
    assert strat.calls == 1


def test_decision_interval_skips_strategy_but_keeps_quote_updates():
    """秒级行情可以持续刷新，但策略决策能按间隔降频。"""
    strat = _ScriptedStrategy(signals_per_call=[[], []], universe=[SYM])
    runner, adapter = _build_runner(strat, current_price=11.0, decision_interval_seconds=60)
    runner.start(initial_cash=100_000.0)

    first = runner.tick()
    adapter.current_price = 12.0
    second = runner.tick()

    assert first.strategy_skipped == 0
    assert second.strategy_skipped == 1
    assert adapter.quote_calls == 2
    assert strat.calls == 1
    assert runner.broker.last_prices[SYM] == 12.0


def test_same_strategy_cannot_start_in_two_live_runners():
    first_strategy = _ScriptedStrategy(signals_per_call=[[]], universe=[SYM])
    first, _ = _build_runner(first_strategy, current_price=11.0)
    first.enforce_single_process = True
    first.start(initial_cash=100_000.0)

    second_strategy = _ScriptedStrategy(signals_per_call=[[]], universe=[SYM])
    second_strategy.id = first_strategy.id
    second, _ = _build_runner(second_strategy, current_price=11.0)
    second.enforce_single_process = True

    with pytest.raises(RunAlreadyActiveError, match="已在另一进程运行"):
        second.start(initial_cash=100_000.0)

    first.stop(note="lock test")
    restarted = second.start(initial_cash=100_000.0)
    assert restarted.run_id > 0
    second.stop(note="lock test done")


def test_state_restored_after_crash():
    """模拟进程崩溃：runner 没 stop，重新创建 runner 应恢复同一个 run + 账户状态。"""
    strat = _ScriptedStrategy(signals_per_call=[[_buy(1000)]], universe=[SYM])
    runner, _ = _build_runner(strat, current_price=11.0)
    session = runner.start(initial_cash=100_000.0)
    runner.tick()

    cash_before = session.account.cash
    qty_before = session.account.positions.get(SYM).quantity
    run_id_before = session.run_id

    # 不调 stop()，直接抛掉 runner 模拟崩溃
    del runner

    # 重启
    strat2 = _ScriptedStrategy(signals_per_call=[[]], universe=[SYM])
    strat2.id = "scripted_test"  # 必须用同一个 strategy_id 才能命中 resume
    runner2, _ = _build_runner(strat2, current_price=11.0)
    sess2 = runner2.start(initial_cash=100_000.0)

    assert sess2.run_id == run_id_before, "应恢复同一未结束的 run"
    assert sess2.account.cash == cash_before
    assert sess2.account.positions.get(SYM).quantity == qty_before
    assert sess2.account.positions.get(SYM).available == 0
    assert sess2.account.positions.get(SYM).today_buy == qty_before


def test_state_restore_does_not_resurrect_closed_position():
    """已全部卖出的持仓在重启后必须仍为 0，资产不能重复计入。"""
    strat = _ScriptedStrategy(signals_per_call=[[_buy(1000)], [_sell(1000)]], universe=[SYM])
    runner, _ = _build_runner(strat, current_price=11.0)
    session = runner.start(initial_cash=100_000.0)

    runner.tick()
    runner.pre_market()
    runner.tick()

    total_assets_before = session.account.total_assets
    assert session.account.positions.get(SYM).quantity == 0

    with session_scope() as s:
        terminal = s.scalars(
            select(PositionSnapshot)
            .where(PositionSnapshot.run_id == session.run_id, PositionSnapshot.symbol == SYM)
            .order_by(PositionSnapshot.ts.desc())
        ).first()
        assert terminal is not None
        assert terminal.quantity == 0

    del runner

    strat2 = _ScriptedStrategy(signals_per_call=[[]], universe=[SYM])
    strat2.id = "scripted_test"
    runner2, _ = _build_runner(strat2, current_price=11.0)
    restored = runner2.start(initial_cash=100_000.0)

    assert restored.run_id == session.run_id
    assert restored.account.positions.get(SYM).quantity == 0
    assert restored.account.market_value == Decimal("0")
    assert restored.account.total_assets == total_assets_before


def test_state_restore_replays_market_fill_without_account_snapshot():
    """首笔成交已落库但尚无账户快照时，重启也应恢复资金和持仓。"""
    strat = _ScriptedStrategy(signals_per_call=[[]], universe=[SYM])
    runner, _ = _build_runner(strat, current_price=11.0)
    session = runner.start(initial_cash=100_000.0)
    runner.broker.update_market({SYM: 11.0})

    assert runner._oms is not None
    order = runner._oms.place_order(
        symbol=SYM,
        side=OrderSide.BUY,
        quantity=1000,
        order_type=OrderType.MARKET,
        salt="crash-gap",
    )
    assert order.status == OrderStatus.FILLED
    cash_after_fill = session.account.cash
    total_after_fill = session.account.total_assets

    del runner

    strat2 = _ScriptedStrategy(signals_per_call=[[]], universe=[SYM])
    strat2.id = "scripted_test"
    runner2, _ = _build_runner(strat2, current_price=11.0)
    restored = runner2.start(initial_cash=100_000.0)

    pos = restored.account.positions.get(SYM)
    assert pos.quantity == 1000
    assert pos.available == 0
    assert pos.today_buy == 1000
    assert restored.account.cash == cash_after_fill
    assert restored.account.total_assets == total_after_fill


def test_state_restore_replays_filled_limit_and_releases_snapshot_reserve():
    """限价单冻结状态已入快照时，成交重放不能二次扣款或留下冻结资金。"""
    strat = _ScriptedStrategy(signals_per_call=[[_limit_buy(limit_price=10.5)]], universe=[SYM])
    runner, _ = _build_runner(strat, current_price=11.0)
    session = runner.start(initial_cash=100_000.0)
    runner.tick()

    assert runner._limit_orders is not None
    matched = runner._limit_orders.match_open_orders(run=session, prices={SYM: 10.0})
    assert len(matched) == 1
    assert matched[0].status == OrderStatus.FILLED
    cash_after_fill = session.account.cash
    total_after_fill = session.account.total_assets
    assert session.account.frozen_cash == Decimal("0.0000")

    del runner

    strat2 = _ScriptedStrategy(signals_per_call=[[]], universe=[SYM])
    strat2.id = "scripted_test"
    runner2, _ = _build_runner(strat2, current_price=10.0)
    restored = runner2.start(initial_cash=100_000.0)

    assert restored.account.positions.get(SYM).quantity == 1000
    assert restored.account.frozen_cash == Decimal("0.0000")
    assert restored.account.cash == cash_after_fill
    assert restored.account.total_assets == total_after_fill


def test_state_restore_unlocks_t1_when_snapshot_is_from_previous_day():
    """重启时如果最新快照已是昨日，应恢复为可卖，不能永久卡在 T+1。"""
    strat = _ScriptedStrategy(signals_per_call=[[_buy(1000)]], universe=[SYM])
    runner, _ = _build_runner(strat, current_price=11.0)
    session = runner.start(initial_cash=100_000.0)
    runner.tick()

    with session_scope() as s:
        for snap in s.scalars(select(AccountSnapshot).where(AccountSnapshot.run_id == session.run_id)).all():
            snap.ts = snap.ts - timedelta(days=1)
        for snap in s.scalars(select(PositionSnapshot).where(PositionSnapshot.run_id == session.run_id)).all():
            snap.ts = snap.ts - timedelta(days=1)
        for fill in s.scalars(
            select(TradeFill).join(OrderRecord).where(OrderRecord.run_id == session.run_id)
        ).all():
            fill.filled_at = fill.filled_at - timedelta(days=1)

    del runner

    strat2 = _ScriptedStrategy(signals_per_call=[[]], universe=[SYM])
    strat2.id = "scripted_test"
    runner2, _ = _build_runner(strat2, current_price=11.0)
    sess2 = runner2.start(initial_cash=100_000.0)

    pos = sess2.account.positions.get(SYM)
    assert pos.quantity == 1000
    assert pos.available == 1000
    assert pos.today_buy == 0


def test_state_restore_uses_market_date_for_t1(monkeypatch):
    """UTC 日期已到前一天但上海仍是同一交易日时，不能提前解锁 T+1。"""
    market_day = date(2026, 5, 10)
    same_market_day_utc = _market_dt_to_utc_naive(2026, 5, 10, 0, 30)
    monkeypatch.setattr("qtrade.runtime.state.market_today", lambda: market_day)

    strat = _ScriptedStrategy(signals_per_call=[[_buy(1000)]], universe=[SYM])
    runner, _ = _build_runner(strat, current_price=11.0)
    session = runner.start(initial_cash=100_000.0)
    runner.tick()

    with session_scope() as s:
        for snap in s.scalars(select(AccountSnapshot).where(AccountSnapshot.run_id == session.run_id)).all():
            snap.ts = same_market_day_utc
        for snap in s.scalars(select(PositionSnapshot).where(PositionSnapshot.run_id == session.run_id)).all():
            snap.ts = same_market_day_utc
        for fill in s.scalars(
            select(TradeFill).join(OrderRecord).where(OrderRecord.run_id == session.run_id)
        ).all():
            fill.filled_at = same_market_day_utc

    del runner

    strat2 = _ScriptedStrategy(signals_per_call=[[]], universe=[SYM])
    strat2.id = "scripted_test"
    runner2, _ = _build_runner(strat2, current_price=11.0)
    sess2 = runner2.start(initial_cash=100_000.0)

    pos = sess2.account.positions.get(SYM)
    assert pos.quantity == 1000
    assert pos.available == 0
    assert pos.today_buy == 1000


def test_state_restore_reconciles_open_limit_buy_freeze():
    """若限价挂单已入库但 snapshot 未记录冻结资金，重启时应修正冻结金额。"""
    strat = _ScriptedStrategy(signals_per_call=[[_limit_buy(limit_price=10.5)]], universe=[SYM])
    runner, _ = _build_runner(strat, current_price=11.0)
    session = runner.start(initial_cash=100_000.0)
    runner.tick()

    with session_scope() as s:
        snap = s.scalars(
            select(AccountSnapshot)
            .where(AccountSnapshot.run_id == session.run_id)
            .order_by(AccountSnapshot.ts.desc())
        ).first()
        snap.cash = Decimal("100000")
        snap.frozen_cash = Decimal("0")

    del runner

    strat2 = _ScriptedStrategy(signals_per_call=[[]], universe=[SYM])
    strat2.id = "scripted_test"
    runner2, _ = _build_runner(strat2, current_price=11.0)
    sess2 = runner2.start(initial_cash=100_000.0)

    assert sess2.account.frozen_cash > Decimal("0")
    assert sess2.account.cash < Decimal("100000")
    assert sess2.account.total_assets == Decimal("100000.0000")


def test_state_restore_reconciles_missing_frozen_without_double_charging_cash():
    """若 cash 已扣但 frozen 丢失，恢复时只补 frozen，不应二次扣现金。"""
    strat = _ScriptedStrategy(signals_per_call=[[_limit_buy(limit_price=10.5)]], universe=[SYM])
    runner, _ = _build_runner(strat, current_price=11.0)
    session = runner.start(initial_cash=100_000.0)
    runner.tick()
    cash_after_freeze = session.account.cash

    with session_scope() as s:
        snap = s.scalars(
            select(AccountSnapshot)
            .where(AccountSnapshot.run_id == session.run_id)
            .order_by(AccountSnapshot.ts.desc())
        ).first()
        snap.cash = cash_after_freeze
        snap.frozen_cash = Decimal("0")

    del runner

    strat2 = _ScriptedStrategy(signals_per_call=[[]], universe=[SYM])
    strat2.id = "scripted_test"
    runner2, _ = _build_runner(strat2, current_price=11.0)
    sess2 = runner2.start(initial_cash=100_000.0)

    assert sess2.account.cash == cash_after_freeze
    assert sess2.account.frozen_cash > Decimal("0")
    assert sess2.account.total_assets == Decimal("100000.0000")


def test_t1_unlock_in_pre_market():
    """昨日买入今日不可卖；pre_market 跑过后 today_buy 进入 available。"""
    strat = _ScriptedStrategy(signals_per_call=[[_buy(1000)]], universe=[SYM])
    runner, _ = _build_runner(strat, current_price=11.0)
    session = runner.start(initial_cash=100_000.0)

    runner.tick()
    pos = session.account.positions.get(SYM)
    assert pos.quantity == 1000
    assert pos.available == 0     # T+1 锁仓
    assert pos.today_buy == 1000

    runner.pre_market()           # 模拟跨日
    assert pos.available == 1000
    assert pos.today_buy == 0


def test_limit_signal_persists_then_matches_on_later_tick():
    """自动策略 LIMIT 信号应持久化挂单，并在后续价格触发时成交写库。"""
    strat = _ScriptedStrategy(signals_per_call=[[_limit_buy(limit_price=10.5)], []], universe=[SYM])
    runner, adapter = _build_runner(strat, current_price=11.0)
    session = runner.start(initial_cash=100_000.0)

    first = runner.tick()

    assert first.orders_placed == 1
    assert first.limit_orders_submitted == 1
    assert first.limit_orders_matched == 0
    assert session.account.positions.get(SYM).quantity == 0
    assert session.account.frozen_cash > 0

    with session_scope() as s:
        order = s.scalars(select(OrderRecord).where(OrderRecord.run_id == session.run_id)).one()
        assert order.order_type == OrderType.LIMIT
        assert order.status == OrderStatus.SUBMITTED
        assert float(order.limit_price) == 10.5

    adapter.current_price = 10.0
    second = runner.tick()

    assert second.limit_orders_matched == 1
    assert session.account.positions.get(SYM).quantity == 1000
    assert session.account.frozen_cash == Decimal("0.0000")

    with session_scope() as s:
        order = s.scalars(select(OrderRecord).where(OrderRecord.run_id == session.run_id)).one()
        assert order.status == OrderStatus.FILLED
        assert order.filled_quantity == 1000
        assert float(order.avg_fill_price) == 10.0


def test_post_market_expires_day_limit_and_releases_frozen_cash():
    strat = _ScriptedStrategy(signals_per_call=[[_limit_buy(limit_price=10.5)]], universe=[SYM])
    runner, _ = _build_runner(strat, current_price=11.0)
    session = runner.start(initial_cash=100_000.0)
    runner.tick()

    assert session.account.frozen_cash > 0
    runner.post_market()

    assert session.account.frozen_cash == Decimal("0.0000")
    assert session.account.cash == Decimal("100000.0000")
    with session_scope() as s:
        order = s.scalars(select(OrderRecord).where(OrderRecord.run_id == session.run_id)).one()
        assert order.status == OrderStatus.EXPIRED
        assert "market closed" in (order.reject_reason or "")


def test_limit_fill_rechecks_aggregate_position_risk():
    strat = _ScriptedStrategy(signals_per_call=[[]], universe=[SYM])
    runner, _ = _build_runner(strat, current_price=11.0)
    session = runner.start(initial_cash=100_000.0)
    manager = runner._limit_orders
    assert manager is not None

    for _ in range(2):
        order = manager.submit_limit_order(
            run=session,
            symbol=SYM,
            side=OrderSide.BUY,
            quantity=2000,
            limit_price=Decimal("10.5"),
        )
        assert order.status == OrderStatus.SUBMITTED

    processed = manager.match_open_orders(run=session, prices={SYM: 10.0})

    assert sorted(order.status for order in processed) == [OrderStatus.FILLED, OrderStatus.REJECTED]
    assert session.account.positions.get(SYM).quantity == 2000
    assert session.account.frozen_cash == Decimal("0.0000")
    rejected = next(order for order in processed if order.status == OrderStatus.REJECTED)
    assert "final risk rejected" in (rejected.reject_reason or "")
    assert "仓位将达" in (rejected.reject_reason or "")


def test_unsupported_gtc_limit_is_skipped_explicitly():
    signal = _limit_buy(limit_price=10.5)
    signal.metadata["time_in_force"] = "GTC"
    strat = _ScriptedStrategy(signals_per_call=[[signal]], universe=[SYM])
    runner, _ = _build_runner(strat, current_price=11.0)
    session = runner.start(initial_cash=100_000.0)

    report = runner.tick()

    assert report.orders_placed == 0
    assert report.limit_orders_submitted == 0
    assert any("unsupported_time_in_force:GTC" in error for error in report.errors)
    with session_scope() as s:
        assert s.scalars(select(OrderRecord).where(OrderRecord.run_id == session.run_id)).all() == []


def test_cached_quote_does_not_trigger_strategy_or_order():
    """缓存收盘价只能展示/估值，不能触发自动策略和下单。"""
    strat = _ScriptedStrategy(signals_per_call=[[_limit_buy(limit_price=10.5)], []], universe=[SYM])
    runner, adapter = _build_runner(strat, current_price=11.0, source="cache_daily_close")
    session = runner.start(initial_cash=100_000.0)

    first = runner.tick()
    adapter.current_price = 10.0
    second = runner.tick()

    assert first.signals_generated == 0
    assert second.limit_orders_matched == 0
    assert strat.calls == 0
    assert session.account.positions.get(SYM).quantity == 0
    with session_scope() as s:
        orders = s.scalars(select(OrderRecord).where(OrderRecord.run_id == session.run_id)).all()
        assert orders == []
        ticks = s.scalars(select(TickLog).where(TickLog.run_id == session.run_id)).all()
        assert ticks[-1].fallback_quotes == 1
        assert ticks[-1].per_symbol_json[0]["skip_reason"] == "fallback_quote"


def test_stale_quote_does_not_trigger_strategy_or_order():
    """过期实时行情不能触发实时模拟盘策略或成交。"""
    strat = _ScriptedStrategy(signals_per_call=[[_buy(1000)]], universe=[SYM])
    runner, _ = _build_runner(strat, current_price=11.0, quote_age_seconds=120)
    session = runner.start(initial_cash=100_000.0)

    report = runner.tick()

    assert report.signals_generated == 0
    assert report.orders_placed == 0
    assert strat.calls == 0
    assert session.account.positions.get(SYM).quantity == 0
    with session_scope() as s:
        orders = s.scalars(select(OrderRecord).where(OrderRecord.run_id == session.run_id)).all()
        assert orders == []
        tick = s.scalars(select(TickLog).where(TickLog.run_id == session.run_id)).one()
        assert tick.tradeable_quotes == 0
        assert tick.fallback_quotes == 0
        assert tick.per_symbol_json[0]["skip_reason"] == "stale_quote"


def test_outside_session_does_not_match_limits_run_strategy_or_order(monkeypatch):
    """即使行情刚拉取，休市时也只能记录，不能撮合或运行策略。"""
    strat = _ScriptedStrategy(signals_per_call=[[_buy(1000)]], universe=[SYM])
    runner, _ = _build_runner(strat, current_price=11.0)
    runner.enforce_trading_session = True
    session = runner.start(initial_cash=100_000.0)
    monkeypatch.setattr(
        "qtrade.data.adapters.base.realtime_session_reject_reason",
        lambda now=None: "outside_trading_session",
    )

    report = runner.tick()

    assert report.quotes_count == 1
    assert report.strategy_skipped == 1
    assert report.orders_placed == 0
    assert report.limit_orders_matched == 0
    assert strat.calls == 0
    assert session.account.positions.get(SYM).quantity == 0
    with session_scope() as s:
        orders = s.scalars(select(OrderRecord).where(OrderRecord.run_id == session.run_id)).all()
        assert orders == []
        tick = s.scalars(select(TickLog).where(TickLog.run_id == session.run_id)).one()
        assert tick.tradeable_quotes == 0
        assert tick.per_symbol_json[0]["skip_reason"] == "outside_trading_session"


def test_market_signal_price_deviation_rejects_auto_order():
    """自动策略市价信号的参考价和提交价偏离过大时，不应下单。"""
    strat = _ScriptedStrategy(
        signals_per_call=[[_buy_with_reference(reference_price=10.0)]],
        universe=[SYM],
    )
    runner, _ = _build_runner(strat, current_price=10.1, max_price_deviation_bps=50)
    session = runner.start(initial_cash=100_000.0)

    report = runner.tick()

    assert report.signals_generated == 1
    assert report.orders_placed == 0
    assert report.risk_rejected == 1
    assert session.account.positions.get(SYM).quantity == 0
    assert "price_deviation" in report.errors[0]
    with session_scope() as s:
        orders = s.scalars(select(OrderRecord).where(OrderRecord.run_id == session.run_id)).all()
        assert orders == []
        tick = s.scalars(select(TickLog).where(TickLog.run_id == session.run_id)).one()
        assert "price_deviation" in tick.errors_json[0]
        assert tick.per_symbol_json[0]["order_rejections"][0]["kind"] == "risk"
        assert "price_deviation" in tick.per_symbol_json[0]["order_rejections"][0]["reason"]


def test_marketable_limit_signal_price_deviation_rejects_auto_order():
    """会立即成交的自动限价单也必须通过参考价偏离保护。"""
    strat = _ScriptedStrategy(
        signals_per_call=[[_limit_buy(limit_price=10.5, reference_price=11.0)]],
        universe=[SYM],
    )
    runner, _ = _build_runner(strat, current_price=10.0, max_price_deviation_bps=50)
    session = runner.start(initial_cash=100_000.0)

    report = runner.tick()

    assert report.signals_generated == 1
    assert report.orders_placed == 0
    assert report.risk_rejected == 1
    assert "price_deviation" in report.errors[0]
    with session_scope() as s:
        orders = s.scalars(select(OrderRecord).where(OrderRecord.run_id == session.run_id)).all()
        assert orders == []
        tick = s.scalars(select(TickLog).where(TickLog.run_id == session.run_id)).one()
        assert "price_deviation" in tick.errors_json[0]
        assert tick.per_symbol_json[0]["order_rejections"][0]["kind"] == "risk"


def test_pending_limit_signal_allows_price_deviation():
    """不立即成交的限价单可以挂单，因为限价本身保护成交价。"""
    strat = _ScriptedStrategy(
        signals_per_call=[[_limit_buy(limit_price=10.5, reference_price=10.0)]],
        universe=[SYM],
    )
    runner, _ = _build_runner(strat, current_price=11.0, max_price_deviation_bps=50)
    session = runner.start(initial_cash=100_000.0)

    report = runner.tick()

    assert report.orders_placed == 1
    assert report.limit_orders_submitted == 1
    with session_scope() as s:
        order = s.scalars(select(OrderRecord).where(OrderRecord.run_id == session.run_id)).one()
        assert order.status == OrderStatus.SUBMITTED


def test_live_runner_price_deviation_threshold_comes_from_settings(monkeypatch):
    monkeypatch.setenv("QTRADE_TRADING__REALTIME__MAX_PRICE_DEVIATION_BPS", "25")
    cfg.get_settings.cache_clear()

    strat = _ScriptedStrategy(signals_per_call=[[]], universe=[SYM])
    runner, _ = _build_runner(strat, current_price=10.0)

    assert runner.max_price_deviation_bps == 25


def test_restart_with_open_limit_order_does_not_duplicate_order():
    """重启后已有未成交限价单时，不应再次对同标的生成新挂单。"""
    strat = _ScriptedStrategy(signals_per_call=[[_limit_buy(limit_price=10.5)]], universe=[SYM])
    runner, _ = _build_runner(strat, current_price=11.0)
    session = runner.start(initial_cash=100_000.0)
    runner.tick()

    del runner

    strat2 = _ScriptedStrategy(signals_per_call=[[_limit_buy(limit_price=10.5)]], universe=[SYM])
    strat2.id = "scripted_test"
    runner2, _ = _build_runner(strat2, current_price=11.0)
    runner2.start(initial_cash=100_000.0)
    report = runner2.tick()

    assert report.signals_generated == 0
    assert report.limit_orders_submitted == 0
    with session_scope() as s:
        orders = s.scalars(select(OrderRecord).where(OrderRecord.run_id == session.run_id)).all()
        assert len(orders) == 1


def test_limit_order_write_failure_rolls_back_buy_freeze():
    """订单入库失败时，已经冻结的买入资金必须回滚。"""
    strat = _ScriptedStrategy(signals_per_call=[[]], universe=[SYM])
    runner, _ = _build_runner(strat, current_price=11.0)
    session = runner.start(initial_cash=100_000.0)

    manager = runner._limit_orders
    assert manager is not None
    before_cash = session.account.cash
    before_frozen = session.account.frozen_cash

    def fail_write(**kwargs):
        raise RuntimeError("db write failed")

    manager._write_submitted_order = fail_write
    with pytest.raises(RuntimeError):
        manager.submit_limit_order(
            run=session,
            symbol=SYM,
            side=OrderSide.BUY,
            quantity=1000,
            limit_price=Decimal("10.5"),
        )

    assert session.account.cash == before_cash
    assert session.account.frozen_cash == before_frozen


def test_limit_order_write_failure_rolls_back_sell_lock():
    """订单入库失败时，已经锁定的可卖股数必须回滚。"""
    strat = _ScriptedStrategy(signals_per_call=[[]], universe=[SYM])
    runner, _ = _build_runner(strat, current_price=11.0)
    session = runner.start(initial_cash=100_000.0)
    pos = session.account.positions.get(SYM)
    pos.quantity = 1000
    pos.available = 1000
    pos.avg_cost = Decimal("10")
    pos.market_price = Decimal("11")

    manager = runner._limit_orders
    assert manager is not None

    def fail_write(**kwargs):
        raise RuntimeError("db write failed")

    manager._write_submitted_order = fail_write
    with pytest.raises(RuntimeError):
        manager.submit_limit_order(
            run=session,
            symbol=SYM,
            side=OrderSide.SELL,
            quantity=600,
            limit_price=Decimal("11.5"),
        )

    assert pos.available == 1000


def test_stop_loss_executes_reduce_only_sell_through_oms():
    strat = _ScriptedStrategy(signals_per_call=[[]], universe=[SYM])
    runner, _ = _build_runner(strat, current_price=9.0)
    session = runner.start(initial_cash=100_000.0)
    pos = session.account.positions.get(SYM)
    pos.quantity = 100
    pos.available = 100
    pos.avg_cost = Decimal("10")
    pos.market_price = Decimal("10")

    report = runner.tick()

    assert report.orders_placed == 1
    assert report.risk_rejected == 0
    assert strat.calls == 0
    assert pos.quantity == 0
    with session_scope() as s:
        order = s.scalars(
            select(OrderRecord).where(OrderRecord.run_id == session.run_id)
        ).one()
        assert order.side == OrderSide.SELL
        assert order.status == OrderStatus.FILLED
        tick = s.scalars(
            select(TickLog).where(TickLog.run_id == session.run_id)
        ).one()
        assert tick.per_symbol_json[0]["risk_action"]["type"] == "stop_loss"
        assert tick.per_symbol_json[0]["risk_action"]["status"] == "placed"


def test_stop_loss_records_t1_lock_without_creating_order():
    strat = _ScriptedStrategy(signals_per_call=[[]], universe=[SYM])
    runner, _ = _build_runner(strat, current_price=9.0)
    session = runner.start(initial_cash=100_000.0)
    pos = session.account.positions.get(SYM)
    pos.quantity = 100
    pos.available = 0
    pos.today_buy = 100
    pos.avg_cost = Decimal("10")
    pos.market_price = Decimal("10")

    report = runner.tick()

    assert report.orders_placed == 0
    assert report.risk_rejected == 1
    assert strat.calls == 0
    assert pos.quantity == 100
    with session_scope() as s:
        assert s.scalars(
            select(OrderRecord).where(OrderRecord.run_id == session.run_id)
        ).all() == []
        tick = s.scalars(
            select(TickLog).where(TickLog.run_id == session.run_id)
        ).one()
        assert tick.per_symbol_json[0]["risk_action"]["status"] == "t1_locked"


def test_account_circuit_expires_pending_limits_and_blocks_strategy():
    policies = RiskPolicies(
        account=AccountPolicy(
            max_drawdown_pct=0.50,
            daily_loss_limit_pct=0.005,
            min_cash_reserve_pct=0.05,
        )
    )
    strat = _ScriptedStrategy(
        signals_per_call=[[_limit_buy(limit_price=10.5)], [_buy(1000)]],
        universe=[SYM],
    )
    runner, _ = _build_runner(
        strat,
        current_price=11.0,
        risk_policies=policies,
    )
    session = runner.start(initial_cash=100_000.0)
    first = runner.tick()
    assert first.limit_orders_submitted == 1
    assert session.account.frozen_cash > 0

    session.account.cash -= Decimal("1000")
    second = runner.tick()

    assert second.risk_rejected == 1
    assert second.orders_placed == 0
    assert strat.calls == 1
    assert session.account.frozen_cash == 0
    with session_scope() as s:
        order = s.scalars(
            select(OrderRecord).where(OrderRecord.run_id == session.run_id)
        ).one()
        assert order.status == OrderStatus.EXPIRED
        assert "account risk" in (order.reject_reason or "")
        ticks = list(
            s.scalars(
                select(TickLog)
                .where(TickLog.run_id == session.run_id)
                .order_by(TickLog.ts.asc())
            ).all()
        )
        assert any("account_risk[daily_loss_limit]" in e for e in ticks[-1].errors_json)

    restarted_strategy = _ScriptedStrategy(signals_per_call=[[_buy(1000)]], universe=[SYM])
    restarted, _ = _build_runner(
        restarted_strategy,
        current_price=11.0,
        risk_policies=policies,
    )
    restarted.start(initial_cash=100_000.0)
    assert restarted.risk._circuit_broken is True
    assert restarted.tick().orders_placed == 0


def test_restart_restores_trailing_high_water_and_executes_exit():
    strat = _ScriptedStrategy(signals_per_call=[[]], universe=[SYM])
    runner, _ = _build_runner(strat, current_price=13.0)
    session = runner.start(initial_cash=100_000.0)
    pos = session.account.positions.get(SYM)
    pos.quantity = 100
    pos.available = 100
    pos.avg_cost = Decimal("10")
    pos.market_price = Decimal("13")
    runner.state.snapshot(session)

    restarted_strategy = _ScriptedStrategy(signals_per_call=[[]], universe=[SYM])
    restarted, _ = _build_runner(restarted_strategy, current_price=11.5)
    restored = restarted.start(initial_cash=100_000.0)
    report = restarted.tick()

    assert restored.run_id == session.run_id
    assert report.orders_placed == 1
    assert restored.account.positions.get(SYM).quantity == 0
    with session_scope() as s:
        order = s.scalars(
            select(OrderRecord).where(OrderRecord.run_id == session.run_id)
        ).one()
        assert order.side == OrderSide.SELL
        tick = s.scalars(
            select(TickLog).where(TickLog.run_id == session.run_id)
        ).one()
        assert tick.per_symbol_json[0]["risk_action"]["type"] == "trailing_stop"


def test_restart_ignores_high_water_before_latest_flat_position():
    strat = _ScriptedStrategy(signals_per_call=[[]], universe=[SYM])
    runner, _ = _build_runner(strat, current_price=20.0)
    session = runner.start(initial_cash=100_000.0)
    pos = session.account.positions.get(SYM)
    pos.quantity = 100
    pos.available = 100
    pos.avg_cost = Decimal("10")
    pos.market_price = Decimal("20")
    runner.state.snapshot(session)

    pos.quantity = 0
    pos.available = 0
    pos.avg_cost = Decimal("0")
    runner.state.snapshot(session)

    pos.quantity = 100
    pos.available = 100
    pos.avg_cost = Decimal("10")
    pos.market_price = Decimal("11")
    runner.state.snapshot(session)

    restarted_strategy = _ScriptedStrategy(signals_per_call=[[]], universe=[SYM])
    restarted, _ = _build_runner(restarted_strategy, current_price=10.5)
    restored = restarted.start(initial_cash=100_000.0)
    report = restarted.tick()

    assert report.orders_placed == 0
    assert restarted_strategy.calls == 1
    assert restored.account.positions.get(SYM).quantity == 100


def test_restart_restores_daily_order_count():
    policies = RiskPolicies(order=OrderPolicy(max_orders_per_day=1))
    strat = _ScriptedStrategy(signals_per_call=[[_buy(100)]], universe=[SYM])
    runner, _ = _build_runner(
        strat,
        current_price=11.0,
        risk_policies=policies,
    )
    runner.start(initial_cash=100_000.0)
    runner.tick()

    restarted_strategy = _ScriptedStrategy(signals_per_call=[[]], universe=[SYM])
    restarted, _ = _build_runner(
        restarted_strategy,
        current_price=11.0,
        risk_policies=policies,
    )
    restored = restarted.start(initial_cash=100_000.0)
    decision = restarted.risk.check_pre_trade(
        symbol="000002.SZ",
        side="BUY",
        quantity=100,
        price=11.0,
        account=restored.account,
    )

    assert restarted.risk._orders_today[market_today()] == 1
    assert not decision.passed
    assert decision.rule == "max_orders_per_day"
