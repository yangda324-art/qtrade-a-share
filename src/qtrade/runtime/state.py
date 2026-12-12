"""账户/持仓的持久化与恢复。

核心约束：进程崩了重启后，模拟盘的钱、持仓、累计盈亏必须能完整恢复。
否则就成了"每次重启都重置"的玩具。

实现：
- 每个长跑会话对应一条 ``StrategyRun`` 记录
- ``LiveRunner`` 每个 tick 完成后，写一条 ``AccountSnapshot`` 和每个标的的 ``PositionSnapshot``
- 启动时，``StateManager.load_or_create()`` 找最近的活跃 run：
    - 找到 → 用最近一条 snapshot 重建 ``Account`` 和 ``PositionBook``，复用 run_id
    - 没找到 → 创建新 run、空账户

注意：
- 这里恢复的是"账户层面"的状态。如果成交已落库但最新快照尚未写入，
  会从 ``TradeFill`` 重放快照之后的成交
- T+1 锁仓信息是恢复的盲点（snapshot 只存了 quantity / available 数字，不知道 today_buy）
  → 启动时如果是同一交易日，依赖恢复出的 quantity/available 差值近似；跨日则交给 ``settle_t1_all``
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from decimal import Decimal

from sqlalchemy import select

from qtrade.core.logging import get_logger
from qtrade.core.time import market_date_from_utc_naive, market_today, utcnow
from qtrade.execution.account import Account
from qtrade.execution.fees import AStockFeeModel
from qtrade.execution.position import Position
from qtrade.persistence import session_scope
from qtrade.persistence.models import (
    AccountSnapshot,
    OrderRecord,
    OrderSide,
    OrderStatus,
    OrderType,
    PositionSnapshot,
    StrategyRun,
    TradeFill,
)

log = get_logger(__name__)


@dataclass
class RunSession:
    """活跃运行会话句柄。"""

    run_id: int
    run_uid: str
    strategy_id: str
    mode: str
    account: Account


class StateManager:
    """状态加载 / 持久化。"""

    def __init__(self, *, strategy_id: str, mode: str = "paper") -> None:
        self.strategy_id = strategy_id
        self.mode = mode

    # ---------------- 加载 / 创建 ----------------

    def load_or_create(self, *, initial_cash: float = 100_000.0, config: dict | None = None) -> RunSession:
        """找最近未结束的同名 run；若无则新建。"""
        with session_scope() as s:
            stmt = (
                select(StrategyRun)
                .where(
                    StrategyRun.strategy_id == self.strategy_id,
                    StrategyRun.mode == self.mode,
                    StrategyRun.ended_at.is_(None),
                )
                .order_by(StrategyRun.started_at.desc())
            )
            existing = s.scalars(stmt).first()
            if existing:
                run_id = existing.id
                run_uid = existing.run_uid
                log.info("resume existing run | id={} uid={}", run_id, run_uid)
                account = self._restore_account(s, run_id, default_cash=initial_cash)
                return RunSession(
                    run_id=run_id, run_uid=run_uid,
                    strategy_id=self.strategy_id, mode=self.mode,
                    account=account,
                )

            # 新建
            run_uid = uuid.uuid4().hex[:16]
            run = StrategyRun(
                run_uid=run_uid,
                strategy_id=self.strategy_id,
                strategy_version="dev",        # TODO: 接 git sha
                mode=self.mode,
                started_at=utcnow(),
                config_json=config or {},
            )
            s.add(run)
            s.flush()
            run_id = run.id
            log.info("create new run | id={} uid={}", run_id, run_uid)

            account = Account(initial_cash=Decimal(str(initial_cash)))
            return RunSession(
                run_id=run_id, run_uid=run_uid,
                strategy_id=self.strategy_id, mode=self.mode,
                account=account,
            )

    def end(self, run: RunSession, note: str | None = None) -> None:
        """标记 run 结束（写 ended_at）。"""
        with session_scope() as s:
            obj = s.get(StrategyRun, run.run_id)
            if obj and obj.ended_at is None:
                obj.ended_at = utcnow()
                if note:
                    obj.notes = (obj.notes or "") + f"\n[{utcnow().isoformat()}] {note}"

    # ---------------- 持久化 snapshot ----------------

    def snapshot(self, run: RunSession) -> None:
        """把当前账户 + 持仓写一条 snapshot。每个 tick 末尾或盘后调一次。"""
        ts = utcnow()
        with session_scope() as s:
            self._add_snapshot_records(s, run.run_id, run.account, ts=ts)

    # ---------------- 内部：从 snapshot 重建 ----------------

    def _restore_account(self, s, run_id: int, *, default_cash: float) -> Account:
        latest = s.scalars(
            select(AccountSnapshot)
            .where(AccountSnapshot.run_id == run_id)
            .order_by(AccountSnapshot.ts.desc())
        ).first()

        if latest:
            account = Account(initial_cash=latest.total_assets)  # 占位，之后覆盖
            account.cash = Decimal(str(latest.cash))
            account.frozen_cash = Decimal(str(latest.frozen_cash))
            account.realized_pnl = Decimal(str(latest.realized_pnl))
            self._restore_positions_at_snapshot(s, run_id, account, snapshot_ts=latest.ts)
            replay_after = latest.ts
            expected_total_assets = Decimal(str(latest.total_assets))
        else:
            log.info("no prior snapshot for run_id={}, init cash={}", run_id, default_cash)
            account = Account(initial_cash=Decimal(str(default_cash)))
            replay_after = None
            expected_total_assets = Decimal(str(default_cash))

        replayed = self._replay_fills_after_snapshot(
            s,
            run_id,
            account,
            after_ts=replay_after,
        )
        if replayed:
            expected_total_assets = account.total_assets

        reconciled = self._reconcile_open_limit_orders(
            s,
            run_id,
            account,
            expected_total_assets=expected_total_assets,
        )
        if replayed or reconciled:
            self._add_snapshot_records(s, run_id, account, ts=utcnow())

        log.info(
            "restored | run_id={} cash={:.2f} positions={} mv={:.2f}",
            run_id, float(account.cash), len(account.positions.positions),
            float(account.market_value),
        )
        return account

    @staticmethod
    def _add_snapshot_records(s, run_id: int, account: Account, *, ts) -> None:
        """写入同一时点的账户和持仓快照。

        数量为 0 的持仓也要写入，用作明确的平仓终态。
        """
        s.add(
            AccountSnapshot(
                run_id=run_id,
                cash=account.cash,
                frozen_cash=account.frozen_cash,
                market_value=account.market_value,
                total_assets=account.total_assets,
                realized_pnl=account.realized_pnl,
                unrealized_pnl=account.unrealized_pnl,
                ts=ts,
            )
        )
        for pos in account.positions:
            s.add(
                PositionSnapshot(
                    run_id=run_id,
                    symbol=pos.symbol,
                    quantity=pos.quantity,
                    available_quantity=pos.available,
                    avg_cost=pos.avg_cost,
                    market_price=pos.market_price,
                    market_value=pos.market_value,
                    unrealized_pnl=pos.unrealized_pnl,
                    ts=ts,
                )
            )

    @staticmethod
    def _restore_positions_at_snapshot(s, run_id: int, account: Account, *, snapshot_ts) -> None:
        """恢复与账户快照完全同时写入的持仓集合。

        不能按 symbol 分别取历史最新记录：平仓后的旧实现没有写 0 持仓，
        那样会把更早的非零持仓复活。
        """
        snapshot_is_today = market_date_from_utc_naive(snapshot_ts) == market_today()
        positions = s.scalars(
            select(PositionSnapshot).where(
                PositionSnapshot.run_id == run_id,
                PositionSnapshot.ts == snapshot_ts,
            )
        ).all()
        for ps in positions:
            if ps.quantity <= 0:
                continue
            if snapshot_is_today:
                available = ps.available_quantity
                today_buy = max(0, ps.quantity - ps.available_quantity)
            else:
                available = ps.quantity
                today_buy = 0
            account.positions.positions[ps.symbol] = Position(
                symbol=ps.symbol,
                quantity=ps.quantity,
                available=available,
                today_buy=today_buy,
                avg_cost=Decimal(str(ps.avg_cost)),
                market_price=Decimal(str(ps.market_price)),
            )

    @staticmethod
    def _replay_fills_after_snapshot(s, run_id: int, account: Account, *, after_ts) -> int:
        """重放最新账户快照之后已落库的成交。"""
        stmt = (
            select(TradeFill, OrderRecord)
            .join(OrderRecord, TradeFill.order_id == OrderRecord.id)
            .where(OrderRecord.run_id == run_id)
            .order_by(TradeFill.filled_at.asc(), TradeFill.id.asc())
        )
        if after_ts is not None:
            stmt = stmt.where(TradeFill.filled_at > after_ts)
        fills = s.execute(stmt).all()
        if not fills:
            return 0

        fee_model = AStockFeeModel()
        replay_date = market_date_from_utc_naive(after_ts) if after_ts is not None else None
        for fill, order in fills:
            fill_date = market_date_from_utc_naive(fill.filled_at)
            if replay_date is not None and fill_date > replay_date:
                account.positions.settle_t1_all()
            replay_date = fill_date

            quantity = int(fill.quantity)
            price = Decimal(str(fill.price))
            fees = Decimal(str(fill.commission)) + Decimal(str(fill.stamp_tax))
            pos = account.positions.get(order.symbol)

            if order.order_type == OrderType.LIMIT and order.limit_price is not None:
                if order.side == OrderSide.BUY:
                    limit_price = Decimal(str(order.limit_price))
                    reserve_fees = fee_model.calc(
                        symbol=order.symbol,
                        side=OrderSide.BUY.value,
                        quantity=quantity,
                        price=float(limit_price),
                    )
                    account.unfreeze(limit_price * Decimal(quantity) + reserve_fees.total)
                else:
                    pos.available = min(pos.quantity, pos.available + quantity)

            if order.side == OrderSide.BUY:
                account.cash -= price * Decimal(quantity) + fees
                pos.add_buy(quantity, price, fees=fees)
                pos.update_market_price(price)
            else:
                realized_before = pos.realized_pnl
                try:
                    pos.add_sell(quantity, price)
                except ValueError as exc:
                    raise RuntimeError(
                        f"cannot replay fill {fill.id} for {order.symbol}: {exc}"
                    ) from exc
                realized_delta = pos.realized_pnl - realized_before - fees
                account.settle_sell(
                    proceeds=price * Decimal(quantity) - fees,
                    realized_delta=realized_delta,
                )

        if replay_date is not None and replay_date < market_today():
            account.positions.settle_t1_all()
        log.warning("replayed {} fills after snapshot | run_id={}", len(fills), run_id)
        return len(fills)

    def _reconcile_open_limit_orders(
        self,
        s,
        run_id: int,
        account: Account,
        *,
        expected_total_assets: Decimal,
    ) -> bool:
        """用数据库中的未成交限价单修正账户冻结/可卖状态。

        这处理一个实际故障场景：进程在写入 SUBMITTED LIMIT 后、写 snapshot 前崩溃。
        重启时如果只读旧 snapshot，会丢失冻结资金或可卖锁定。
        """
        orders = s.scalars(
            select(OrderRecord).where(
                OrderRecord.run_id == run_id,
                OrderRecord.order_type == OrderType.LIMIT,
                OrderRecord.status == OrderStatus.SUBMITTED,
            )
        ).all()
        if not orders:
            return False

        fee_model = AStockFeeModel()
        expected_frozen = Decimal("0")
        pending_sell: dict[str, int] = {}

        for order in orders:
            if order.limit_price is None:
                continue
            price = Decimal(str(order.limit_price))
            if order.side == OrderSide.BUY:
                fees = fee_model.calc(
                    symbol=order.symbol,
                    side=OrderSide.BUY.value,
                    quantity=order.quantity,
                    price=float(price),
                )
                expected_frozen += price * Decimal(order.quantity) + fees.total
            else:
                pending_sell[order.symbol] = pending_sell.get(order.symbol, 0) + order.quantity

        changed = False
        if expected_frozen > account.frozen_cash:
            account.frozen_cash = expected_frozen
            excess_assets = account.total_assets - expected_total_assets
            if excess_assets > 0:
                account.cash -= min(account.cash, excess_assets)
            changed = True

        for sym, locked_qty in pending_sell.items():
            pos = account.positions.get(sym)
            max_available = max(0, pos.quantity - locked_qty)
            adjusted = min(pos.available, max_available)
            if adjusted != pos.available:
                pos.available = adjusted
                changed = True
        return changed
