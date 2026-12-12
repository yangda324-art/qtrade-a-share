"""Paper 限价单生命周期工具。

当前 paper 执行层只支持 DAY 限价单：当日收盘、run 正常结束，或下一个
交易日恢复时，未成交订单必须过期并释放冻结资源。GTC 需要独立的数据库
字段和券商语义，在实现前不得默认当作 DAY 执行。
"""
from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from sqlalchemy import select

from qtrade.core.logging import get_logger
from qtrade.core.time import market_date_from_utc_naive, utcnow
from qtrade.execution.account import Account
from qtrade.execution.fees import FeeModel
from qtrade.persistence import session_scope
from qtrade.persistence.models import OrderRecord, OrderSide, OrderStatus, OrderType

log = get_logger(__name__)


def expire_day_limit_orders(
    *,
    run_id: int,
    account: Account,
    fee_model: FeeModel,
    strategy_id: str | None = None,
    symbols: set[str] | None = None,
    now: datetime | None = None,
    force: bool = False,
    reason: str = "DAY order expired",
) -> list[OrderRecord]:
    """过期当前 run 的 DAY 限价单，并释放冻结资金/可卖数量。

    ``force=False`` 只处理创建日早于当前市场日期的遗留单；``force=True``
    用于盘后或 run 结束，过期所有未成交单。
    """
    current = now or utcnow()
    current_market_date = market_date_from_utc_naive(current)
    with session_scope() as s:
        stmt = select(OrderRecord).where(
            OrderRecord.run_id == run_id,
            OrderRecord.order_type == OrderType.LIMIT,
            OrderRecord.status == OrderStatus.SUBMITTED,
        )
        if strategy_id is not None:
            stmt = stmt.where(OrderRecord.strategy_id == strategy_id)
        if symbols:
            stmt = stmt.where(OrderRecord.symbol.in_(symbols))
        candidates = list(s.scalars(stmt).all())
        expired: list[OrderRecord] = []
        for order in candidates:
            created_market_date = market_date_from_utc_naive(order.created_at)
            if not force and (
                current_market_date is None
                or created_market_date is None
                or created_market_date >= current_market_date
            ):
                continue
            _release_order_reserve(account=account, fee_model=fee_model, order=order)
            order.status = OrderStatus.EXPIRED
            order.reject_reason = reason
            expired.append(order)
        if expired:
            s.flush()
            log.info(
                "expired {} DAY limit orders | run_id={} force={}",
                len(expired),
                run_id,
                force,
            )
        return expired


def _release_order_reserve(*, account: Account, fee_model: FeeModel, order: OrderRecord) -> None:
    if order.side == OrderSide.BUY:
        if order.limit_price is None:
            return
        price = Decimal(str(order.limit_price))
        fees = fee_model.calc(
            symbol=order.symbol,
            side=OrderSide.BUY.value,
            quantity=order.quantity,
            price=float(price),
        )
        account.unfreeze(price * Decimal(order.quantity) + fees.total)
        return

    pos = account.positions.get(order.symbol)
    pos.available = min(pos.quantity, pos.available + order.quantity)
