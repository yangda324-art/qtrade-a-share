"""事件驱动回测引擎。

最重要的设计点：**防 look-ahead**。

实现：
- 所有标的的日线对齐到统一的交易日序列。
- 对每个交易日 ``t``：
    1. **盘前**：T+1 解锁、刷新开盘价、执行上一根 K 线产生的信号
    2. **盘后**：刷新收盘价，``ctx.history`` **只切到 t（含）**
    3. 策略产生的 ``Signal`` 进入队列，只能在该标的下一个可交易日开盘成交
    4. 跑账户级风控并记录收盘权益
- 回测开始前记录初始资金基线，避免遗漏第一个交易日的收益/费用。

后续优化点（已留接口）：
- 滑点模型可换：``slippage_bps`` 或注入自定义函数
- 多股票组合：当前简化为按信号顺序处理；做多策略组合时可加 portfolio 层
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from decimal import Decimal

import pandas as pd

from qtrade.backtest.metrics import BACKTEST_METRICS_MODEL, Metrics, compute_metrics
from qtrade.core.logging import get_logger
from qtrade.data.loader import DataLoader, get_loader
from qtrade.execution.account import Account
from qtrade.execution.broker.paper import PaperBroker
from qtrade.execution.fees import AStockFeeModel
from qtrade.execution.oms import OMS
from qtrade.persistence import init_db
from qtrade.persistence.models import OrderSide, OrderStatus, OrderType
from qtrade.risk.engine import RiskEngine
from qtrade.risk.policies import RiskPolicies, load_risk_policies
from qtrade.strategies.base import Signal, Strategy, StrategyContext

log = get_logger(__name__)

BACKTEST_EXECUTION_MODEL = "next_bar_open"


@dataclass
class BacktestResult:
    metrics: Metrics
    equity_curve: list[tuple[datetime, Decimal]]
    trades: list[dict]
    final_account: dict
    trade_count: int | None = None
    execution_model: str = BACKTEST_EXECUTION_MODEL
    metrics_model: str = BACKTEST_METRICS_MODEL
    pending_signal_count: int = 0


@dataclass(frozen=True)
class _FillOutcome:
    symbol: str
    side: str
    quantity: int
    price: float
    realized_pnl_delta: float
    position_quantity_before: int
    position_quantity_after: int

    @property
    def notional(self) -> float:
        return self.price * self.quantity


@dataclass
class _BarCursor:
    frame: pd.DataFrame
    next_index: int = 0
    history_end: int = 0

    def advance(self, day: pd.Timestamp) -> pd.Series | None:
        if self.next_index >= len(self.frame):
            return None
        dates = self.frame["date"]
        if dates.iat[self.next_index] != day:
            return None

        start = self.next_index
        end = start + 1
        while end < len(self.frame) and dates.iat[end] == day:
            end += 1
        self.next_index = end
        self.history_end = end
        return self.frame.iloc[start]

    @property
    def history(self) -> pd.DataFrame:
        # Strategies receive a read-only slice; no historical rows are copied.
        return self.frame.iloc[:self.history_end]


@dataclass
class BacktestEngine:
    strategy: Strategy
    start: date
    end: date
    initial_cash: float = 100_000.0
    risk_policies: RiskPolicies | None = None
    loader: DataLoader = field(default_factory=get_loader)
    slippage_bps: float = 1.0
    persist: bool = False              # 是否把订单写库（默认关，避免回测污染审计表）
    record_trades: bool = True         # 批量回测可关闭完整成交明细，降低内存占用
    evaluation_start: date | None = None  # 此前数据只用于指标预热，不参与交易或绩效

    def run(self) -> BacktestResult:
        if self.start > self.end:
            raise ValueError("start 不能晚于 end")
        evaluation_start = self.evaluation_start or self.start
        if not self.start <= evaluation_start <= self.end:
            raise ValueError("evaluation_start 必须在 start（含）与 end（含）之间")

        # ----- 准备数据 -----
        symbols = list(self.strategy.universe)
        if not symbols:
            raise ValueError("strategy.universe 为空")

        bars: dict[str, _BarCursor] = {}
        for sym in symbols:
            df = self.loader.get_daily_bars(sym, start=self.start, end=self.end)
            if df.empty:
                log.warning("no bars for {}, skipping", sym)
                continue
            df = df.sort_values("date").reset_index(drop=True)
            df["date"] = pd.to_datetime(df["date"])
            bars[sym] = _BarCursor(df)

        if not bars:
            raise RuntimeError("no usable data")

        # 统一交易日序列（任何一个标的有数据即视为交易日）
        all_dates = sorted({d for cursor in bars.values() for d in cursor.frame["date"]})
        evaluation_dates = [
            value for value in all_dates if self._as_datetime(value).date() >= evaluation_start
        ]
        if not evaluation_dates:
            raise RuntimeError("evaluation period has no usable data")

        # ----- 准备账户/Broker/OMS/风控 -----
        account = Account(initial_cash=Decimal(str(self.initial_cash)))
        broker = PaperBroker(
            account=account,
            fee_model=AStockFeeModel(),
            slippage_bps=self.slippage_bps,
        )
        risk = RiskEngine(policies=self.risk_policies or load_risk_policies())

        if self.persist:
            init_db()
        oms = (
            OMS(
                broker=broker,
                strategy_id=self.strategy.id,
                risk_check=lambda _ctx: (True, None),  # 已在 _execute_signal 用真实成交价做过风控
            )
            if self.persist
            else None
        )

        trades: list[dict] = []
        completed_trade_pnls: list[float] = []
        open_cycle_pnls: dict[str, float] = {}
        exposures: list[float] = []
        traded_notional = 0.0
        trade_count = 0
        pending_signals: list[tuple[datetime, Signal]] = []
        circuit_warning_logged = False

        first_ts = self._as_datetime(evaluation_dates[0])
        baseline_ts = first_ts.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(microseconds=1)
        account.snapshot(baseline_ts)

        self.strategy.on_start()
        try:
            for t in all_dates:
                ts_dt = self._as_datetime(t)

                # 评估期前只推进历史游标。策略、订单、账户和绩效均从
                # evaluation_start 开始，避免把训练期交易混入样本外结果。
                if ts_dt.date() < evaluation_start:
                    for cursor in bars.values():
                        cursor.advance(t)
                    continue

                # 1) 盘前：T+1 解锁、风控日重置
                account.positions.settle_t1_all()
                broker.reset_daily()
                risk.reset_daily(ts_dt.date())

                # 2) 以 t 的开盘价执行上一根 K 线产生的信号。
                open_today: dict[str, float] = {}
                close_today: dict[str, float] = {}
                for sym, cursor in bars.items():
                    row = cursor.advance(t)
                    if row is not None:
                        open_price = float(row["open"])
                        close_price = float(row["close"])
                        if pd.notna(open_price) and open_price > 0:
                            open_today[sym] = open_price
                        if pd.notna(close_price) and close_price > 0:
                            close_today[sym] = close_price

                broker.update_market(open_today)

                still_pending: list[tuple[datetime, Signal]] = []
                for signal_ts, sig in pending_signals:
                    if sig.symbol not in open_today:
                        still_pending.append((signal_ts, sig))
                        continue
                    outcome = self._execute_signal(
                        sig,
                        broker,
                        risk,
                        account,
                        t,
                        trades,
                        oms,
                        signal_ts=signal_ts,
                        trade_index=trade_count,
                        record_trade=self.record_trades,
                    )
                    if outcome is not None:
                        trade_count += 1
                        traded_notional += outcome.notional
                        if outcome.side == "SELL":
                            cycle_pnl = open_cycle_pnls.get(outcome.symbol, 0.0) + outcome.realized_pnl_delta
                            if outcome.position_quantity_after == 0:
                                completed_trade_pnls.append(cycle_pnl)
                                open_cycle_pnls.pop(outcome.symbol, None)
                            else:
                                open_cycle_pnls[outcome.symbol] = cycle_pnl
                pending_signals = still_pending

                # 3) 收盘价只用于持仓盯市和本日策略决策。
                broker.update_market(close_today)

                # 4) 每个标的跑策略；可执行信号留到下一根 K 线开盘。
                for sym, cursor in bars.items():
                    if sym not in close_today:
                        continue
                    hist = cursor.history
                    if hist.empty:
                        continue
                    ctx = StrategyContext(
                        ts=ts_dt,
                        symbol=sym,
                        history=hist,
                        account=account,
                    )
                    try:
                        signals = self.strategy.on_bar(ctx)
                    except Exception as e:
                        log.exception("strategy error on {} @ {}: {}", sym, t, e)
                        continue

                    for sig in signals:
                        if sig.action in {"BUY", "SELL"}:
                            pending_signals.append((ts_dt, sig))

                # 5) 盘后：账户级风控 + 权益快照
                acct_decision = risk.check_account(account, ts=ts_dt)
                if not acct_decision.passed and not circuit_warning_logged:
                    log.warning("circuit broken: {}", acct_decision.detail)
                    circuit_warning_logged = True
                account.snapshot(ts_dt)
                total_assets = account.total_assets
                exposure = float(account.market_value / total_assets) if total_assets > 0 else 0.0
                exposures.append(exposure)
        finally:
            self.strategy.on_finish()

        metrics = compute_metrics(
            account.equity_curve,
            trade_pnls=completed_trade_pnls,
            fill_count=trade_count,
            traded_notional=traded_notional,
            exposures=exposures,
        )
        return BacktestResult(
            metrics=metrics,
            equity_curve=list(account.equity_curve),
            trades=trades,
            final_account=account.to_dict(),
            trade_count=trade_count,
            execution_model=BACKTEST_EXECUTION_MODEL,
            metrics_model=BACKTEST_METRICS_MODEL,
            pending_signal_count=len(pending_signals),
        )

    # ------------------------------------------------------------------

    def _execute_signal(
        self,
        sig: Signal,
        broker: PaperBroker,
        risk: RiskEngine,
        account: Account,
        ts,
        trades: list[dict],
        oms: OMS | None = None,
        *,
        signal_ts: datetime | None = None,
        trade_index: int = 0,
        record_trade: bool = True,
    ) -> _FillOutcome | None:
        if sig.action not in {"BUY", "SELL"}:
            return None
        side = OrderSide(sig.action)
        price_now = float(broker.last_prices.get(sig.symbol, Decimal("0")))
        if price_now <= 0:
            return None

        execution_ts = self._as_datetime(ts)
        source_signal_ts = signal_ts or execution_ts

        decision = risk.check_pre_trade(
            symbol=sig.symbol,
            side=sig.action,
            quantity=sig.quantity,
            price=price_now,
            account=account,
            today=execution_ts.date(),
        )
        if not decision.passed:
            log.info("risk reject | {} {} {}@{} | {}",
                     sig.action, sig.quantity, sig.symbol, price_now, decision.detail)
            return None

        cash_before = account.cash
        realized_before = account.realized_pnl
        existing_position = account.positions.positions.get(sig.symbol)
        position_quantity_before = existing_position.quantity if existing_position is not None else 0
        try:
            if oms is not None:
                order = oms.place_order(
                    symbol=sig.symbol,
                    side=side,
                    quantity=sig.quantity,
                    order_type=OrderType.MARKET,
                    decision_id=sig.metadata.get("decision_id")
                    if isinstance(sig.metadata.get("decision_id"), int)
                    else None,
                    ts=execution_ts,
                    salt=f"bt-{trade_index}",
                )
                status = order.status
                filled_quantity = order.filled_quantity
                avg_fill_price = order.avg_fill_price
                commission = order.commission
                stamp_tax = order.stamp_tax
            else:
                res = broker.submit_order(
                    client_order_id=f"BT-{sig.symbol}-{ts}",
                    symbol=sig.symbol,
                    side=side,
                    order_type=OrderType.MARKET,
                    quantity=sig.quantity,
                )
                status = res.status
                filled_quantity = res.filled_quantity
                avg_fill_price = res.avg_fill_price
                commission = res.commission
                stamp_tax = res.stamp_tax
        except Exception as e:
            log.exception("broker error: {}", e)
            return None

        if status == OrderStatus.FILLED:
            pnl_delta = float(account.realized_pnl - realized_before) if sig.action == "SELL" else 0.0
            position_quantity_after = account.positions.get(sig.symbol).quantity
            outcome = _FillOutcome(
                symbol=sig.symbol,
                side=sig.action,
                quantity=filled_quantity,
                price=float(avg_fill_price or 0),
                realized_pnl_delta=pnl_delta,
                position_quantity_before=position_quantity_before,
                position_quantity_after=position_quantity_after,
            )
            if record_trade:
                trades.append(
                    {
                        "fill_index": trade_index + 1,
                        "ts": str(execution_ts),
                        "signal_ts": str(source_signal_ts),
                        "execution_ts": str(execution_ts),
                        "execution_price_field": "open",
                        "symbol": sig.symbol,
                        "side": sig.action,
                        "quantity": filled_quantity,
                        "price": float(avg_fill_price or 0),
                        "commission": float(commission),
                        "stamp_tax": float(stamp_tax),
                        "reason": sig.reason,
                        "cash_before": float(cash_before),
                        "cash_after": float(account.cash),
                        "realized_pnl_delta": pnl_delta,
                        "position_quantity_before": position_quantity_before,
                        "position_quantity_after": position_quantity_after,
                    }
                )
            return outcome
        return None

    @staticmethod
    def _as_datetime(value) -> datetime:
        if hasattr(value, "to_pydatetime"):
            return value.to_pydatetime()
        if isinstance(value, datetime):
            return value
        return datetime.combine(value, datetime.min.time())

    def _risk_check_adapter(self, ctx: dict, risk: RiskEngine, account: Account) -> tuple[bool, str | None]:
        d = risk.check_pre_trade(
            symbol=ctx["symbol"],
            side=ctx["side"],
            quantity=int(ctx["quantity"]),
            price=float(ctx.get("limit_price") or 0) or 1.0,
            account=account,
        )
        return d.passed, d.detail
