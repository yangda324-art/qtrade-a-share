"""LiveRunner：实时盯盘核心循环。

每次 ``tick()`` 做的事：
1. 拉所有 universe 标的的最新快照（akshare）
2. 把价格喂给 ``PaperBroker`` → 触发挂单撮合 + 更新持仓 mark price
3. 拉历史日线 + 拼上今日实时价 → 给策略生成信号
4. 普通模式把信号过风控并经 OMS 下单；观察模式只把信号写入审计日志
5. 调用 ``StateManager.snapshot()`` 把账户 + 持仓写一条快照

设计取舍：
- 我们的策略是日级的（双均线、LLM Agent 等都看日线）。盘中频繁 tick **不应**让策略
  反复"下又撤"。处理方式：每个 tick 把当日实时价当成"今天还没收盘的最后一根 K 线"
  追加到历史末尾，策略按这条新 K 线做判断。
- 当日已经在某个 symbol 上下过单了，再来的 tick 就跳过——避免追单/撤单循环。
  这是简化做法；真正灵活的策略要自己管理"目标仓位"语义。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal

import pandas as pd
from sqlalchemy import func, select

from qtrade.core.config import get_settings
from qtrade.core.exceptions import RiskRejected
from qtrade.core.logging import get_logger
from qtrade.core.time import MARKET_TZ, market_today, utcnow
from qtrade.data.adapters.base import Quote
from qtrade.data.loader import DataLoader, get_loader
from qtrade.execution.broker.paper import PaperBroker
from qtrade.execution.oms import OMS
from qtrade.persistence import session_scope
from qtrade.persistence.models import (
    AccountSnapshot,
    AgentDecision,
    OrderRecord,
    OrderSide,
    OrderStatus,
    OrderType,
    PositionSnapshot,
    TickLog,
)
from qtrade.risk.engine import RiskEngine
from qtrade.runtime.limit_order_manager import PersistentLimitOrderManager
from qtrade.runtime.run_lock import RunProcessLock
from qtrade.runtime.state import RunSession, StateManager
from qtrade.strategies.base import Signal, Strategy, StrategyContext

log = get_logger(__name__)


@dataclass
class TickReport:
    """单次 tick 执行结果，给 scheduler / UI 看。"""

    ts: datetime
    quotes_count: int
    signals_generated: int
    orders_placed: int
    risk_rejected: int
    strategy_skipped: int = 0
    limit_orders_submitted: int = 0
    limit_orders_matched: int = 0
    observed_signals: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class SubmitResult:
    """单个策略信号的提交结果，用于 tick 审计。"""

    kind: str
    reason: str | None = None


@dataclass
class LiveRunner:
    strategy: Strategy
    state: StateManager
    risk: RiskEngine
    broker: PaperBroker
    loader: DataLoader = field(default_factory=get_loader)
    history_lookback_days: int = 90       # 拉多少天历史日线供策略看
    skip_if_traded_today: bool = True
    decision_interval_seconds: int = 0    # >0 时限制每个标的策略决策频率；行情和撮合仍每 tick 执行
    max_quote_age_seconds: int | None = None
    max_price_deviation_bps: int | None = None
    enforce_trading_session: bool = True
    enforce_single_process: bool = True
    observe_only: bool = False
    run_config: dict = field(default_factory=dict)

    # 内部
    _session: RunSession | None = None
    _oms: OMS | None = None
    _limit_orders: PersistentLimitOrderManager | None = None
    _today_traded: set[str] = field(default_factory=set)
    _today_date: date | None = None
    _last_decision_at: dict[str, datetime] = field(default_factory=dict)
    _process_lock: RunProcessLock | None = None

    def __post_init__(self) -> None:
        realtime_cfg = get_settings().trading.realtime
        if self.max_quote_age_seconds is None:
            self.max_quote_age_seconds = realtime_cfg.max_quote_age_seconds
        if self.max_price_deviation_bps is None:
            self.max_price_deviation_bps = realtime_cfg.max_price_deviation_bps

    # ---------------- 生命周期 ----------------

    def start(self, *, initial_cash: float = 100_000.0) -> RunSession:
        if self._session is not None:
            raise RuntimeError("LiveRunner already started")
        lock = RunProcessLock(strategy_id=self.state.strategy_id, mode=self.state.mode)
        if self.enforce_single_process:
            lock.acquire()
            self._process_lock = lock
        try:
            self._session = self.state.load_or_create(
                initial_cash=initial_cash,
                config=self.run_config,
            )
            self.broker.account = self._session.account     # 把恢复出的账户接给 broker

            if not self.observe_only:
                self._oms = OMS(
                    broker=self.broker,
                    strategy_id=self.strategy.id,
                    run_id=self._session.run_id,
                    risk_check=self._risk_adapter,
                )
                self._limit_orders = PersistentLimitOrderManager(
                    broker=self.broker,
                    strategy_id=self.strategy.id,
                    run_id=self._session.run_id,
                    risk_check=self._risk_adapter,
                )
                expired = self._limit_orders.expire_day_orders(run=self._session)
                if expired:
                    self.state.snapshot(self._session)
            self._restore_risk_runtime_state()
            # 让策略知道当前 run_id（用于 LLM agent_decisions 落库归属）
            if hasattr(self.strategy, "run_id"):
                self.strategy.run_id = self._session.run_id
            if (
                hasattr(self.strategy, "allow_limit_orders")
                and "allow_limit_orders" not in getattr(self.strategy, "params", {})
            ):
                self.strategy.allow_limit_orders = not self.observe_only
            self.strategy.on_start()
            self._heartbeat_process_lock()
            log.info(
                "LiveRunner started | strategy={} run_id={} observe_only={}",
                self.strategy.id,
                self._session.run_id,
                self.observe_only,
            )
            return self._session
        except Exception:
            if self._session is not None:
                self.state.end(self._session, note="start failed")
            self._session = None
            self._oms = None
            self._limit_orders = None
            if self._process_lock is not None:
                self._process_lock.release()
                self._process_lock = None
            raise

    def stop(self, note: str | None = None) -> None:
        if self._session is None:
            if self._process_lock is not None:
                self._process_lock.release()
                self._process_lock = None
            return
        session = self._session
        try:
            try:
                self.strategy.on_finish()
            except Exception as e:
                log.warning("strategy on_finish error: {}", e)
            if self._limit_orders is not None:
                self._limit_orders.expire_day_orders(
                    run=session,
                    force=True,
                    reason="run stopped; DAY order expired",
                )
            self.state.snapshot(session)
            self.state.end(session, note=note)
            log.info("LiveRunner stopped | run_id={}", session.run_id)
        finally:
            self._session = None
            self._oms = None
            self._limit_orders = None
            if self._process_lock is not None:
                self._process_lock.release()
                self._process_lock = None

    # ---------------- 盘前 / 盘后 ----------------

    def pre_market(self) -> None:
        """盘前 09:00 调用：T+1 解锁、风控日重置、清今日交易记忆。"""
        if not self._session:
            return
        self._heartbeat_process_lock()
        if self._limit_orders is not None:
            self._limit_orders.expire_day_orders(run=self._session)
        self._session.account.positions.settle_t1_all()
        self.broker.reset_daily()
        self.risk.reset_daily(today=market_today())
        self._today_traded.clear()
        self._last_decision_at.clear()
        self._today_date = market_today()
        self.state.snapshot(self._session)
        log.info("pre-market settled | T+1 unlocked + daily counters reset")

    def post_market(self) -> None:
        """盘后 15:30 调用：写日终 snapshot + 给账户级风控做检查。"""
        if not self._session:
            return
        self._heartbeat_process_lock()
        ts = utcnow()
        if self._limit_orders is not None:
            self._limit_orders.expire_day_orders(
                run=self._session,
                now=ts,
                force=True,
                reason="market closed; DAY order expired",
            )
        decision = self.risk.check_account(self._session.account, ts=ts)
        if not decision.passed:
            log.warning("ACCOUNT RISK TRIGGERED: {}", decision.detail)
        self._session.account.snapshot(ts)
        self.state.snapshot(self._session)
        log.info(
            "post-market | total_assets={:.2f} cash={:.2f} mv={:.2f} realized={:.2f}",
            float(self._session.account.total_assets),
            float(self._session.account.cash),
            float(self._session.account.market_value),
            float(self._session.account.realized_pnl),
        )
        trade_date = market_today()
        history_start = trade_date - timedelta(days=self.history_lookback_days * 2)
        for symbol in self.strategy.universe:
            try:
                source = self.loader.refresh_daily_close(
                    symbol,
                    trade_date=trade_date,
                    start=history_start,
                    adjust="qfq",
                )
                log.info(
                    "post-market daily close refreshed | symbol={} date={} source={}",
                    symbol,
                    trade_date,
                    source,
                )
            except Exception as exc:
                log.warning(
                    "post-market daily close refresh failed | symbol={} date={} error={}",
                    symbol,
                    trade_date,
                    exc,
                )

    # ---------------- 盘中 tick ----------------

    def tick(self, *, quotes: dict | None = None) -> TickReport:
        """跑一个 tick。

        ``quotes`` 可由上层（如 ``MultiStrategyRunner``）预拉后注入，
        避免多策略并行时同一个 tick 内重复拉行情。
        """
        if not self._session or (not self.observe_only and not self._oms):
            raise RuntimeError("LiveRunner not started; call start() first")

        ts = utcnow()
        self._heartbeat_process_lock()
        report = TickReport(ts=ts, quotes_count=0, signals_generated=0, orders_placed=0, risk_rejected=0)
        symbols = list(self.strategy.universe)

        # 1) 拉快照 + 推给 broker（除非上层已预拉）
        if quotes is None:
            try:
                quotes = self.loader.get_quotes(symbols)
            except Exception as e:
                log.exception("quote fetch failed: {}", e)
                report.errors.append(f"quotes: {e}")
                report.strategy_skipped = len(symbols)
                self._write_tick_log(
                    report,
                    symbols=symbols,
                    quotes={},
                    per_symbol=self._per_symbol_status(symbols, {}, now=ts),
                )
                return report
        # 只取本策略 universe 内的 quotes
        quotes = {sym: q for sym, q in quotes.items() if sym in symbols}
        per_symbol = self._per_symbol_status(symbols, quotes, now=ts)
        report.quotes_count = len(quotes)
        if not quotes:
            log.warning("empty quotes for {}, skipping tick", self.strategy.id)
            report.strategy_skipped = len(symbols)
            self._write_tick_log(report, symbols=symbols, quotes=quotes, per_symbol=per_symbol)
            return report
        live_prices = {
            sym: q.price for sym, q in quotes.items()
            if self._is_realtime_quote(q, now=ts)
        }
        if live_prices:
            self.broker.update_market(live_prices)

        held_symbols = {
            pos.symbol for pos in self._session.account.positions if pos.quantity > 0
        }
        missing_position_prices = held_symbols - set(live_prices)
        if missing_position_prices:
            reason = "持仓缺少可交易实时价：" + ", ".join(sorted(missing_position_prices))
            report.errors.append(f"account_mark_unavailable: {reason}")
            report.strategy_skipped = len(symbols)
            for sym in symbols:
                per_symbol[sym]["skip_reason"] = "account_mark_unavailable"
            self.state.snapshot(self._session)
            self._write_tick_log(report, symbols=symbols, quotes=quotes, per_symbol=per_symbol)
            return report

        account_decision = self.risk.check_account(self._session.account, ts=ts)
        if not account_decision.passed:
            report.risk_rejected += 1
            detail = account_decision.detail or "账户级风控熔断"
            report.errors.append(f"account_risk[{account_decision.rule or 'unknown'}]: {detail}")
            if self._limit_orders is not None:
                cancelled = self._limit_orders.cancel_open_orders(
                    run=self._session,
                    reason=f"account risk: {detail}",
                )
                if cancelled:
                    report.errors.append(f"account_risk_cancelled_limits: {len(cancelled)}")

        risk_action_symbols = (
            set()
            if self.observe_only
            else self._execute_position_risk_actions(
                ts=ts,
                quotes=quotes,
                report=report,
                per_symbol=per_symbol,
            )
        )

        if not account_decision.passed:
            report.strategy_skipped = len(symbols)
            for sym in symbols:
                if sym not in risk_action_symbols:
                    per_symbol[sym]["skip_reason"] = f"account_risk:{account_decision.rule}"
            self.state.snapshot(self._session)
            self._write_tick_log(report, symbols=symbols, quotes=quotes, per_symbol=per_symbol)
            return report

        try:
            matched = self._limit_orders.match_open_orders(run=self._session, prices=live_prices) if self._limit_orders else []
            blocked_limit_symbols: set[str] = set()
            for order in matched:
                if order.status == OrderStatus.FILLED:
                    report.limit_orders_matched += 1
                    self._today_traded.add(order.symbol)
                elif order.status == OrderStatus.REJECTED:
                    report.risk_rejected += 1
                    blocked_limit_symbols.add(order.symbol)
                    report.errors.append(
                        f"limit_final_reject[{order.symbol}]: {order.reject_reason or 'rejected'}"
                    )
        except Exception as e:
            log.exception("limit order match failed: {}", e)
            report.errors.append(f"limit_match: {e}")
            blocked_limit_symbols = set()
        open_limit_symbols = self._limit_orders.open_symbols() if self._limit_orders else set()

        # 2) 跑策略 & 下单
        for sym in symbols:
            if sym in risk_action_symbols:
                report.strategy_skipped += 1
                continue
            if self.skip_if_traded_today and sym in self._today_traded:
                per_symbol[sym]["skip_reason"] = "traded_today"
                report.strategy_skipped += 1
                continue
            if sym in blocked_limit_symbols:
                per_symbol[sym]["skip_reason"] = "limit_final_risk_rejected"
                report.strategy_skipped += 1
                continue
            if sym in open_limit_symbols:
                per_symbol[sym]["skip_reason"] = "open_limit_order"
                report.strategy_skipped += 1
                continue
            quote = quotes.get(sym)
            if quote is None or quote.price <= 0:
                per_symbol[sym]["skip_reason"] = "no_quote" if quote is None else "invalid_price"
                report.strategy_skipped += 1
                continue
            reject_reason = self._realtime_reject_reason(quote, now=ts)
            if reject_reason is not None:
                log.info(
                    "skip strategy on rejected realtime quote | strategy={} symbol={} source={} reason={}",
                    self.strategy.id, sym, quote.source, reject_reason,
                )
                per_symbol[sym]["skip_reason"] = reject_reason
                report.strategy_skipped += 1
                continue
            if not self._decision_due(sym, ts):
                per_symbol[sym]["skip_reason"] = "decision_interval"
                report.strategy_skipped += 1
                continue

            try:
                self._last_decision_at[sym] = ts
                per_symbol[sym]["strategy_executed"] = True
                signals = self._run_strategy_with_intraday_price(sym, quote, ts)
            except Exception as e:
                log.exception("strategy error on {}: {}", sym, e)
                report.errors.append(f"strategy[{sym}]: {e}")
                per_symbol[sym]["skip_reason"] = "strategy_error"
                continue

            for sig in signals:
                report.signals_generated += 1
                if self.observe_only:
                    observed = self._observed_signal_payload(sig, quote=quote, ts=ts)
                    report.observed_signals.append(observed)
                    per_symbol[sym].setdefault("observed_signals", []).append(observed)
                    log.info(
                        "SIGNAL OBSERVED | {} {} {} | reason={}",
                        sig.action,
                        sig.quantity,
                        sig.symbol,
                        sig.reason[:80],
                    )
                    continue
                result = self._submit(sig, ts, quote=quote)
                if result.kind == "placed":
                    report.orders_placed += 1
                    self._today_traded.add(sym)
                elif result.kind == "limit":
                    report.orders_placed += 1
                    report.limit_orders_submitted += 1
                    self._today_traded.add(sym)
                elif result.kind == "limit_filled":
                    report.orders_placed += 1
                    report.limit_orders_submitted += 1
                    report.limit_orders_matched += 1
                    self._today_traded.add(sym)
                elif result.kind == "risk":
                    report.risk_rejected += 1
                    self._record_signal_issue(report, per_symbol[sym], sig, result, issue_key="order_rejections")
                elif result.kind in {"skipped", "error"}:
                    self._record_signal_issue(report, per_symbol[sym], sig, result, issue_key="order_skips")

        # 3) 写 snapshot
        self.state.snapshot(self._session)
        self._write_tick_log(report, symbols=symbols, quotes=quotes, per_symbol=per_symbol)
        return report

    # ---------------- 内部 ----------------

    def _heartbeat_process_lock(self) -> None:
        if self._process_lock is not None:
            self._process_lock.heartbeat()

    def _restore_risk_runtime_state(self) -> None:
        """从审计记录恢复账户峰值、日内基线、计数器和跟踪高点。"""
        if self._session is None:
            return
        today = market_today()
        day_start, day_end = self._market_day_utc_bounds(today)
        run_id = self._session.run_id

        with session_scope() as s:
            peak_raw = s.scalar(
                select(func.max(AccountSnapshot.total_assets)).where(
                    AccountSnapshot.run_id == run_id
                )
            )
            first_today = s.scalars(
                select(AccountSnapshot)
                .where(
                    AccountSnapshot.run_id == run_id,
                    AccountSnapshot.ts >= day_start,
                    AccountSnapshot.ts < day_end,
                )
                .order_by(AccountSnapshot.ts.asc())
            ).first()
            today_orders = list(
                s.scalars(
                    select(OrderRecord).where(
                        OrderRecord.run_id == run_id,
                        OrderRecord.created_at >= day_start,
                        OrderRecord.created_at < day_end,
                    )
                ).all()
            )

            active_symbols = {
                pos.symbol
                for pos in self._session.account.positions
                if pos.quantity > 0
            }
            high_water_prices: dict[str, Decimal] = {}
            for symbol in active_symbols:
                latest_flat_ts = s.scalar(
                    select(func.max(PositionSnapshot.ts)).where(
                        PositionSnapshot.run_id == run_id,
                        PositionSnapshot.symbol == symbol,
                        PositionSnapshot.quantity <= 0,
                    )
                )
                high_stmt = select(func.max(PositionSnapshot.market_price)).where(
                    PositionSnapshot.run_id == run_id,
                    PositionSnapshot.symbol == symbol,
                    PositionSnapshot.quantity > 0,
                )
                if latest_flat_ts is not None:
                    high_stmt = high_stmt.where(PositionSnapshot.ts > latest_flat_ts)
                high_raw = s.scalar(high_stmt)
                if high_raw is not None and Decimal(str(high_raw)) > 0:
                    high_water_prices[symbol] = Decimal(str(high_raw))

            risk_ticks = list(
                s.scalars(
                    select(TickLog)
                    .where(
                        TickLog.run_id == run_id,
                        TickLog.risk_rejected > 0,
                    )
                    .order_by(TickLog.ts.desc())
                    .limit(1000)
                ).all()
            )

        for pos in self._session.account.positions:
            if pos.quantity > 0 and pos.market_price > 0:
                high_water_prices[pos.symbol] = max(
                    high_water_prices.get(pos.symbol, Decimal("0")),
                    pos.market_price,
                )

        circuit_rule, circuit_detail = self._latest_account_risk(risk_ticks)
        peak_equity = max(
            Decimal(str(peak_raw or 0)),
            self._session.account.total_assets,
        )
        self.risk.restore_runtime_state(
            peak_equity=peak_equity,
            open_equity=(
                Decimal(str(first_today.total_assets)) if first_today is not None else None
            ),
            today=today,
            orders_today=len(today_orders),
            high_water_prices=high_water_prices,
            circuit_rule=circuit_rule,
            circuit_detail=circuit_detail,
        )
        self._today_traded = {
            order.symbol
            for order in today_orders
            if order.status in {
                OrderStatus.PENDING,
                OrderStatus.SUBMITTED,
                OrderStatus.PARTIAL,
                OrderStatus.FILLED,
            }
        }
        self._today_date = today

    @staticmethod
    def _market_day_utc_bounds(day: date) -> tuple[datetime, datetime]:
        start_local = datetime.combine(day, time.min, tzinfo=MARKET_TZ)
        end_local = start_local + timedelta(days=1)
        return (
            start_local.astimezone(timezone.utc).replace(tzinfo=None),
            end_local.astimezone(timezone.utc).replace(tzinfo=None),
        )

    @staticmethod
    def _latest_account_risk(ticks: list[TickLog]) -> tuple[str | None, str | None]:
        prefix = "account_risk["
        for tick in ticks:
            for error in tick.errors_json or []:
                message = str(error)
                if not message.startswith(prefix):
                    continue
                marker_end = message.find("]: ", len(prefix))
                if marker_end < 0:
                    continue
                return message[len(prefix):marker_end], message[marker_end + 3:]
        return None, None

    def _execute_position_risk_actions(
        self,
        *,
        ts: datetime,
        quotes: dict[str, Quote],
        report: TickReport,
        per_symbol: dict[str, dict],
    ) -> set[str]:
        """把持仓风控建议转成经过 OMS 的只减仓订单。"""
        if self._session is None:
            return set()
        actions = self.risk.check_in_trade(self._session.account.positions).actions
        action_symbols = {str(action["symbol"]) for action in actions}
        if not action_symbols:
            return set()

        if self._limit_orders is not None:
            cancelled = self._limit_orders.cancel_open_orders(
                run=self._session,
                symbols=action_symbols,
                reason="position risk exit superseded open limit order",
            )
            for order in cancelled:
                per_symbol[order.symbol]["cancelled_limit_orders"] = (
                    per_symbol[order.symbol].get("cancelled_limit_orders", 0) + 1
                )

        for action in actions:
            symbol = str(action["symbol"])
            action_type = str(action["type"])
            position = self._session.account.positions.get(symbol)
            quantity = int(position.available)
            status = per_symbol[symbol]
            status["skip_reason"] = f"risk_exit:{action_type}"
            status["risk_action"] = {
                "type": action_type,
                "quantity": quantity,
                "reason": str(action["reason"]),
            }

            if quantity <= 0:
                reason = f"{symbol} 风险退出被 T+1 锁定，可卖数量为 0"
                report.risk_rejected += 1
                report.errors.append(f"risk_exit[{symbol}]: {reason}")
                status["risk_action"]["status"] = "t1_locked"
                continue

            quote = quotes.get(symbol)
            signal = Signal(
                symbol=symbol,
                action="SELL",
                quantity=quantity,
                confidence=1.0,
                reason=str(action["reason"]),
                metadata={
                    "reference_price": quote.price if quote is not None else None,
                    "reference_ts": ts.isoformat(),
                    "risk_exit": True,
                    "reduce_only": True,
                    "order_salt": f"risk-{ts.minute}",
                },
            )
            result = self._submit(signal, ts, quote=quote)
            status["risk_action"]["status"] = result.kind
            if result.reason:
                status["risk_action"]["result_reason"] = result.reason

            if result.kind == "placed":
                report.orders_placed += 1
                self._today_traded.add(symbol)
                if position.quantity <= 0:
                    self.risk.forget_position(symbol)
            elif result.kind == "risk":
                report.risk_rejected += 1
                self._record_signal_issue(
                    report,
                    status,
                    signal,
                    result,
                    issue_key="risk_exit_rejections",
                )
            else:
                self._record_signal_issue(
                    report,
                    status,
                    signal,
                    result,
                    issue_key="risk_exit_skips",
                )
        return action_symbols

    def _per_symbol_status(
        self,
        symbols: list[str],
        quotes: dict[str, Quote],
        *,
        now: datetime | None = None,
    ) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for sym in symbols:
            quote = quotes.get(sym)
            out[sym] = {
                "symbol": sym,
                "price": float(quote.price) if quote is not None else None,
                "source": quote.source if quote is not None else None,
                "tradeable": bool(quote and quote.is_tradeable),
                "realtime_tradeable": bool(
                    quote and self._is_realtime_quote(quote, now=now)
                ),
                "age_seconds": quote.age_seconds(now) if quote is not None else None,
                "strategy_executed": False,
                "skip_reason": None if quote is not None else "no_quote",
            }
        return out

    def _write_tick_log(
        self,
        report: TickReport,
        *,
        symbols: list[str],
        quotes: dict[str, Quote],
        per_symbol: dict[str, dict],
    ) -> None:
        if self._session is None:
            return
        try:
            with session_scope() as s:
                s.add(
                    TickLog(
                        run_id=self._session.run_id,
                        strategy_id=self.strategy.id,
                        ts=report.ts,
                        quotes_count=report.quotes_count,
                        tradeable_quotes=sum(
                            1 for q in quotes.values()
                            if self._is_realtime_quote(q, now=report.ts)
                        ),
                        fallback_quotes=sum(1 for q in quotes.values() if q.is_cache_fallback),
                        signals_generated=report.signals_generated,
                        strategy_skipped=report.strategy_skipped,
                        orders_placed=report.orders_placed,
                        risk_rejected=report.risk_rejected,
                        limit_orders_submitted=report.limit_orders_submitted,
                        limit_orders_matched=report.limit_orders_matched,
                        symbols_json=list(symbols),
                        per_symbol_json=[per_symbol[sym] for sym in symbols if sym in per_symbol],
                        errors_json=list(report.errors),
                    )
                )
        except Exception as e:
            log.warning("tick log write failed: {}", e)

    def _run_strategy_with_intraday_price(
        self, sym: str, quote: Quote, ts: datetime
    ) -> list[Signal]:
        """构造策略上下文：历史日线末尾追加"今日还在变的"虚拟 K 线。"""
        df = self.loader.get_daily_bars(
            sym,
            start=(ts.date() - timedelta(days=self.history_lookback_days * 2)).isoformat(),
            end=ts.date().isoformat(),
        )
        # 追加今日（如最后一行已是今天就替换）
        today_row = pd.DataFrame([{
            "date": pd.Timestamp(ts.date()),
            "open": quote.open,
            "high": quote.high,
            "low": quote.low,
            "close": quote.price,
            "volume": quote.volume,
            "amount": quote.amount,
            "symbol": sym,
            "adjust": "qfq",
        }])
        if not df.empty and pd.Timestamp(ts.date()) in df["date"].values:
            df = df[df["date"] != pd.Timestamp(ts.date())]
        df = pd.concat([df, today_row], ignore_index=True)

        ctx = StrategyContext(ts=ts, symbol=sym, history=df, account=self._session.account)
        signals = self.strategy.on_bar(ctx)
        for sig in signals:
            sig.metadata.setdefault("reference_price", quote.price)
            sig.metadata.setdefault("reference_ts", ts.isoformat())
        return signals

    def _decision_due(self, sym: str, ts: datetime) -> bool:
        if self.decision_interval_seconds <= 0:
            return True
        last = self._last_decision_at.get(sym)
        if last is None:
            return True
        return (ts - last).total_seconds() >= self.decision_interval_seconds

    @staticmethod
    def _observed_signal_payload(
        sig: Signal,
        *,
        quote: Quote,
        ts: datetime,
    ) -> dict:
        raw_order_type = str(
            sig.metadata.get("order_type") or OrderType.MARKET.value
        ).upper()
        return {
            "symbol": sig.symbol,
            "action": sig.action,
            "quantity": int(sig.quantity),
            "target_pct": LiveRunner._optional_float(sig.target_pct),
            "confidence": float(sig.confidence),
            "reason": sig.reason,
            "reference_price": float(quote.price),
            "reference_ts": ts.isoformat(),
            "order_type": raw_order_type,
            "limit_price": LiveRunner._optional_float(
                sig.metadata.get("limit_price")
            ),
        }

    @staticmethod
    def _optional_float(value) -> float | None:
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _submit(self, sig: Signal, ts: datetime, *, quote: Quote | None = None) -> SubmitResult:
        if self.observe_only:
            return SubmitResult("skipped", "observe_only")
        if sig.action not in {"BUY", "SELL"}:
            return SubmitResult("skipped", f"unsupported_action:{sig.action}")
        side = OrderSide(sig.action)
        decision_id = sig.metadata.get("decision_id")
        if not isinstance(decision_id, int):
            decision_id = None
        try:
            order_type = self._order_type(sig)
            if order_type == OrderType.LIMIT:
                if self._limit_orders is None or self._session is None:
                    raise RuntimeError("limit order manager not initialized")
                limit_price = self._limit_price(sig)
                if limit_price is None:
                    raise ValueError("LIMIT signal missing limit_price")
                time_in_force = str(sig.metadata.get("time_in_force", "DAY")).upper()
                if time_in_force != "DAY":
                    return SubmitResult("skipped", f"unsupported_time_in_force:{time_in_force}")
                match_price = (
                    Decimal(str(quote.price))
                    if quote is not None and self._is_realtime_quote(quote, now=ts)
                    else None
                )
                if match_price is not None and self._is_marketable_limit(
                    side=side,
                    limit_price=limit_price,
                    price=match_price,
                ):
                    deviation_reason = self._price_deviation_reject_reason(sig, quote)
                    if deviation_reason is not None:
                        log.warning(
                            "LIMIT ORDER SKIPPED | {} {} {} @ {} | {}",
                            sig.action, sig.quantity, sig.symbol, limit_price, deviation_reason,
                        )
                        return SubmitResult("risk", deviation_reason)
                order = self._limit_orders.submit_limit_order(
                    run=self._session,
                    symbol=sig.symbol,
                    side=side,
                    quantity=sig.quantity,
                    limit_price=limit_price,
                    decision_id=decision_id,
                    ts=ts,
                    match_price=match_price,
                )
                log.info("LIMIT ORDER SUBMITTED | {} {} {} @ {} | reason={}",
                         sig.action, sig.quantity, sig.symbol, limit_price, sig.reason[:80])
                if order.status == OrderStatus.FILLED:
                    return SubmitResult("limit_filled")
                if order.status == OrderStatus.REJECTED:
                    return SubmitResult("risk", order.reject_reason or "final risk rejected")
                return SubmitResult("limit")

            reject_reason = (
                "missing_quote"
                if quote is None
                else self._realtime_reject_reason(quote, now=ts)
            )
            if reject_reason is not None:
                log.warning(
                    "MARKET ORDER SKIPPED | {} {} {} | quote rejected: {}",
                    sig.action, sig.quantity, sig.symbol, reject_reason,
                )
                return SubmitResult("skipped", f"quote_rejected:{reject_reason}")
            deviation_reason = self._price_deviation_reject_reason(sig, quote)
            if deviation_reason is not None:
                log.warning(
                    "MARKET ORDER SKIPPED | {} {} {} | {}",
                    sig.action, sig.quantity, sig.symbol, deviation_reason,
                )
                return SubmitResult("risk", deviation_reason)

            order = self._oms.place_order(
                symbol=sig.symbol,
                side=side,
                quantity=sig.quantity,
                order_type=OrderType.MARKET,
                decision_id=decision_id,
                ts=ts,
                salt=str(sig.metadata.get("order_salt") or ts.minute),
                risk_context={
                    "reduce_only": bool(sig.metadata.get("reduce_only")),
                },
            )
            if order.status == OrderStatus.REJECTED:
                return SubmitResult("risk", order.reject_reason or "broker rejected")
            log.info("ORDER PLACED | {} {} {} | reason={}",
                     sig.action, sig.quantity, sig.symbol, sig.reason[:80])
            return SubmitResult("placed")
        except RiskRejected as e:
            log.warning("ORDER REJECTED | {} {} {} | {}",
                        sig.action, sig.quantity, sig.symbol, e.detail)
            return SubmitResult("risk", e.detail)
        except Exception as e:
            log.exception("OMS error: {}", e)
            return SubmitResult("error", str(e))

    def _realtime_reject_reason(self, quote: Quote, *, now: datetime | None = None) -> str | None:
        return quote.realtime_reject_reason(
            max_age_seconds=self.max_quote_age_seconds,
            now=now,
            require_trading_session=self.enforce_trading_session,
        )

    def _is_realtime_quote(self, quote: Quote, *, now: datetime | None = None) -> bool:
        return self._realtime_reject_reason(quote, now=now) is None

    def _record_signal_issue(
        self,
        report: TickReport,
        symbol_status: dict,
        sig: Signal,
        result: SubmitResult,
        *,
        issue_key: str,
    ) -> None:
        if not result.reason:
            return
        issue = {
            "kind": result.kind,
            "action": sig.action,
            "quantity": sig.quantity,
            "reason": result.reason,
        }
        symbol_status.setdefault(issue_key, []).append(issue)
        report.errors.append(f"{result.kind}[{sig.symbol} {sig.action} x{sig.quantity}]: {result.reason}")
        self._mark_decision_blocked(sig, result)

    def _mark_decision_blocked(self, sig: Signal, result: SubmitResult) -> None:
        decision_id = sig.metadata.get("decision_id")
        if not isinstance(decision_id, int) or not result.reason:
            return
        try:
            with session_scope() as s:
                decision = s.get(AgentDecision, decision_id)
                if decision is None:
                    return
                decision.risk_passed = False
                decision.risk_reject_reason = result.reason[:5000]
                trace = dict(decision.trace_json or {})
                trace["execution"] = {
                    "status": result.kind,
                    "reason": result.reason,
                    "signal": {
                        "action": sig.action,
                        "quantity": sig.quantity,
                        "target_pct": sig.target_pct,
                    },
                }
                decision.trace_json = trace
        except Exception as e:
            log.warning("mark decision blocked failed | decision_id={} | {}", decision_id, e)

    def _order_type(self, sig: Signal) -> OrderType:
        raw = str(sig.metadata.get("order_type") or OrderType.MARKET.value).upper()
        try:
            return OrderType(raw)
        except ValueError:
            return OrderType.MARKET

    def _limit_price(self, sig: Signal):
        order_type = self._order_type(sig)
        if order_type != OrderType.LIMIT:
            return None
        raw = sig.metadata.get("limit_price")
        if raw is None:
            return None
        return Decimal(str(raw))

    @staticmethod
    def _is_marketable_limit(*, side: OrderSide, limit_price: Decimal, price: Decimal) -> bool:
        if side == OrderSide.BUY:
            return price <= limit_price
        return price >= limit_price

    @staticmethod
    def _price_deviation_bps(*, reference_price: Decimal, quote_price: Decimal) -> Decimal:
        return abs((quote_price / reference_price) - Decimal("1")) * Decimal("10000")

    def _price_deviation_reject_reason(self, sig: Signal, quote: Quote | None) -> str | None:
        if quote is None:
            return None
        raw = sig.metadata.get("reference_price")
        if raw is None:
            return None
        reference = Decimal(str(raw))
        if reference <= 0:
            return f"reference_price invalid: {raw}"
        actual = Decimal(str(quote.price))
        deviation = self._price_deviation_bps(reference_price=reference, quote_price=actual)
        limit = Decimal(str(self.max_price_deviation_bps))
        if deviation <= limit:
            return None
        return (
            f"price_deviation {float(deviation):.1f}bp exceeds "
            f"{self.max_price_deviation_bps}bp "
            f"(reference={float(reference):.3f}, quote={float(actual):.3f})"
        )

    def _risk_adapter(self, ctx: dict) -> tuple[bool, str | None]:
        d = self.risk.check_pre_trade(
            symbol=ctx["symbol"],
            side=ctx["side"],
            quantity=int(ctx["quantity"]),
            price=(
                float(ctx.get("execution_price") or 0)
                or float(ctx.get("limit_price") or 0)
                or float(self.broker.last_prices.get(ctx["symbol"], 1) or 1)
            ),
            account=self._session.account,
            record_order=(
                not bool(ctx.get("final_check"))
                and not bool(ctx.get("reduce_only"))
            ),
            reduce_only=bool(ctx.get("reduce_only")),
        )
        return d.passed, d.detail
