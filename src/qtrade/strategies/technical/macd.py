"""MACD 策略：DIF 上穿 DEA 买入，下穿卖出。

参数（默认）：
- fast=12, slow=26, signal=9
- DIF = EMA(close, fast) - EMA(close, slow)
- DEA = EMA(DIF, signal)
- 金叉 = DIF 上穿 DEA；死叉 = DIF 下穿 DEA
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

import pandas as pd

from qtrade.core.logging import get_logger
from qtrade.strategies.base import Signal, Strategy, StrategyContext
from qtrade.strategies.sizing import buffered_target_shares

log = get_logger(__name__)


@dataclass
class _MACDState:
    history_length: int
    last_bar: tuple[object, float]
    ema_fast: float
    ema_slow: float
    dea: float
    previous: float
    current: float


class MACDStrategy(Strategy):
    id = "macd_v1"

    def __init__(self, *, params: dict | None = None, universe: list[str] | None = None) -> None:
        super().__init__(params=params, universe=universe)
        self.fast = int(self.params.get("fast", 12))
        self.slow = int(self.params.get("slow", 26))
        self.signal = int(self.params.get("signal", 9))
        self.position_pct = float(self.params.get("position_pct", 0.3))
        self._states: dict[str, _MACDState] = {}
        if self.fast >= self.slow:
            raise ValueError("MACD fast 必须小于 slow")

    def on_start(self) -> None:
        self._states.clear()

    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        df = ctx.history
        # 至少要 slow + signal 才能算稳定的 DEA
        if len(df) < self.slow + self.signal + 2:
            return []

        close = df["close"]
        prev, curr = self._cross_values(ctx.symbol, df)
        pos = ctx.account.positions.get(ctx.symbol)

        if prev <= 0 and curr > 0 and pos.quantity == 0:
            price = Decimal(str(close.iloc[-1]))
            shares = buffered_target_shares(
                total_assets=ctx.account.total_assets,
                signal_price=price,
                target_pct=self.position_pct,
                symbol=ctx.symbol,
            )
            if shares >= 100:
                return [Signal(
                    symbol=ctx.symbol, action="BUY", quantity=shares,
                    confidence=0.6,
                    reason=f"MACD 金叉：DIF({curr:.4f}) 上穿 DEA",
                )]
        elif prev >= 0 and curr < 0 and pos.available > 0:
            return [Signal(
                symbol=ctx.symbol, action="SELL", quantity=pos.available,
                confidence=0.6,
                reason=f"MACD 死叉：DIF({curr:.4f}) 下穿 DEA",
            )]
        return []

    def _cross_values(self, symbol: str, df: pd.DataFrame) -> tuple[float, float]:
        state = self._states.get(symbol)
        latest_bar = self._bar_signature(df, -1)

        if state is not None:
            if state.history_length == len(df) and state.last_bar == latest_bar:
                return state.previous, state.current

            sequential_length = len(df) in {state.history_length, state.history_length + 1}
            if sequential_length and len(df) >= 2 and self._bar_signature(df, -2) == state.last_bar:
                return self._append_bar(symbol, df, state, latest_bar)

        return self._rebuild_state(symbol, df, latest_bar)

    def _append_bar(
        self,
        symbol: str,
        df: pd.DataFrame,
        state: _MACDState,
        latest_bar: tuple[object, float],
    ) -> tuple[float, float]:
        price = latest_bar[1]
        fast_alpha = 2.0 / (self.fast + 1.0)
        slow_alpha = 2.0 / (self.slow + 1.0)
        signal_alpha = 2.0 / (self.signal + 1.0)
        ema_fast = fast_alpha * price + (1.0 - fast_alpha) * state.ema_fast
        ema_slow = slow_alpha * price + (1.0 - slow_alpha) * state.ema_slow
        dif = ema_fast - ema_slow
        dea = signal_alpha * dif + (1.0 - signal_alpha) * state.dea
        previous = state.current
        current = dif - dea
        self._states[symbol] = _MACDState(
            history_length=len(df),
            last_bar=latest_bar,
            ema_fast=ema_fast,
            ema_slow=ema_slow,
            dea=dea,
            previous=previous,
            current=current,
        )
        return previous, current

    def _rebuild_state(
        self,
        symbol: str,
        df: pd.DataFrame,
        latest_bar: tuple[object, float],
    ) -> tuple[float, float]:
        close = df["close"].astype(float)
        ema_fast = close.ewm(span=self.fast, adjust=False).mean()
        ema_slow = close.ewm(span=self.slow, adjust=False).mean()
        dif = ema_fast - ema_slow
        dea = dif.ewm(span=self.signal, adjust=False).mean()
        oscillator = dif - dea
        previous = float(oscillator.iloc[-2])
        current = float(oscillator.iloc[-1])
        self._states[symbol] = _MACDState(
            history_length=len(df),
            last_bar=latest_bar,
            ema_fast=float(ema_fast.iloc[-1]),
            ema_slow=float(ema_slow.iloc[-1]),
            dea=float(dea.iloc[-1]),
            previous=previous,
            current=current,
        )
        return previous, current

    @staticmethod
    def _bar_signature(df: pd.DataFrame, offset: int) -> tuple[object, float]:
        marker = df["date"].iloc[offset] if "date" in df.columns else df.index[offset]
        return marker, float(df["close"].iloc[offset])
