"""One fixed 10:00 ranking, seven pre-scheduled exits. Historical only."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, time
from decimal import Decimal

from qtrade.backtest.etf_bos import INITIAL_CASH
from qtrade.backtest.etf_intraday_momentum import exit_reserve, replay_day
from qtrade.data.research_etf_flow import FlowBar
from qtrade.data.research_etf_minutes import BAR_ENDS
from qtrade.execution.etf_participation import Band
from qtrade.strategies.etf_intraday_momentum import LOOKBACK, change_bp

BUY = BAR_ENDS.index(time(10, 5))


@dataclass(frozen=True)
class Horizon:
    key: str
    price_end: str
    sale_end: str

    @property
    def sell(self) -> int:
        return BAR_ENDS.index(time.fromisoformat(self.sale_end))

    @property
    def mark(self) -> int:
        return BAR_ENDS.index(time.fromisoformat(self.price_end))


HORIZONS = (
    Horizon("m05", "10:05", "10:10"),
    Horizon("m15", "10:15", "10:20"),
    Horizon("m30", "10:30", "10:35"),
    Horizon("m60", "11:00", "11:05"),
    Horizon("noon", "11:30", "11:30"),
    Horizon("restart", "13:05", "13:05"),
    Horizon("late", "14:55", "14:55"),
)


def reserve(history: list[tuple[FlowBar, ...]], horizon: Horizon, today: date) -> int:
    dates = [s[0].end.date() for s in history]
    if len(dates) != LOOKBACK or dates != sorted(set(dates)) or dates[-1] >= today:
        raise ValueError("Expected 20 strictly earlier sessions")
    i = horizon.sell
    return exit_reserve([s[i].volume + s[i + 1].volume for s in history])


def outcomes(
    bars: tuple[FlowBar, ...], band: Band, ceiling: int, horizon: Horizon, *, training: bool
) -> dict:
    """Outcome labels only; a close-to-close gain is not a fill."""
    ledger = replay_day(
        bars, band, INITIAL_CASH, ceiling, active=True, buy_index=BUY, sell_index=horizon.sell
    )
    gross = None
    if ledger.trades:
        (trade,) = ledger.trades
        gross = float(10000 * trade["gross"] / trade["entry"]["notional"])
    end = bars[horizon.mark].close
    result = {"gross_bp": gross, "price_bp": change_bp(bars[BUY - 1].close, end)}
    if training:
        i = HORIZONS.index(horizon)
        last = HORIZONS[i - 1].mark if i else BUY - 1
        result["increment_bp"] = change_bp(bars[last].close, end)
    return result


def choose_training(results: dict) -> dict:
    """Rank by realized net per notional. Prefer the earlier horizon on ties."""
    if set(results) != {h.key for h in HORIZONS}:
        raise ValueError("All seven training results required")
    scores = {}
    for h in HORIZONS:
        result = results[h.key]
        if result["stage"] != "train" or result["horizon"] != h.key:
            raise ValueError("Selection requires training results only")
        account = result["accounts"]["leaders"]
        amount = Decimal(account["buy_notional"])
        if amount > 0:
            scores[h.key] = Decimal(account["net"]) * 10000 / amount
    if not scores:
        raise ValueError("No eligible training trades")
    winner = max(scores, key=scores.__getitem__)
    return {"selected": winner, "train_net_bp": scores, "positive_train": scores[winner] > 0}


def schedules(stage: str, selected: str | None) -> tuple[Horizon, ...]:
    if stage == "train" and selected is None:
        return HORIZONS
    if stage in ("validation", "review"):
        for h in HORIZONS:
            if h.key == selected:
                return (h,)
    raise ValueError("Invalid stage or missing frozen training horizon")
