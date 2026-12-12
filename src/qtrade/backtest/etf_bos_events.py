"""Fixed-horizon BOS prediction study. Events are not simultaneous portfolio orders."""

from __future__ import annotations

from collections import Counter, deque
from statistics import fmean

import numpy as np

from qtrade.backtest.etf_bos import ENTRY_CUTOFF, INITIAL_CASH, TIME_EXIT
from qtrade.backtest.monthly_selection import rank_ic
from qtrade.data.research_etf_flow import FlowBar
from qtrade.execution.etf_participation import Band, buy_intent, settle
from qtrade.strategies.etf_bos_features import LOOKBACK, Observation

HORIZON = 6
BLOCK = 5
REPEATS = 1000
SEED = 20261211
THRESHOLDS = {"rvol": 1.0, "breakout_atr": 0.5, "close_location": 0.75}


def _net_label(
    signal: FlowBar, entry: FlowBar, exit_bar: FlowBar, band: Band | None
) -> tuple[float | None, str]:
    if band is None:
        return None, "missing_band"
    requested = buy_intent(signal, INITIAL_CASH)
    if not requested:
        return None, "no_buy_lot"
    buy, state = settle(entry, "buy", requested, band, budget=INITIAL_CASH)
    if not buy:
        return None, "buy_" + state
    sell, sale = settle(exit_bar, "sell", buy.quantity, band)
    if not sell or sale != "full":
        return None, "sell_" + sale
    return float((sell.credit / buy.debit - 1) * 10000), state


class EventStudy:
    """One instrument. Controls are strictly earlier realized, same-slot non-BOS labels."""

    def __init__(self) -> None:
        self.history: deque[dict[int, tuple[float, bool | None]]] = deque(maxlen=LOOKBACK)
        self.last_day = None

    def session(
        self,
        symbol: str,
        bars: tuple[FlowBar, ...],
        features: tuple[Observation, ...],
        band: Band | None,
        skipped: Counter,
    ) -> list[dict]:
        day = bars[0].end.date()
        if (self.last_day and self.last_day >= day) or any(b.end.date() != day for b in bars):
            raise ValueError("Control history must precede event day")
        self.last_day = day
        controls = {}
        events = []
        for i, (bar, obs) in enumerate(zip(bars, features, strict=True)):
            j = i + 1 + HORIZON
            reason = None
            if bar.end.time() >= ENTRY_CUTOFF:
                reason = "cutoff"
            elif i + 1 >= len(bars) or bars[i + 1].start != bar.end:
                reason = "no_contiguous_entry"
            elif j >= len(bars) or bars[j].start.time() > TIME_EXIT:
                reason = "horizon_after_time_exit"
            elif bars[i + 1].vwap is None or bars[j].vwap is None:
                reason = "unreliable_vwap"
            if reason:
                if obs.signal:
                    skipped[reason] += 1
                continue
            entry, exit_bar = bars[i + 1], bars[j]
            gross = float((exit_bar.vwap / entry.vwap - 1) * 10000)
            elevated = obs.rvol > 1 if obs.rvol is not None else None
            if not obs.signal:
                controls[i] = (gross, elevated)
                continue
            if len(self.history) != LOOKBACK or obs.rvol is None:
                skipped["warmup_or_missing_rvol"] += 1
                continue
            base = [h[i] for h in self.history if i in h]
            similar = [v for v, flag in base if flag == elevated]
            net, execution = _net_label(bar, entry, exit_bar, band)
            events.append(
                {
                    "symbol": symbol,
                    "day": day.isoformat(),
                    "signal": bar.end,
                    "entry_end": entry.end,
                    "exit_end": exit_bar.end,
                    "rvol": float(obs.rvol),
                    "breakout_atr": float(obs.breakout_atr)
                    if obs.breakout_atr is not None
                    else None,
                    "close_location": float(obs.close_location)
                    if obs.close_location is not None
                    else None,
                    "gross_bp": gross,
                    "net_bp": net,
                    "execution": execution,
                    "controls": len(base),
                    "volume_controls": len(similar),
                    "excess_bp": gross - fmean(v for v, _ in base) if base else None,
                    "volume_excess_bp": gross - fmean(similar) if similar else None,
                }
            )
        self.history.append(controls)
        return events


def _group(rows: list[dict]) -> dict:
    gross = [r["gross_bp"] for r in rows]
    net = [r["net_bp"] for r in rows if r["net_bp"] is not None]
    matched = [r["excess_bp"] for r in rows if r["excess_bp"] is not None]
    return {
        "n": len(rows),
        "days": len({r["day"] for r in rows}),
        "etfs": len({r["symbol"] for r in rows}),
        "gross_bp": fmean(gross) if gross else None,
        "up_fraction": fmean(v > 0 for v in gross) if gross else None,
        "net_n": len(net),
        "net_bp": fmean(net) if net else None,
        "matched_n": len(matched),
        "excess_bp": fmean(matched) if matched else None,
    }


def _blocks(days: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, days, size=(REPEATS, (days + BLOCK - 1) // BLOCK))
    return ((starts[:, :, None] + np.arange(BLOCK)) % days).reshape(REPEATS, -1)[:, :days]


def _contrast(
    high: list[dict],
    low: list[dict] | None,
    field: str,
    indices: dict[str, int],
    blocks: np.ndarray,
) -> dict:
    """Resample whole trading dates in five-day blocks, keeping all ETFs together."""
    point = 0.0
    boot = np.zeros(REPEATS)
    counts = []
    for sign, subset in [(1, high), (-1, low)]:
        if subset is None:
            continue
        totals, counts_by_day = np.zeros(len(indices)), np.zeros(len(indices))
        for row in subset:
            if row[field] is not None:
                ix = indices[row["day"]]
                totals[ix] += row[field]
                counts_by_day[ix] += 1
        count = counts_by_day.sum()
        counts.append(int(count))
        if not count:
            return {"bp": None, "ci95": None, "n": counts}
        point += sign * totals.sum() / count
        n = counts_by_day[blocks].sum(axis=1)
        boot += sign * np.divide(
            totals[blocks].sum(axis=1), n, out=np.full(REPEATS, np.nan), where=n > 0
        )
    valid = boot[np.isfinite(boot)]
    interval = np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) >= 0.95 * REPEATS else None
    return {"bp": float(point), "ci95": interval, "n": counts}


def summarize(events: list[dict], days: tuple[str, ...]) -> dict:
    indices = {d: i for i, d in enumerate(days)}
    blocks = _blocks(len(days))
    result = {
        "bos": _group(events),
        "bos_minus_non_bos": _contrast(events, None, "excess_bp", indices, blocks),
        "execution": dict(Counter(r["execution"] for r in events)),
        "factors": {},
    }
    for name, threshold in THRESHOLDS.items():
        sample = [r for r in events if r[name] is not None]
        high = [r for r in sample if r[name] > threshold]
        low = [r for r in sample if r[name] <= threshold]
        factor = {
            "high": _group(high),
            "low": _group(low),
            "missing": len(events) - len(sample),
            "pooled_spearman": rank_ic([r[name] for r in sample], [r["gross_bp"] for r in sample]),
            "high_minus_low": _contrast(high, low, "gross_bp", indices, blocks),
            "matched_high_minus_low": _contrast(high, low, "excess_bp", indices, blocks),
        }
        if name == "rvol":
            factor["volume_matched_interaction"] = _contrast(
                high, low, "volume_excess_bp", indices, blocks
            )
        result["factors"][name] = factor
    return result
