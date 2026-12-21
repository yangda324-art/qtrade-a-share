"""Date-blocked sign forecasts, with opening prints kept out of the primary target."""

from decimal import Decimal
from math import log

import numpy as np

from qtrade.backtest.etf_momentum_stats import _interval, blocks
from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI, EtfBar
from qtrade.strategies.etf_gap_reversal import reversal


def _bp(start: Decimal, end: Decimal) -> float:
    if not start.is_finite() or not end.is_finite() or min(start, end) <= 0:
        raise ValueError("Invalid return prices")
    return 10000 * log(float(end / start))


def observation(previous: EtfBar, morning: tuple[EtfBar, ...]) -> dict:
    """The caller supplies consecutive sessions from the audited exchange calendar."""
    if len(morning) != 6:
        raise ValueError("Expected six opening bars")
    first, second, *_, last = morning
    if (
        previous.end.date() >= first.end.date()
        or previous.end.time() != BAR_ENDS[-1]
        or any(b.end.tzinfo != SHANGHAI for b in (previous, *morning))
        or any(b.end.date() != first.end.date() for b in morning)
        or tuple(b.end.time() for b in morning) != BAR_ENDS[:6]
    ):
        raise ValueError("Unexpected gap study clock")
    return {
        "signal": reversal(previous.close, first.open),
        "gap_bp": _bp(previous.close, first.open),
        "first_bp": _bp(first.open, first.close),
        "jump_bp": _bp(first.close, second.open),
        "remaining_bp": _bp(second.open, last.close),
        "full_bp": _bp(first.open, last.close),
    }


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)


def _score(signal: np.ndarray, y: np.ndarray, weights: np.ndarray) -> dict:
    # Weights are date counts. Keep every ETF together without a draws x days x ETFs cube.
    low, high = signal > 0, signal < 0
    up, down = (y > 0) & (signal != 0), (y < 0) & (signal != 0)
    correct_up, correct_down = low & up, high & down
    tpr = _ratio(weights @ correct_up, weights @ up)
    tnr = _ratio(weights @ correct_down, weights @ down)
    ba = (tpr + tnr) / 2
    # Do not drop funds with missing classes in bootstrap samples.
    macro = ba.mean(axis=1)
    days = len(y)
    leave_one_out = macro[-days:]
    draws = macro[1:-days]

    def group(mask: np.ndarray) -> np.ndarray:
        return _ratio(weights @ (mask * y).sum(axis=1), weights @ mask.sum(axis=1))

    low_return, high_return = group(low), group(high)
    spread = low_return - high_return
    n = int(up.sum() + down.sum())
    wins = int(correct_up.sum() + correct_down.sum())
    return {
        "ba": _interval(macro[0], draws),
        "ba_by_etf": [float(v) if np.isfinite(v) else None for v in ba[0]],
        "etfs_above_half": int((ba[0] > 0.5).sum()),
        "loo_range": [float(leave_one_out.min()), float(leave_one_out.max())]
        if np.isfinite(leave_one_out).all()
        else None,
        "counts_up_flat_down": {
            name: [int((mask & (np.sign(y) == k)).sum()) for k in (1, 0, -1)]
            for name, mask in (("low", low), ("high", high), ("flat", signal == 0))
        },
        "trials": n,
        "correct": wins,
        "hit_rate": wins / n if n else None,
        "low_bp": _interval(low_return[0], low_return[1:-days]),
        "high_bp": _interval(high_return[0], high_return[1:-days]),
        "spread_bp": _interval(spread[0], spread[1:-days]),
    }


def evaluate(panel: list[list[dict]], stage: str) -> dict:
    """Score chronological rows, one observation per ETF in fixed inventory order."""
    if stage not in ("train", "validation", "review") or len(panel) < 2:
        raise ValueError("Invalid scoring window")

    def column(key: str) -> np.ndarray:
        values = np.array([[row[key] for row in day] for day in panel], dtype=float)
        if not values.size or not np.isfinite(values).all():
            raise ValueError("Invalid directional panel")
        return values

    signal = column("signal")
    if not np.array_equal(signal, -np.sign(column("gap_bp"))):
        raise ValueError("Direction disagrees with gap")
    days = len(panel)
    draws = blocks(days)
    weights = np.zeros((1 + len(draws) + days, days))
    weights[0] = 1
    np.add.at(weights, (np.arange(1, len(draws) + 1)[:, None], draws), 1)
    weights[-days:] = 1 - np.eye(days)
    result = {
        key: _score(signal, column(key), weights) for key in ("remaining_bp", "first_bp", "full_bp")
    }
    main = result["remaining_bp"]
    ba = main["ba"]
    bound = ba["value"] if stage == "validation" else (ba["ci95"] or [None])[0]
    passed = (
        ba["value"] is not None
        and bound is not None
        and bound > 0.5
        and main["low_bp"]["value"] is not None
        and main["low_bp"]["value"] > 0
        and main["spread_bp"]["value"] is not None
        and main["spread_bp"]["value"] > 0
    )
    return {"passed": passed, "days": days, "observations": signal.size, **result}
