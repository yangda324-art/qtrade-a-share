"""Calendar-only runoff policy for the fixed 10-session historical portfolios."""

from __future__ import annotations

from qtrade.backtest.swing_study import replay

RETRY_SESSIONS = 5


def reserve_exit(days: list[str], schedule: dict[str, list[str]]) -> dict[str, list[str]]:
    """Drop whole intervals until the next-open liquidation has five retry dates."""
    if not days or sorted(set(days)) != days or not schedule:
        raise ValueError("Invalid exchange calendar or empty schedule")
    dates = sorted(schedule)
    indices = [days.index(d) for d in dates]
    if (
        schedule[dates[-1]]
        or not all(schedule[d] for d in dates[:-1])
        or any(j - i != 10 for i, j in zip(indices[:-1], indices[1:], strict=True))
    ):
        raise ValueError("Expected 10-session targets and one final exit")
    # A signal at i cannot execute until i+1. Retries start at i+2.
    usable = [d for d, i in zip(dates, indices, strict=True) if i + 1 + RETRY_SESSIONS < len(days)]
    if len(usable) < 2:
        raise ValueError("Insufficient dates for a full interval and runoff")
    return {d: list(schedule[d]) for d in usable[:-1]} | {usable[-1]: []}


def replay_reserved(
    tape: dict,
    events: list[dict],
    endings: dict,
    calendar: list[str],
    start: str,
    end: str,
    schedule: dict,
    *,
    cost_multiplier: int = 1,
    staggered_entry: bool = False,
) -> tuple[dict, dict]:
    """Opt-in wrapper: never extend settlement past the registered cutoff."""
    dates = calendar[calendar.index(start) : calendar.index(end) + 1]
    plan = reserve_exit(dates, schedule)
    result, ledger = replay(
        tape,
        events,
        endings,
        calendar,
        start,
        end,
        plan,
        cost_multiplier=cost_multiplier,
        staggered_entry=staggered_entry,
    )
    ledger["runoff"] = {
        "exit_signal": max(plan),
        "retry_dates": dates[dates.index(max(plan)) + 2 :],
        "removed_intervals": len(schedule) - len(plan),
    }
    return result, ledger
