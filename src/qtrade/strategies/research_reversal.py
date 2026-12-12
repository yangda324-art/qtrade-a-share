"""Fixed five-session long-only reversal research signal; no fitting or LLM."""
from __future__ import annotations

import math


def reversal_ranking(history: list[dict[str, dict]], actions: dict[tuple[str, str], dict]) -> list[tuple[str, float]]:
    """Use six consecutive session closes and only already effective actual entitlements."""
    if len(history) != 6:
        return []
    ranked = []
    for code in sorted(history[-1]):
        observations = [h.get(code) for h in history]
        if any(r is None or r["vendor_trade_status"] != "1" or r["observed_activity_blocked"]
               or r["vendor_is_st"] != "0" for r in observations):
            continue
        growth = 1.0
        for previous, current in zip(observations[:-1], observations[1:], strict=True):
            event = actions.get((code, current["session_date"]), {})
            multiplier = float(event.get("share_multiplier", 1))
            cash = float(event.get("cash_per_share_before_tax", 0))
            before, after = float(previous["close"]), float(current["close"])
            if not all(math.isfinite(x) and x > 0 for x in (before, after, multiplier)):
                growth = float("nan")
                break
            growth *= (after * multiplier + cash) / before
        if math.isfinite(growth):
            ranked.append((code, growth - 1))
    return sorted(ranked, key=lambda item: (item[1], item[0]))
