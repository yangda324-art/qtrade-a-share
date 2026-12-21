"""Fixed opening-gap direction at 09:35; historical research only."""

from decimal import Decimal


def reversal(previous_close: Decimal, today_open: Decimal) -> int:
    """Predict +1 on a down gap, -1 on an up gap and abstain on a flat open."""
    if any(not p.is_finite() or p <= 0 for p in (previous_close, today_open)):
        raise ValueError("Invalid gap prices")
    return int(today_open < previous_close) - int(today_open > previous_close)
