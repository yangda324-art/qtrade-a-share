"""Date-level turnover concentration signals; no future index or return labels."""

from __future__ import annotations

import numpy as np

ARMS = ("full", "original", "expansion", "without_largest")


def downside(returns: np.ndarray) -> float:
    """Root of the sum of squared negative daily returns; not annualized."""
    if returns.shape != (5,) or not np.isfinite(returns).all():
        raise ValueError("Expected five daily changes")
    return float(np.linalg.norm(np.minimum(returns, 0.0)))


def concentration(amount: np.ndarray) -> dict:
    if (
        amount.ndim != 2
        or amount.shape[0] != 25
        or amount.shape[1] < 2
        or not np.isfinite(amount).all()
        or (amount <= 0).any()
    ):
        raise ValueError("Need 25 matched days of positive turnover")
    total = amount.sum(axis=1)
    shares = amount / total[:, None]
    hhi = (shares**2).sum(axis=1)
    base, recent = hhi[:-5].mean(), hhi[-5:].mean()
    return dict(
        n=amount.shape[1],
        base=float(base),
        recent=float(recent),
        signal=float(np.log(recent / base)),
        activity=float(np.log(total[-5:].mean() / total[:-5].mean())),
    )


def formation(
    days: list[str], tape: dict, market: dict, names: list[str], original: set[str]
) -> dict:
    if (
        len(days) != 25
        or sorted(set(days)) != days
        or days[-1] >= "2023"
        or len(set(names)) != len(names)
    ):
        raise ValueError("Unexpected calendar or universe")
    active = []
    for code in sorted(names):
        bars = [tape[d].get(code) for d in days]
        if any(
            not b
            or b["vendor_trade_status"] != "1"
            or b["observed_activity_blocked"]
            or not b["amount"]
            or b["amount"] <= 0
            for b in bars
        ):
            continue
        if any(
            (b["vendor_code"], b["session_date"], b["adjustflag"]) != (code, d, "3")
            for d, b in zip(days, bars, strict=True)
        ):
            raise ValueError("Bar identity mismatch")
        active.append(code)
    matrix = np.array([[tape[d][c]["amount"] for c in active] for d in days], dtype=float)
    group = np.array([c in original for c in active], dtype=bool)
    if len(active) < 160 or min(group.sum(), (~group).sum()) < 75:
        raise ValueError("Insufficient common coverage")
    # Make the exclusion as of t, then apply it to both parts of the lookback.
    largest = int(np.argmax(matrix[-5:].sum(axis=0)))
    arms = dict(
        full=concentration(matrix),
        original=concentration(matrix[:, group]),
        expansion=concentration(matrix[:, ~group]),
        without_largest=concentration(np.delete(matrix, largest, axis=1)),
    )
    close = np.array([market[d] for d in days[-21:]], dtype=float)
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("Invalid benchmark")
    changes = close[1:] / close[:-1] - 1
    return dict(
        day=days[-1],
        start=days[0],
        excluded=sorted(set(names) - set(active)),
        largest=active[largest],
        arms=arms,
        ret5=float(close[-1] / close[-6] - 1),
        down5=downside(changes[-5:]),
        vol20=float(changes.std(ddof=1)),
    )
