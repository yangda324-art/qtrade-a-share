"""Ex-post attribution for a fixed historical A-share ledger. No order generation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.data.research_amihud_size import known_size


def groups(codes: list[str], day: str, book: dict, close: np.ndarray) -> np.ndarray:
    """Board x five within-board capitalization buckets, formed at signal close."""
    buckets = np.full(len(codes), -1, dtype=int)
    for i, prefixes in enumerate([("sh.60", "sz.00"), ("sz.30",), ("sh.688",)]):
        ids = [k for k, c in enumerate(codes) if c.startswith(prefixes)]
        if not ids:
            continue
        caps = [known_size(book[codes[k]], day, float(close[k])) for k in ids]
        if any(e["status"] != "ok" for e in caps):
            raise ValueError("Missing point-in-time capitalization")
        ranks = pd.Series([float(e["total"]) for e in caps]).rank(method="average").to_numpy()
        buckets[ids] = i * 5 + ((ranks - 1) * 5 / len(ids)).astype(int)
    if np.any(buckets < 0):
        raise ValueError("Unsupported board")
    return buckets


def relatives(
    previous: np.ndarray,
    opened: np.ndarray,
    reference: np.ndarray,
    split: np.ndarray,
    cash: np.ndarray,
) -> tuple:
    """Include dividends gross at ex-date. Use exchange reference for unitemized resets."""
    inputs = np.stack([previous, opened, reference, split, cash])
    if not (
        np.isfinite(inputs).all()
        and (inputs[:4] > 0).all()
        and (split >= 1).all()
        and (cash >= 0).all()
    ):
        raise ValueError("Invalid marks or terms")
    reset = (abs(previous - reference) > 0.011) & (split == 1) & (cash == 0)
    capital = np.where(reset, opened / reference, opened * split / previous)
    return capital, cash / previous, reset


def weighted(
    values: np.ndarray, gross: np.ndarray, bucket: np.ndarray, positions: pd.DataFrame, lookup: dict
) -> tuple[float, float, float]:
    """Compare the same money invested broadly and within the strategy's style cells."""
    basis = positions.basis.to_numpy()
    pool = float(np.average(gross, weights=values))
    if basis.sum() == 0:
        return pool, pool, 0.0
    weights = np.bincount(bucket, weights=values, minlength=15)
    numerator = np.bincount(bucket, weights=values * gross, minlength=15)
    by_cell = np.divide(numerator, weights, out=np.zeros(15), where=weights > 0)
    # A halted legacy holding absent from the new eligible set has no comparable cell.
    cells = np.array([lookup.get(c, -1) for c in positions.code])
    if np.any((cells >= 0) & (weights[cells] == 0)):
        raise ValueError("Empty comparison cell")
    missing = cells < 0
    mixed = np.where(missing, pool, by_cell[cells])
    return pool, float(np.average(mixed, weights=basis)), float(basis[missing].sum())


def split_pnl(legs: pd.DataFrame, pool: float, matched: float) -> dict:
    """Currency contributions on actual starting notional; add exactly to net P&L."""
    amount = float(legs.basis.sum())
    gross = float(legs.price.sum() + legs.dividend.sum())
    result = dict(
        market=amount * pool,
        style=amount * (matched - pool),
        within=gross - amount * matched,
        fees=float(legs.cost.sum()),
        tax=float(legs.tax.sum()),
    )
    if not np.isclose(sum(result.values()), legs.net.sum(), rtol=0, atol=1e-5):
        raise ValueError("Segment P&L mismatch")
    return result


def compound(night: np.ndarray, day: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Morning opening changes the exposure for the intraday leg only."""
    if (
        weights.shape != (len(night), 2)
        or night.shape != day.shape
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or (weights > 1).any()
    ):
        raise ValueError("Invalid exposure")
    return (1 + night * weights[:, 0]) * (1 + day * weights[:, 1]) - 1


def performance(r: np.ndarray) -> dict:
    if not np.isfinite(r).all() or np.any(r <= -1):
        raise ValueError("Invalid return")
    nav = np.cumprod(np.r_[1.0, 1 + r])
    sd = r.std(ddof=1)
    return dict(
        total=float(nav[-1] - 1),
        drawdown=float(1 - (nav / np.maximum.accumulate(nav)).min()),
        annual_vol=float(sd * np.sqrt(252)),
        sharpe=float(r.mean() * np.sqrt(252) / sd) if sd else None,
    )
