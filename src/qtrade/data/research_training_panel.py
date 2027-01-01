"""Historical panel tools. No future eligibility tests, fitting or order submission."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal

import numpy as np
import pandas as pd

from qtrade.data.research_amihud_size import known_size
from qtrade.risk.research_rules import checked_open

CUTOFF = "2024-12-31"
VALIDATION = "2024-01-01"
LOOKBACK, STEP, HORIZON = 240, 5, 20


@dataclass(frozen=True)
class Panel:
    codes: list[str]
    dates: list[str]
    bars: np.ndarray
    equity: dict
    cash: np.ndarray
    multiplier: np.ndarray
    anomalies: np.ndarray
    endings: dict[str, str]


def windows(dates: list[str]) -> pd.DataFrame:
    """One continuous clock, including the four boundary windows reserved for refit."""
    if dates != sorted(set(dates)) or dates[0] < "2021-01-01" or dates[-1] > CUTOFF:
        raise ValueError("Calendar outside development period")
    first = next(i for i, d in enumerate(dates) if d.startswith("2022-"))
    if first < LOOKBACK:
        raise ValueError("Short warmup")
    rows = []
    for k, i in enumerate(range(first, len(dates) - HORIZON - 1, STEP)):
        end = i + HORIZON + 1
        split = (
            "validation"
            if dates[i] >= VALIDATION
            else ("train" if dates[end] < VALIDATION else "bridge")
        )
        rows.append(
            dict(
                signal=dates[i],
                entry=dates[i + 1],
                exit=dates[end],
                split=split,
                cohort=k % (HORIZON // STEP),
                offset=i,
            )
        )

    frame = pd.DataFrame(rows)
    for col, blocks in (
        ("uniqueness", [g for _, g in frame.groupby("split")]),
        ("refit_uniqueness", [frame]),
    ):
        for g in blocks:
            count = np.zeros(len(dates), dtype=int)
            for i in g.offset:
                count[i + 1 : i + 1 + HORIZON] += 1
            frame.loc[g.index, col] = [
                np.mean(1.0 / count[i + 1 : i + 1 + HORIZON]) for i in g.offset
            ]
    for _, g in frame.groupby("cohort"):
        if (g.entry.iloc[1:].to_numpy() < g.exit.iloc[:-1].to_numpy()).any():
            raise ValueError("Overlapping intervals in one cohort")
    return frame


def rolling_folds(clock: pd.DataFrame) -> list[dict]:
    """Quarterly, past-only folds; training outcomes must have matured by the prior close."""
    folds = []
    dev = clock[clock.split == "train"]
    for begin, stop in zip(("01", "04", "07", "10"), ("04", "07", "10", "13"), strict=True):
        start, end = "2023-" + begin, "2023-" + stop
        train = dev[dev.exit < start]
        val = dev[(dev.signal >= start) & (dev.exit < end)]
        if train.empty or val.empty or train.exit.max() >= val.signal.min():
            raise ValueError("Invalid walk-forward split")
        folds.append(
            dict(
                train=train.signal.tolist(),
                validation=val.signal.tolist(),
                purged=dev.loc[(dev.signal < start) & (dev.exit >= start), "signal"].tolist(),
            )
        )
    return folds


def rights(
    codes: list[str], dates: list[str], bars: np.ndarray, events: list[dict]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Entitlement per prior share. Only known, consistent ex-day resets may be linked."""
    shape = bars.shape[:2]
    cash = np.zeros(shape)
    multiplier = np.ones(shape)
    bad = np.zeros(shape, dtype=bool)
    ids, sessions = {c: i for i, c in enumerate(codes)}, {d: j for j, d in enumerate(dates)}
    terms = {}
    for event in events:
        c, ex = event["code"], event["ex_date"]
        if c not in ids or not dates[0] < ex <= dates[-1]:
            continue
        i, j = ids[c], sessions[ex]
        key = (i, j)
        notice, record = event["announcement_date"], event["record_date"]
        if key in terms and terms[key][:2] != (notice, record):
            bad[key] = True
        if not notice or not notice <= record == dates[j - 1]:
            bad[key] = True
        div = Decimal(str(event["cash_per_share_before_tax"]))
        ratio = Decimal(str(event["share_multiplier"]))
        if not div.is_finite() or not ratio.is_finite() or div < 0 or ratio < 1:
            raise ValueError("Invalid entitlement terms")
        _, _, money, shares = terms.get(key, (notice, record, Decimal(0), Decimal(1)))
        terms[key] = (notice, record, money + div, shares + ratio - 1)
    for key, (_, _, money, shares) in terms.items():
        cash[key], multiplier[key] = float(money), float(shares)
    delta = np.abs((bars[:, :-1, 3] - cash[:, 1:]) / multiplier[:, 1:] - bars[:, 1:, 4])
    bad[:, 1:] |= (delta > 0.011 + 1e-10) | ~np.isfinite(delta)
    stats = Counter()
    for i, j in terms:
        status = "unresolved" if bad[i, j] else "checked"
        stats[dates[j][:4] + "_" + status] += 1
    stats["same_day_events"] = len(terms)
    stats["unexplained_resets"] = int(
        ((delta > 0.011 + 1e-10) & (cash[:, 1:] == 0) & (multiplier[:, 1:] == 1)).sum()
    )
    return cash, multiplier, bad, dict(stats)


def candidates(panel: Panel, i: int) -> tuple[list[int], dict, dict]:
    """Filter exclusively on the signal-date prefix. No label/endpoint argument."""
    if i < LOOKBACK:
        raise ValueError("Short history")
    day = panel.dates[i]
    bars = panel.bars[:, i - LOOKBACK : i + 1]
    active = np.isfinite(bars[:, -1, 7])
    flags = {"on_tape": int(active.sum())}
    history = np.isfinite(bars[:, 0, 3]) & (bars[:, 0, 3] > 0)
    history &= (bars[:, 1:, 7] == 1).all(axis=1)
    for name, valid in (
        ("ST_or_unknown", bars[:, -1, 8] == 0),
        ("short_or_halted", history),
        ("unverified_reset", ~panel.anomalies[:, i - LOOKBACK + 1 : i + 1].any(axis=1)),
    ):
        flags[name] = int((active & ~valid).sum())
        active &= valid
    cap, selected = {}, []
    flags["invalid_activity"] = flags["size_missing"] = flags["ended"] = 0
    for k in np.flatnonzero(active):
        c = panel.codes[k]
        if panel.endings.get(c, "9999") <= day:
            flags["ended"] += 1
            continue
        history = bars[k, 1:, :7]
        if not (np.isfinite(history).all() and (history > 0).all()):
            flags["invalid_activity"] += 1
            continue
        shares = known_size(panel.equity[c], day, float(bars[k, -1, 3]))
        if shares["status"] != "ok":
            flags["size_missing"] += 1
            continue
        selected.append(int(k))
        cap[c] = shares
    return selected, cap, flags


def _constraint(code: str, day: str, side: str, bar: np.ndarray) -> str:
    # Diagnostic metadata only. No completed-session volume or close in opening checks.
    if bar[7] != 1 or bar[8] not in (0, 1):
        return "unverified_open"
    row = dict(
        open=bar[0],
        preclose=bar[4],
        vendor_trade_status="1",
        vendor_is_st=str(int(bar[8])),
        observed_activity_blocked=False,
    )
    return checked_open(code, day, side, row)[1] or ""


def labels(panel: Panel, i: int, ids: list[int]) -> pd.DataFrame:
    """Future economic return is never an input to selection or feature normalization."""
    entry, end = i + 1, i + HORIZON + 1
    if end >= len(panel.dates) or panel.dates[end] > CUTOFF:
        raise ValueError("Immature label")
    b = panel.bars[ids, entry : end + 1]
    start, stop = b[:, 0, 0], b[:, -1, 0]
    why = np.full(len(ids), "", dtype=object)
    why[panel.anomalies[ids, entry + 1 : end + 1].any(axis=1)] = "unverified_reset"
    why[(b[:, -1, 7] != 1) | ~np.isfinite(stop) | (stop <= 0)] = "no_exit_open"
    why[(b[:, 0, 7] != 1) | ~np.isfinite(start) | (start <= 0)] = "no_entry_open"
    why[~np.isfinite(b[:, :, 7]).all(axis=1)] = "missing_path"
    codes = [panel.codes[k] for k in ids]
    why[[panel.endings.get(c, "9999") <= panel.dates[end] for c in codes]] = "delisted"
    # Entry-day ex rights belong to the prior holder. Exit-day rights are ours.
    qty = np.ones(len(ids))
    cash = np.zeros(len(ids))
    for j in range(entry + 1, end + 1):
        cash += qty * panel.cash[ids, j]
        qty *= panel.multiplier[ids, j]
    y = np.full(len(ids), np.nan)
    ok = why == ""
    y[ok] = (stop[ok] * qty[ok] + cash[ok]) / start[ok] - 1
    if not np.isfinite(y[ok]).all():
        raise ValueError("Non-finite target")
    return pd.DataFrame(
        dict(
            signal=panel.dates[i],
            code=codes,
            entry=panel.dates[entry],
            exit=panel.dates[end],
            gross_return=y,
            reason=why,
            path_halt=(b[:, :, 7] == 0).any(axis=1),
            has_rights=(qty != 1) | (cash != 0),
            entry_flag=[
                _constraint(c, panel.dates[entry], "buy", row[0])
                for c, row in zip(codes, b, strict=True)
            ],
            exit_flag=[
                _constraint(c, panel.dates[end], "sell", row[-1])
                for c, row in zip(codes, b, strict=True)
            ],
        )
    )
