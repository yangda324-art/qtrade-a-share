"""Date-level, size-controlled screening with a locked development/replication split."""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from qtrade.strategies.research_broker_factors import FACTORS
from qtrade.strategies.research_factor_library import GUOJIN

LIMIT = 5


def family(name: str) -> str:
    if name in GUOJIN or name in FACTORS or name.startswith("K"):
        return name
    return name.rstrip("0123456789")


def alias(name: str) -> str | None:
    if name == "Price_Chg20D":
        return "ROC20"
    stem = family(name)
    if stem in {"SUMD", "SUMN", "VSUMD", "VSUMN"}:
        return stem[:-1] + "P" + name[len(stem) :]
    return None


def _unit(x: np.ndarray) -> np.ndarray:
    x = x - x.mean()
    norm = np.linalg.norm(x)
    if norm < 1e-10:
        raise ValueError("Constant ranks")
    return x / norm


def observations(x: pd.DataFrame, future: pd.Series, caps: dict) -> dict:
    """Count only valid names, with identical rank universes for both sides of each IC."""
    if (
        not x.index.equals(future.index)
        or not x.index.is_unique
        or not x.index.is_monotonic_increasing
        or not np.isfinite(future.values).all()
        or not x.columns.is_unique
    ):
        raise ValueError("Misaligned future return")
    totals = np.array([float(caps[c]["total"]) for c in x.index])
    if not np.isfinite(totals).all() or (totals <= 0).any():
        raise ValueError("Invalid market value")
    raw = x.to_numpy(dtype=float)
    valid = np.isfinite(raw)
    ranks = x.where(valid).rank().to_numpy()
    values = future.to_numpy()
    cache, info = {}, {}
    for i, name in enumerate(x):
        mask = valid[:, i]
        n = int(mask.sum())
        if n < max(20, 0.95 * len(x)) or len(np.unique(raw[mask, i])) < 5:
            info[name] = dict(n=n, invalid="coverage_or_ties")
            continue
        key = mask.tobytes()
        y = values[mask]
        if key not in cache:
            z = _unit(pd.Series(totals[mask]).rank().to_numpy())
            r = _unit(pd.Series(y).rank().to_numpy())
            cache[key] = z, r, _unit(r - z * (z @ r))
        z, r, yr = cache[key]
        q = _unit(ranks[mask, i])
        residual = q - z * (q @ z)
        if np.linalg.norm(residual) < 1e-10:
            info[name] = dict(n=n, invalid="size_collinear")
            continue
        row = dict(n=n, ic=float(q @ r), partial=float(_unit(residual) @ yr))
        # The same code-order tie rule applies to both possible training directions.
        for direction in (1, -1):
            order = np.argsort(-direction * raw[mask, i], kind="stable")
            groups = [float(y[g].mean()) for g in np.array_split(order, 5)][::-1]
            row[str(direction)] = dict(
                groups=groups,
                spread=groups[-1] - groups[0],
                lift=float(y[order[:20]].mean() - y.mean()),
            )
        info[name] = row
    return info


def summarize(rows: list[dict], direction: int | None = None) -> dict:
    if len(rows) != 11 or direction not in (None, 1, -1):
        raise ValueError("Expected 11 periods and a valid direction")
    count = min(r["n"] for r in rows)
    if any("invalid" in r for r in rows):
        return dict(
            min_n=count, passed=False, invalid=next(r["invalid"] for r in rows if "invalid" in r)
        )
    raw = np.array([r["ic"] for r in rows])
    sign = direction if direction is not None else (1 if raw.mean() >= 0 else -1)
    ic = raw * sign
    partial = np.array([r["partial"] for r in rows]) * sign
    sd = float(ic.std(ddof=1))
    ordered = [r[str(sign)] for r in rows]
    spread = float(np.mean([r["spread"] for r in ordered]))
    lift = float(np.mean([r["lift"] for r in ordered]))
    good = int((ic > 0).sum())
    return dict(
        direction=sign,
        min_n=count,
        ic=float(ic.mean()),
        partial=float(partial.mean()),
        icir=float(ic.mean() / sd) if sd else 0.0,
        positive=good,
        spread=spread,
        lift=lift,
        groups=np.mean([r["groups"] for r in ordered], axis=0).tolist(),
        passed=bool(
            ic.mean() >= 0.03 and partial.mean() >= 0.02 and good >= 7 and min(spread, lift) > 0
        ),
    )


def block_probabilities(panel: np.ndarray, *, simultaneous: bool) -> np.ndarray:
    """11 dates x factors. The null flips adjacent dates together across all columns."""
    if panel.ndim != 2 or len(panel) != 11 or not panel.shape[1] or not np.isfinite(panel).all():
        raise ValueError("Invalid sign-flip panel")
    blocks = np.add.reduceat(panel, np.arange(0, len(panel), 2), axis=0)
    null = np.array(list(product((-1, 1), repeat=len(blocks)))) @ blocks
    observed = blocks.sum(axis=0)
    if simultaneous:
        null = np.abs(null).max(axis=1, keepdims=True)
        observed = np.abs(observed)
    return (null >= observed - 1e-12).mean(axis=0)


def holm(p: dict[str, float]) -> dict[str, float]:
    adjusted = {}
    bound = 0.0
    for i, k in enumerate(sorted(p, key=p.get)):
        bound = max(bound, min(1.0, p[k] * (len(p) - i)))
        adjusted[k] = bound
    return adjusted


def _validate_dates(panel: dict, year: str) -> None:
    if len(panel) != 11 or not all(t[:4] == year for t in panel):
        raise ValueError("Screening stages may not mix years")


def discover(frames: dict, stats: dict) -> tuple[dict, dict]:
    _validate_dates(frames, "2021")
    if set(frames) != set(stats):
        raise ValueError("Missing training date")
    dates = sorted(stats)
    summary = {}
    candidates = []
    for name in frames[dates[0]]:
        reference = name in FACTORS
        row = summarize([stats[t][name] for t in dates], 1 if reference else None)
        row["source"] = "reference" if reference else "Guojin" if name in GUOJIN else "Alpha158"
        summary[name] = row
        if reference:
            row["status"] = "reference"
        elif alias(name):
            row["status"] = "alias:" + alias(name)
        elif "invalid" in row:
            row["status"] = "invalid"
        else:
            candidates.append(name)
            row["status"] = "training_failed"
    if not candidates:
        return summary, {}
    panel = np.array([[stats[t][k]["partial"] for k in candidates] for t in dates])
    for k, p in zip(candidates, block_probabilities(panel, simultaneous=True), strict=True):
        summary[k]["max_p"] = float(p)
    keys = sorted(
        (k for k in candidates if summary[k]["passed"]), key=lambda k: (-summary[k]["icir"], k)
    )
    chosen = {}
    if not keys:
        return summary, chosen
    corr = sum(frames[t][keys].corr(method="spearman").abs() for t in dates) / len(dates)
    for name in keys:
        row = summary[name]
        match = next(
            (k for k in chosen if family(k) == family(name) or corr.at[k, name] >= 0.8), None
        )
        if match:
            row["status"] = "similar:" + match
        elif len(chosen) >= LIMIT:
            row["status"] = "quota"
        else:
            chosen[name] = row["direction"]
            row["status"] = "selected"
    return summary, chosen


def replicate(chosen: dict, stats: dict) -> dict:
    _validate_dates(stats, "2022")
    if len(chosen) > LIMIT or any(set(row) != set(chosen) for row in stats.values()):
        raise ValueError("Unlocked validation list")
    summary = {}
    probs = {}
    for name, sign in chosen.items():
        rows = [stats[t][name] for t in sorted(stats)]
        if sign not in (-1, 1):
            raise ValueError("No direction locked")
        summary[name] = summarize(rows, sign)
        p = 1.0
        if "invalid" not in summary[name]:
            panel = np.array([[sign * r["partial"]] for r in rows])
            p = float(block_probabilities(panel, simultaneous=False)[0])
        probs[name] = p
    for k, p in holm(probs).items():
        summary[k].update(p=probs[k], holm=p, supported=p <= 0.10)
    return summary
