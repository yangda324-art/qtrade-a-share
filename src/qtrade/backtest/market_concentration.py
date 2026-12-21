"""Time-series risk diagnostics. A date, not a security, is the unit of observation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.strategies.research_market_concentration import ARMS, downside


def windows(days: list[str]) -> dict[str, list[str]]:
    if days != sorted(set(days)) or days[-1] != "2022-12-30":
        raise ValueError("Unexpected development calendar")
    result = {}
    for year in ("2021", "2022"):
        dates = [d for d in days if d.startswith(year)]
        for i in range(0, len(dates) - 6, 5):
            result[dates[i]] = dates[i + 1 : i + 7]
    if len(result) != 96 or sum(t.startswith("2021") for t in result) != 48:
        raise ValueError("Expected 48 non-overlapping windows per year")
    return result


def risk_label(closes: np.ndarray) -> dict:
    if closes.shape != (6,) or not np.isfinite(closes).all() or (closes <= 0).any():
        raise ValueError("Invalid six-close risk window")
    r = closes[1:] / closes[:-1] - 1
    return dict(
        risk=downside(r),
        drawdown=float(np.max(1 - closes / np.maximum.accumulate(closes))),
        change=float(closes[-1] / closes[0] - 1),
    )


def sufficient(signals: dict) -> bool:
    for year in ("2021", "2022"):
        x = np.array(
            [v["arms"]["full"]["signal"] for t, v in signals.items() if t.startswith(year)]
        )
        if len(x) != 48 or min((x > 0).sum(), (x < 0).sum()) < 12:
            return False
    return len(signals) == 96


def matrix(records: dict, arm: str) -> np.ndarray:
    rows = []
    for date, obs in sorted(records.items()):
        a = obs["arms"][arm]
        rows.append(
            [
                a["signal"],
                obs["risk"],
                obs["ret5"],
                obs["down5"],
                obs["vol20"],
                a["activity"],
                a["base"],
                a["n"],
                int(date[:4]),
            ]
        )
    return np.asarray(rows, dtype=float)


def correlations(data: np.ndarray) -> tuple[float, float]:
    """Fit both rank projections together. Full-period ranks are diagnostic only."""
    if data.ndim != 2 or data.shape[1] != 9 or not np.isfinite(data).all():
        raise ValueError("Incomplete date or controls")
    ranked = pd.DataFrame(data[:, :-1]).rank().to_numpy()
    target = ranked[:, :2]
    controls = ranked[:, 2:]
    # A constant variable carries no information in a resampled subset.
    controls = controls[:, np.ptp(controls, axis=0) > 0]
    design = np.column_stack((np.ones(len(data)), controls))
    if np.ptp(data[:, -1]) > 0:
        design = np.column_stack((design, data[:, -1] == 2022))
    beta, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    resid = target - design @ beta
    if rank != design.shape[1] or len(data) < rank + 5 or (resid.std(axis=0) < 1e-10).any():
        raise ValueError("Unidentified partial ranks")
    return float(np.corrcoef(target.T)[0, 1]), float(np.corrcoef(resid.T)[0, 1])


def _difference(x: np.ndarray, y: np.ndarray) -> float:
    if not (x > 0).any() or not (x < 0).any():
        raise ValueError("Missing concentration or diffusion dates")
    return float(y[x > 0].mean() - y[x < 0].mean())


def block_indices(draws: int = 5000) -> np.ndarray:
    starts = np.random.default_rng(20261217).integers(0, 48, size=(draws, 2, 12))
    local = (starts[..., None] + np.arange(4)) % 48
    local[:, 1] += 48
    return local.reshape(draws, 96)


def interval(data: np.ndarray) -> dict:
    if not np.array_equal(data[:, -1], np.repeat([2021, 2022], 48)):
        raise ValueError("Bootstrap requires consecutive yearly blocks")
    values = []
    for idx in block_indices():
        sample = data[idx]
        values.append([correlations(sample)[1], _difference(sample[:, 0], sample[:, 1])])
    ci = np.quantile(values, [0.025, 0.975], axis=0)
    return dict(partial=ci[:, 0].tolist(), gap=ci[:, 1].tolist())


def stats(data: np.ndarray) -> dict:
    raw, partial = correlations(data)
    x, y = data[:, :2].T
    return dict(
        dates=len(data),
        raw=raw,
        partial=partial,
        concentrated=int((x > 0).sum()),
        dispersed=int((x < 0).sum()),
        high=float(y[x > 0].mean()),
        low=float(y[x < 0].mean()),
        gap=_difference(x, y),
    )


def gates(overall: dict, annual: dict, ci: dict) -> dict:
    return dict(
        minimum=overall["partial"] >= 0.10,
        interval=ci["partial"][0] > 0,
        yearly_direction=all(s["partial"] > 0 for s in annual.values()),
        yearly_gap=all(s["gap"] > 0 for s in annual.values()),
    )


def evaluate(records: dict) -> dict:
    if not sufficient(records):
        raise ValueError("Insufficient coverage")
    data = matrix(records, "full")
    overall = stats(data)
    annual = {str(yr): stats(data[data[:, -1] == yr]) for yr in (2021, 2022)}
    ci = interval(data)
    checks = gates(overall, annual, ci)
    aux = {}
    for k in ("drawdown", "change"):
        y = np.array([records[t][k] for t in sorted(records)])
        aux[k] = dict(high=float(y[data[:, 0] > 0].mean()), low=float(y[data[:, 0] < 0].mean()))
    leave = [correlations(np.delete(data, i, axis=0))[1] for i in range(len(data))]
    return dict(
        passed=all(checks.values()),
        checks=checks,
        overall=overall,
        annual=annual,
        ci95=ci,
        auxiliary=aux,
        leave_one_out=[min(leave), max(leave)],
        sensitivity={k: stats(matrix(records, k)) for k in ARMS if k != "full"},
    )
