"""Cross-sectional diagnostics only. No estimates of unobserved shares or size."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.backtest.swing_study import interval


def controls(rows: list[dict]) -> dict:
    if len(rows) != 60 or any(r["observed_activity_blocked"] for r in rows):
        raise ValueError("Missing eligible 60-session history")
    values = np.array([(r["open"], r["close"], r["amount"]) for r in rows], dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Invalid daily inputs")
    o, c, amount = values.T
    day = np.log(c / o)
    return {
        "low_amount": -amount.mean(),
        "low_price": -c[-1],
        "vol": day.std(ddof=1),
        "trend": day[-20:].sum(),
    }


def residual(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    z = np.column_stack([np.ones(len(x)), x])
    return y - z @ np.linalg.lstsq(z, y, rcond=None)[0]


def cross_section(frame: pd.DataFrame) -> dict:
    frame = frame.sort_index()
    if not frame.index.is_unique or len(frame) < 30 or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Incomplete cross section")
    ranks = frame.rank()
    outcome = ranks["label"].to_numpy()
    signal = ranks["illiquidity"].to_numpy()
    amount = ranks["low_amount"].to_numpy()
    boards = pd.get_dummies(frame.index.str[:5], drop_first=True, dtype=float)
    factors = ranks[["low_amount", "low_price", "vol", "trend", "low_max"]].to_numpy()
    x = np.column_stack([factors, boards.to_numpy()])
    pairs = {
        "amihud": (signal, outcome),
        "low_amount": (amount, outcome),
        "net_amount": (residual(amount, signal), residual(amount, outcome)),
        "net_all": (residual(x, signal), residual(x, outcome)),
    }
    output = {}
    original = set(np.argsort(-signal, kind="stable")[:10])
    returns = frame["label"].to_numpy()
    for name, (score, y) in pairs.items():
        if min(score.std(), y.std()) < 1e-9:
            raise ValueError("Unidentified residual correlation")
        pos = np.argsort(-score, kind="stable")[:10]
        output[name] = {
            "ic": float(np.corrcoef(score, y)[0, 1]),
            "top": float(returns[pos].mean()),
            "lift": float(returns[pos].mean() - returns.mean()),
            "overlap": len(original.intersection(pos)),
        }
    return {
        "stats": output,
        "rank_correlations": {
            k: float(ranks["illiquidity"].corr(ranks[k]))
            for k in ("low_amount", "low_price", "vol", "trend", "low_max")
        },
    }


def analyze(panel: dict, daily: dict[str, list[dict]]) -> dict:
    indices = {c: {r["session_date"]: i for i, r in enumerate(seq)} for c, seq in daily.items()}
    periods = []
    for d, item in sorted(panel.items()):
        obs = {}
        for c, y in item["labels"].items():
            end = indices[c][d] + 1
            obs[c] = controls(daily[c][end - 60 : end]) | {
                "label": y,
                "low_max": item["scores"]["low_max"][c],
                "illiquidity": item["scores"]["illiquidity"][c],
            }
        if len(obs) != item["eligible"]:
            raise ValueError("Membership changed")
        periods.append({"date": d, **cross_section(pd.DataFrame.from_dict(obs, orient="index"))})
    return {
        "periods": periods,
        "summary": {
            name: {
                k: interval([p["stats"][name][k] for p in periods], 3)
                for k in ("ic", "lift", "top", "overlap")
            }
            for name in periods[0]["stats"]
        },
        "rank_correlations": {
            k: interval([p["rank_correlations"][k] for p in periods], 3)
            for k in periods[0]["rank_correlations"]
        },
    }
