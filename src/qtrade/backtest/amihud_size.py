"""Point-in-time size attribution on frozen signal-date universes, not a trading strategy."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.backtest.amihud_attribution import controls, residual
from qtrade.backtest.swing_study import interval


def within_groups(cap: np.ndarray, score: np.ndarray, y: np.ndarray) -> float:
    # Sort ties by stock code, independently of the outcome.
    gaps = []
    for ix in np.array_split(np.argsort(cap, kind="stable"), 5):
        ix = np.sort(ix)
        best = ix[np.argsort(-score[ix], kind="stable")[:2]]
        gaps.append(y[best].mean() - y[ix].mean())
    return float(np.mean(gaps))


def compare(frame: pd.DataFrame) -> dict:
    frame = frame.sort_index()
    if not frame.index.is_unique or len(frame) < 30 or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Invalid size panel")
    r = frame.rank()
    s = r["amihud"].to_numpy()
    y = r["label"].to_numpy()
    raw = frame["label"].to_numpy()
    out = {}
    groups = {}
    for label in ("amihud", "low_amount", "small_total", "small_float"):
        groups[label] = (r[label].to_numpy(), y)
    for name, keys in {
        "net_total": ["small_total"],
        "net_float": ["small_float"],
        "net_both": ["small_total", "small_float"],
        "net_both_amount": ["small_total", "small_float", "low_amount"],
    }.items():
        x = r[keys].to_numpy()
        groups[name] = (residual(x, s), residual(x, y))
    for name, (score, target) in groups.items():
        if min(score.std(), target.std()) < 1e-9:
            raise ValueError(f"Unidentified {name}")
        top = np.argsort(-score, kind="stable")[:10]
        out[name] = dict(
            ic=float(np.corrcoef(score, target)[0, 1]),
            lift=float(raw[top].mean() - raw.mean()),
            top=frame.index[top].tolist(),
        )
    return {
        "n": len(frame),
        "stats": out,
        "diagnostics": {
            "within_total": within_groups(-r["small_total"].to_numpy(), s, raw),
            "within_float": within_groups(-r["small_float"].to_numpy(), s, raw),
            "corr_small_total": float(r["amihud"].corr(r["small_total"])),
            "corr_small_float": float(r["amihud"].corr(r["small_float"])),
            "corr_caps": float(r["small_total"].corr(r["small_float"])),
        },
    }


def study(panel: dict, daily: dict, sizes: dict, archive: dict) -> dict:
    indices = {c: {x["session_date"]: i for i, x in enumerate(rows)} for c, rows in daily.items()}
    periods = []
    for (d, item), old in zip(sorted(panel.items()), archive["periods"], strict=True):
        if old["date"] != d or len(item["labels"]) != item["eligible"]:
            raise ValueError("Membership mismatch")
        obs = {}
        for c, label in item["labels"].items():
            a = sizes[c][d]
            if a["status"] != "ok" or a["notice"] >= d or a["effective"] > d:
                raise ValueError(f"Missing or premature size: {d} {c}")
            end = indices[c][d] + 1
            obs[c] = dict(
                amihud=item["scores"]["illiquidity"][c],
                label=label,
                low_amount=controls(daily[c][end - 60 : end])["low_amount"],
                small_total=-float(a["total"]),
                small_float=-float(a["float"]),
            )
        result = compare(pd.DataFrame.from_dict(obs, orient="index"))
        for name in ("amihud", "low_amount"):
            for key in ("ic", "lift"):
                if abs(result["stats"][name][key] - old["stats"][name][key]) > 1e-10:
                    raise ValueError("Archived control mismatch")
        periods.append({"date": d, **result})
    return {
        "periods": periods,
        "count": sum(p["n"] for p in periods),
        "summary": {
            name: {k: interval([p["stats"][name][k] for p in periods], 3) for k in ("ic", "lift")}
            for name in periods[0]["stats"]
        },
        "diagnostics": {
            k: interval([p["diagnostics"][k] for p in periods], 3)
            for k in periods[0]["diagnostics"]
        },
    }
