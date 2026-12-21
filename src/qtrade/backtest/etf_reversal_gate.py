"""Training diagnostic: separate a shared mark from subsequent price changes."""

from __future__ import annotations

from statistics import fmean

import numpy as np

from qtrade.backtest.etf_momentum_stats import blocks
from qtrade.backtest.etf_opening_edge import _ratios, _summary
from qtrade.backtest.etf_peer_momentum import theme_scores
from qtrade.data.research_etf_flow import FlowBar
from qtrade.data.research_etf_minutes import BAR_ENDS
from qtrade.strategies.etf_intraday_momentum import change_bp
from qtrade.strategies.etf_peer_momentum import PEERS, opening_move, select

LABELS = ("shared", "disjoint", "vwap", "delayed")


def outcomes(mark: FlowBar, first: FlowBar, second: FlowBar) -> dict:
    bars = (mark, first, second)
    if tuple(b.end.time() for b in bars) != BAR_ENDS[5:8] or len({b.end.date() for b in bars}) != 1:
        raise ValueError("Expected one session at 10:00, 10:05 and 10:10")
    if any(b.volume <= 0 for b in bars):
        raise ValueError("Missing trades in price diagnostic")
    p, o, c = mark.close, first.open, first.close
    v1, v2 = first.vwap, second.vwap
    return {
        "shared": change_bp(p, c),
        "disjoint": change_bp(o, c),
        "vwap": change_bp(v1, v2) if v1 is not None and v2 is not None else None,
        "delayed": change_bp(c, second.close),
        "equal_price": p == o,
        "boundary": change_bp(p, o),
        # Preserve the original denominator for the additive attribution only.
        "within": float(10000 * (c - o) / p),
    }


def observation(theme: str, day: str, bars: dict[str, tuple[FlowBar, ...]]) -> dict:
    if set(bars) != set(PEERS[theme]) or any(
        len(b) != 8 or b[0].end.date().isoformat() != day for b in bars.values()
    ):
        raise ValueError("Missing or misdated morning bars")
    moves = {s: opening_move(b[:6]) for s, b in bars.items()}
    picks = select(moves)
    labels = {s: outcomes(*b[5:8]) for s, b in bars.items()}
    return {"theme": theme, "day": day, "moves": moves, **picks, "labels": labels}


def confirmed(primary: dict) -> bool:
    ic = primary["ic"]
    return (
        ic["ci95"] is not None
        and ic["ci95"][1] < 0
        and all(
            primary[k]["value"] is not None and primary[k]["value"] > 0
            for k in ("weak_minus_strong", "weak_minus_mean")
        )
    )


def _leg(row: dict, field: str) -> float:
    if row["skip"]:
        return np.nan
    labels = row["labels"]
    return fmean(labels[s][field] for s in row["laggards"]) - fmean(
        labels[s][field] for s in row["leaders"]
    )


def study(rows: list[dict], days: tuple[str, ...]) -> dict:
    draws = blocks(len(days))
    by_label = {key: {} for key in LABELS}
    legs = {"boundary": [], "within": []}
    for theme, symbols in PEERS.items():
        group = [row for row in rows if row["theme"] == theme]
        if tuple(r["day"] for r in group) != days:
            raise ValueError("Unpaired study dates")
        for key, themes in by_label.items():
            panel = [{**r, "gross_bp": {s: r["labels"][s][key] for s in symbols}} for r in group]
            scores, _ = theme_scores(panel, symbols)
            themes[theme] = {
                "ic": scores["ic"],
                "weak_minus_strong": -scores["spread"],
                "weak_minus_mean": scores["laggards"] - scores["peer_mean"],
            }
        for key in legs:
            legs[key].append([_leg(r, key) for r in group])

    def summary(values: np.ndarray, valid: np.ndarray) -> dict:
        return _summary(_ratios(np.where(valid, values, 0), valid.astype(float), draws))

    def pool(key: str, field: str) -> np.ndarray:
        return np.mean([t[field] for t in by_label[key].values()], axis=0)

    matched = np.isfinite(pool("shared", "ic")) & np.isfinite(pool("disjoint", "ic"))
    results = {}
    for key, themes in by_label.items():
        valid = matched & np.isfinite(pool(key, "ic"))
        results[key] = {
            "days": int(valid.sum()),
            "paired": {field: summary(pool(key, field), valid) for field in themes["health"]},
            "themes": {
                name: {field: summary(values, valid) for field, values in metrics.items()}
                for name, metrics in themes.items()
            },
        }
    split = {k: np.mean(v, axis=0) for k, v in legs.items()}
    if not np.allclose(
        (split["boundary"] + split["within"])[matched],
        pool("shared", "weak_minus_strong")[matched],
        atol=1e-9,
        rtol=0,
    ):
        raise ValueError("Boundary and within-bar spreads do not reconcile")
    paired_days = {d for d, keep in zip(days, matched, strict=True) if keep}
    quotes = [v for r in rows if r["day"] in paired_days for v in r["labels"].values()]
    return {
        "confirmed": confirmed(results["disjoint"]["paired"]),
        "results": results,
        "ic_change": summary(pool("disjoint", "ic") - pool("shared", "ic"), matched),
        "spread_legs": {k: summary(v, matched) for k, v in split.items()},
        "equal_price": sum(v["equal_price"] for v in quotes),
        "matched_etf_days": len(quotes),
        "sessions": len(days),
        "skipped_ties": sum(r["skip"] == "cutoff_tie" for r in rows),
    }
