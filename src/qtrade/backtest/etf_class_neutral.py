"""Evaluate frozen ETF forecasts using only within-class comparisons."""

from __future__ import annotations

import numpy as np

from qtrade.backtest.etf_clock import _rank
from qtrade.backtest.etf_momentum_stats import blocks
from qtrade.backtest.etf_opening_edge import _ratios, _summary
from qtrade.strategies.etf_peer_momentum import PEERS
from qtrade.strategies.etf_residual import SIGNALS

SCORES = ("fixed_s", "m1_ridge", "m2_ridge")
CLASSES = {"cross_border_equity": 28, "commodity": 3, "bond_control": 4}


def _unit_ranks(values: np.ndarray) -> np.ndarray:
    ranks = _rank(values) - (values.shape[-1] + 1) / 2
    norm = np.linalg.norm(ranks, axis=-1, keepdims=True)
    return np.divide(ranks, norm, out=np.zeros_like(ranks), where=norm > 0)


def _basket(score: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Mean return of the lowest fifth (rounded up), sharing any cutoff tie."""
    k = (score.shape[-1] + 4) // 5
    start = _rank(score, "min") - 1
    count = _rank(score, "max") - start
    weight = np.clip((k - start) / count, 0, 1) / k
    return (weight * y).sum(axis=-1)


def group_samples(
    scores: dict[str, np.ndarray], y: np.ndarray, draws: np.ndarray
) -> tuple[dict, dict]:
    """Return the point and paired draws for one class, before class weighting."""
    varies = {"target": np.ptp(y, axis=-1) > 0}
    varies.update({k: np.ptp(v, axis=-1) > 0 for k, v in scores.items()})
    valid = np.logical_and.reduce(list(varies.values()))
    coverage = {
        "size": y.shape[-1],
        "tail": (y.shape[-1] + 4) // 5,
        "valid": int(valid.sum()),
        "total": valid.size,
        "constant": {k: int((~v).sum()) for k, v in varies.items()},
    }
    target = _unit_ranks(y)

    def average(x: np.ndarray) -> np.ndarray:
        daily = x.mean(axis=1)
        return np.r_[daily.mean(), daily[draws].mean(axis=1)]

    samples = {}
    for name, score in scores.items():
        rho = (_unit_ranks(score) * target).sum(axis=-1)
        top, bottom = _basket(-score, y), _basket(score, y)
        samples[name] = {
            "ic": _ratios((rho * valid).sum(axis=1), valid.sum(axis=1), draws),
            "top_bp": average(top),
            "bottom_bp": average(bottom),
            "spread_bp": average(top - bottom),
            "excess_bp": average(top - y.mean(axis=-1)),
        }
    return coverage, samples


def _combine(samples: dict, weights: dict[str, int]) -> dict:
    # Each group has already been normalized by its own valid count in each draw.
    return {
        model: {
            stat: sum(w * samples[g][model][stat] for g, w in weights.items())
            / sum(weights.values())
            for stat in samples[next(iter(weights))][model]
        }
        for model in SCORES
    }


def _report(samples: dict) -> dict:
    result = {
        name: {stat: _summary(values) for stat, values in row.items()}
        for name, row in samples.items()
    }
    result["m1_minus_s_ic"] = _summary(samples["m1_ridge"]["ic"] - samples["fixed_s"]["ic"])
    return result


def evaluate(
    scores: dict[str, np.ndarray],
    y: np.ndarray,
    symbols: list[str],
    groups: list[str],
    days: list[str],
) -> dict:
    """Within-category Spearman IC and matched-composition tail comparisons."""
    if (
        not days
        or days != sorted(set(days))
        or len(symbols) != len(set(symbols))
        or len(groups) != len(symbols)
        or set(groups) != set(CLASSES)
        or any(groups.count(g) != n for g, n in CLASSES.items())
        or set(scores) != set(SCORES)
        or any(
            x.shape != (len(days), len(SIGNALS), len(symbols)) or not np.isfinite(x).all()
            for x in (y, *scores.values())
        )
    ):
        raise ValueError("Incomplete or misaligned ETF study")
    sections = {"pool": np.ones(len(symbols), dtype=bool)}
    sections.update({g: np.asarray(groups) == g for g in CLASSES})
    for theme, members in PEERS.items():
        mask = np.isin(symbols, members)
        if mask.sum() != len(members) or (mask & ~sections["cross_border_equity"]).any():
            raise ValueError("Frozen peer group does not match the equity cohort")
        sections[theme] = mask

    draws = blocks(len(days))
    coverage, samples = {}, {}
    for name, mask in sections.items():
        subset = {k: v[..., mask] for k, v in scores.items()}
        coverage[name], samples[name] = group_samples(subset, y[..., mask], draws)
    samples["neutral"] = _combine(samples, CLASSES)
    samples["equal_class"] = _combine(samples, dict.fromkeys(CLASSES, 1))
    samples["equal_theme"] = _combine(samples, dict.fromkeys(PEERS, 1))
    results = {name: _report(sample) for name, sample in samples.items()}

    def above_zero(stat: dict) -> bool:
        return stat["ci95"] is not None and stat["ci95"][0] > 0

    def covered(group: str) -> bool:
        return coverage[group]["valid"] >= 0.9 * coverage[group]["total"]

    primary = results["neutral"]
    ranking = all(covered(g) for g in CLASSES) and above_zero(primary["m1_ridge"]["ic"])
    return {
        "first": days[0],
        "last": days[-1],
        "days": len(days),
        "observations": y.size,
        "coverage": coverage,
        "results": results,
        "neutral_minus_pool_ic": _summary(
            samples["neutral"]["m1_ridge"]["ic"] - samples["pool"]["m1_ridge"]["ic"]
        ),
        "evidence": {
            "within_class": ranking,
            "incremental": ranking and above_zero(primary["m1_minus_s_ic"]),
            "positive_spread": above_zero(primary["m1_ridge"]["spread_bp"]),
            "narrow_themes": all(
                covered(g) and (results[g]["m1_ridge"]["ic"]["value"] or 0) > 0 for g in PEERS
            )
            and above_zero(results["equal_theme"]["m1_ridge"]["ic"]),
        },
    }
