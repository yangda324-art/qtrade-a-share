"""Leave-one-out intraday ETF factor projections, estimated before each open."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qtrade.strategies.etf_intraday_momentum import LOOKBACK

COMPONENTS = 3
HALF_HOURS = 8
# Indices of completed half-hours. No forecast crosses lunch or uses the closing interval.
SIGNALS = (0, 1, 2, 4, 5)
ZERO_BP = 1e-10


@dataclass(frozen=True)
class Projection:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    def common(self, returns: np.ndarray) -> np.ndarray:
        """Apply a frozen mapping to each contemporaneous ETF cross-section, in bp."""
        if (
            returns.ndim != 2
            or returns.shape[1:] != self.mean.shape
            or not np.isfinite(returns).all()
        ):
            raise ValueError("Invalid cross-section")
        return ((returns - self.mean) / self.scale @ self.weights.T) * self.scale


def fit(history: np.ndarray) -> Projection:
    """PCA regression, excluding each target from its own factor universe."""
    if (
        history.ndim != 3
        or history.shape[:2] != (LOOKBACK, HALF_HOURS)
        or history.shape[2] <= COMPONENTS + 1
        or not np.isfinite(history).all()
    ):
        raise ValueError("Expected twenty complete prior sessions")
    panel = history.reshape(-1, history.shape[-1])
    mu, sigma = panel.mean(axis=0), panel.std(axis=0)
    if np.any(sigma <= ZERO_BP):
        raise ValueError("Insufficient historical variation")
    z = (panel - mu) / sigma
    gram = z.T @ z
    weights = np.zeros_like(gram)
    for target in range(len(mu)):
        peers = np.arange(len(mu)) != target
        values, vectors = np.linalg.eigh(gram[np.ix_(peers, peers)])
        if values[-COMPONENTS] <= 1e-12 * values[-1]:
            raise ValueError("Rank deficient peer history")
        # Regress on the orthogonal scores and map back to the peer coordinates.
        basis = vectors[:, -COMPONENTS:]
        weights[target, peers] = basis @ ((basis.T @ gram[peers, target]) / values[-COMPONENTS:])
    return Projection(mu, sigma, weights)
