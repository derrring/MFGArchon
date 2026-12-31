"""
The Markov chain of a regime-switching MFG: its generator matrix Q for K regimes, which `RegimeSwitchingIterator`
reads.

The regime process xi_t in {1, ..., K} has generator Q:
    Q[k,j] >= 0 for k != j  (transition rate from k to j)
    Q[k,k] = -sum_{j!=k} Q[k,j]  (rows sum to zero)

Switching couples the regimes' equations:
    HJB_k: -dv^k/dt + H^k - diffusion + sum_{j!=k} Q[k,j] (v^k - v^j) = 0
    FP_k:  dm^k/dt - L^k[m^k] = sum_{j!=k} (Q[j,k] m^j - Q[k,j] m^k)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass
class RegimeSwitchingConfig:
    """Generator matrix of the regime chain. It is not checked at construction: `RegimeSwitchingIterator` calls
    ``validate()``.

    Parameters
    ----------
    transition_matrix : NDArray
        K x K generator matrix Q where:
        - Q[k,j] >= 0 for k != j (transition rate from regime k to regime j)
        - Q[k,k] = -sum_{j!=k} Q[k,j] (each row sums to zero)
    regime_names : list[str] | None
        One name per regime.

    Example
    -------
    >>> Q = np.array([[-0.1, 0.1],   # regime 0 -> 1 at rate 0.1
    ...               [0.2, -0.2]])   # regime 1 -> 0 at rate 0.2
    >>> config = RegimeSwitchingConfig(transition_matrix=Q, regime_names=["high", "low"])
    >>> config.validate()
    >>> pi = config.stationary_distribution()  # [2/3, 1/3]
    """

    transition_matrix: NDArray
    regime_names: list[str] | None = field(default=None)

    @property
    def n_regimes(self) -> int:
        """Number of regimes K."""
        return self.transition_matrix.shape[0]

    def validate(self) -> None:
        """Refuse a Q that is not a generator, and a list of names of another length.

        Raises
        ------
        ValueError
            If Q is not square, has a negative off-diagonal entry, or a row that does not sum to zero, each to
            round-off.
        """
        Q = self.transition_matrix
        K = Q.shape[0]

        if Q.shape != (K, K):
            msg = f"Transition matrix must be square, got shape {Q.shape}"
            raise ValueError(msg)

        off_diag = Q - np.diag(np.diag(Q))
        if np.any(off_diag < -1e-12):
            msg = f"Off-diagonal entries must be non-negative, min={off_diag.min():.2e}"
            raise ValueError(msg)

        row_sums = Q.sum(axis=1)
        if not np.allclose(row_sums, 0, atol=1e-10):
            msg = f"Rows must sum to zero, got row sums: {row_sums}"
            raise ValueError(msg)

        if self.regime_names is not None and len(self.regime_names) != K:
            msg = f"regime_names length ({len(self.regime_names)}) must match n_regimes ({K})"
            raise ValueError(msg)

    def stationary_distribution(self) -> NDArray:
        """The stationary distribution, pi @ Q = 0 with sum(pi) = 1, of shape (K,).

        Raises
        ------
        ValueError
            If `validate` refuses Q, or if Q has several closed sets of regimes, sets that the chain does not leave: each
            has a stationary distribution of its own.
        """
        from scipy.sparse.csgraph import connected_components

        self.validate()
        rates = np.maximum(self.transition_matrix - np.diag(np.diag(self.transition_matrix)), 0.0)
        _, group = connected_components(rates > 0, connection="strong")
        leaves = np.any((rates > 0) & (group[:, None] != group), axis=1)
        closed = np.setdiff1d(group, group[leaves])
        if len(closed) > 1:
            msg = (
                f"transition_matrix has {len(closed)} closed sets of regimes, sets that the chain does not leave, and a "
                "stationary distribution on each"
            )
            raise ValueError(msg)

        # Elimination without a subtraction (Grassmann, Taksar and Heyman, 1985): right to round-off however small a rate
        states = np.flatnonzero(group == closed[0])
        P = rates[np.ix_(states, states)]
        for k in range(len(P) - 1, 0, -1):
            P[:k, k] /= P[k, :k].sum()
            P[:k, :k] += np.outer(P[:k, k], P[k, :k])
        pi = np.zeros(self.n_regimes)
        pi[states[0]] = 1.0
        for k in range(1, len(P)):
            pi[states[k]] = pi[states[:k]] @ P[:k, k]
            pi /= pi.sum()
        return pi

    def transition_rate(self, from_regime: int, to_regime: int) -> float:
        """Q[from_regime, to_regime]."""
        return float(self.transition_matrix[from_regime, to_regime])
