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
            If Q is not square, has an entry that is not finite, a negative one off the diagonal, or a row that does not
            sum to zero. A negative one may be 1e-12 of the largest rate, and a row's sum 1e-6 of the row's own largest
            and 1e-12 of the largest.
        """
        Q = self.transition_matrix
        K = Q.shape[0]

        if Q.shape != (K, K):
            msg = f"Transition matrix must be square, got shape {Q.shape}"
            raise ValueError(msg)

        if not np.all(np.isfinite(Q)):
            msg = "transition_matrix has an entry that is not finite"
            raise ValueError(msg)

        largest = np.abs(Q).max()
        off_diag = Q - np.diag(np.diag(Q))
        if np.any(off_diag < -1e-12 * largest):
            msg = f"Off-diagonal entries must be non-negative, min={off_diag.min():.2e}"
            raise ValueError(msg)

        row_sums = Q.sum(axis=1)
        if np.any(np.abs(row_sums) > 1e-6 * np.abs(Q).max(axis=1) + 1e-12 * largest):
            msg = f"Rows must sum to zero, got row sums: {row_sums}"
            raise ValueError(msg)

        if self.regime_names is not None and len(self.regime_names) != K:
            msg = f"regime_names length ({len(self.regime_names)}) must match n_regimes ({K})"
            raise ValueError(msg)

    def stationary_distribution(self) -> NDArray:
        """The stationary distribution, pi @ Q = 0 with sum(pi) = 1, of shape (K,).

        It is found from the rates off the diagonal by elimination (Grassmann, Taksar and Heyman), which subtracts
        nothing, in logarithms, so rates and probabilities may differ by any order of magnitude. A regime that the chain
        leaves for good has probability 0.

        Raises
        ------
        ValueError
            If several sets of regimes are closed, each strongly connected and never left: each has a stationary
            distribution of its own. Every positive rate counts here, and a negative one that `validate` lets pass is 0.
            Also if `validate` refuses Q.
        """
        from scipy.sparse.csgraph import connected_components

        self.validate()
        Q = np.asarray(self.transition_matrix, dtype=float)
        rates = np.where(np.eye(len(Q)) > 0, 0.0, np.maximum(Q, 0.0))
        count, group = connected_components(rates > 0, connection="strong")
        source, target = np.nonzero(rates)
        left = np.unique(group[source[group[source] != group[target]]])
        if count - len(left) > 1:
            msg = (
                f"transition_matrix has {count - len(left)} sets of regimes that the chain does not leave, and a "
                "stationary distribution on each"
            )
            raise ValueError(msg)

        closed = np.flatnonzero(~np.isin(group, left))
        with np.errstate(divide="ignore"):
            log_rate = np.log(rates[np.ix_(closed, closed)])
        for n in range(len(closed) - 1, 0, -1):
            # regime n is left out: a visit to it goes on to i < n with the rates it leaves at
            log_rate[:n, n] -= np.logaddexp.reduce(log_rate[n, :n])
            log_rate[:n, :n] = np.logaddexp(log_rate[:n, :n], log_rate[:n, n, None] + log_rate[n, :n])
        log_pi = np.zeros(len(closed))
        for n in range(1, len(closed)):
            log_pi[n] = np.logaddexp.reduce(log_pi[:n] + log_rate[:n, n])
        pi = np.zeros(len(Q))
        pi[closed] = np.exp(log_pi - np.logaddexp.reduce(log_pi))
        return pi

    def transition_rate(self, from_regime: int, to_regime: int) -> float:
        """Q[from_regime, to_regime]."""
        return float(self.transition_matrix[from_regime, to_regime])
