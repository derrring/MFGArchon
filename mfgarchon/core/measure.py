"""
A probability measure on R^d as an object: the protocol, and the weighted particle measure.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

from mfgarchon.utils.mfg_logging import get_logger
from mfgarchon.utils.numerical.mass_fabrication_gate import clip_nonnegative_or_raise

if TYPE_CHECKING:
    from numpy.typing import NDArray


logger = get_logger(__name__)


@runtime_checkable
class MeasureRepresentation(Protocol):
    """A probability measure on R^d: its density at given points, its mass and its dimension."""

    def to_density(self, grid_points: NDArray) -> NDArray:
        """The density at the given points, shape (N,), for points of shape (N,) in 1D or (N, d) in dD."""
        ...

    def total_mass(self) -> float:
        """Total mass, 1 for a probability measure."""
        ...

    @property
    def dimension(self) -> int:
        """Spatial dimension d."""
        ...


class ParticleMeasure:
    """A weighted sum of Dirac masses, sum_i w_i delta_{y_i}.

    Parameters
    ----------
    positions : NDArray
        Particle positions, shape (N,) for 1D or (N, d) for dD.
    weights : NDArray | None
        Particle weights, shape (N,), divided by their sum. Default: uniform 1/N. Their signs are not checked.

    Example
    -------
    >>> mu = ParticleMeasure(np.array([0.2, 0.5, 0.8]))
    >>> density = mu.to_density(np.linspace(0, 1, 101))
    >>> mu.total_mass()  # 1.0
    """

    def __init__(self, positions: NDArray, weights: NDArray | None = None):
        self._positions = np.asarray(positions, dtype=float)
        if self._positions.ndim == 1:
            self._positions = self._positions.reshape(-1, 1)
        self._n_particles = self._positions.shape[0]
        self._dim = self._positions.shape[1]

        if weights is None:
            self._weights = np.ones(self._n_particles) / self._n_particles
        else:
            self._weights = np.asarray(weights, dtype=float)
            self._weights = self._weights / self._weights.sum()

    @property
    def positions(self) -> NDArray:
        """Particle positions, shape (N, d)."""
        return self._positions

    @property
    def weights(self) -> NDArray:
        """Particle weights, shape (N,), sum to 1."""
        return self._weights

    @property
    def n_particles(self) -> int:
        """Number of particles."""
        return self._n_particles

    @property
    def dimension(self) -> int:
        """Spatial dimension."""
        return self._dim

    def total_mass(self) -> float:
        """Total mass, 1 by the constructor's division."""
        return float(self._weights.sum())

    def to_density(self, grid_points: NDArray, bandwidth: float | None = None) -> NDArray:
        """The density at the given points by a Gaussian kernel estimate, shape (M,).

        The estimate is over R^d and knows no domain, so part of its mass lies outside a bounded one.

        Args:
            grid_points: Points, shape (M,) for 1D or (M, d) for dD.
            bandwidth: The kernel's width h. None takes N^{-1/(d+4)} times the standard deviation of the positions,
                unweighted and averaged over the axes; for particles all at one place, 0.1 with a warning.
        """
        grid = np.asarray(grid_points, dtype=float)
        if grid.ndim == 1:
            grid = grid.reshape(-1, 1)

        if self._dim == 1:
            return self._kde_1d(grid[:, 0], bandwidth)

        return self._kde_nd(grid, bandwidth)

    def _kde_1d(self, x: NDArray, bandwidth: float | None) -> NDArray:
        """The estimate on a line."""
        positions = self._positions[:, 0]
        if bandwidth is None:
            std = np.std(positions)
            if std > 0:
                bandwidth = std * self._n_particles ** (-1 / 5)
            else:
                # Every particle at one place: a fixed width, with a warning
                logger.warning(
                    "MeasureField 1D KDE: particle cloud has zero spread (std=0, degenerate); "
                    "using fallback bandwidth 0.1 — the density estimate is unreliable."
                )
                bandwidth = 0.1

        # density(x) = sum_i w_i K((x - y_i) / h) / h, with K the standard normal density
        diff = x[:, None] - positions[None, :]
        kernel_vals = np.exp(-0.5 * (diff / bandwidth) ** 2) / (bandwidth * np.sqrt(2 * np.pi))
        return kernel_vals @ self._weights

    def _kde_nd(self, x: NDArray, bandwidth: float | None) -> NDArray:
        """The estimate in d dimensions, with one width for every axis."""
        d = self._dim
        if bandwidth is None:
            std = np.std(self._positions, axis=0).mean()
            if std > 0:
                bandwidth = std * self._n_particles ** (-1 / (d + 4))
            else:
                logger.warning(
                    "MeasureField %dD KDE: particle cloud has zero spread (std=0, degenerate); "
                    "using fallback bandwidth 0.1 — the density estimate is unreliable.",
                    d,
                )
                bandwidth = 0.1

        M = x.shape[0]
        density = np.zeros(M)
        for i in range(self._n_particles):
            diff = x - self._positions[i]
            sq_dist = np.sum(diff**2, axis=1)
            kernel_vals = np.exp(-0.5 * sq_dist / bandwidth**2) / (bandwidth * np.sqrt(2 * np.pi)) ** d
            density += self._weights[i] * kernel_vals
        return density

    def wasserstein_distance(self, other: ParticleMeasure, p: int = 2) -> float:
        """The distance W_p to another particle measure, for p = 1 or 2.

        Exact on a line, from the quantile functions, and in any dimension between two measures of equally many
        particles with uniform weights, as an assignment problem. Otherwise it is the entropic approximation of
        regularization 0.1 (`_sinkhorn_distance`), whose square at p = 2 is off by a size of order 0.1: between two
        listings of one measure it is not 0.

        Two measures of equally many particles whose weight arrays agree in order are taken as uniform, on a line
        too, so the result is wrong where they are not. In more than one dimension a p other than 1 and 2 is not
        refused, and gives a wrong number.

        Raises:
            ValueError: If the dimensions differ.
        """
        if self._dim != other._dim:
            raise ValueError(f"Dimension mismatch: {self._dim} vs {other._dim}")

        # Equally many particles, weights taken as uniform, on a line: the sorted positions pair
        if self._dim == 1 and self._n_particles == other._n_particles and np.allclose(self._weights, other._weights):
            x_sorted = np.sort(self._positions[:, 0])
            y_sorted = np.sort(other._positions[:, 0])
            if p == 1:
                return float(np.mean(np.abs(x_sorted - y_sorted)))
            return float(np.mean(np.abs(x_sorted - y_sorted) ** p) ** (1.0 / p))

        # Otherwise the cost |x_i - y_j|^p, for p = 1 and 2
        diff = self._positions[:, None, :] - other._positions[None, :, :]
        cost = np.sum(diff**2, axis=2)
        if p == 1:
            cost = np.sqrt(cost)

        # Equally many particles, weights taken as uniform: an assignment problem
        if self._n_particles == other._n_particles and np.allclose(self._weights, other._weights):
            from scipy.optimize import linear_sum_assignment

            row_ind, col_ind = linear_sum_assignment(cost)
            total_cost = cost[row_ind, col_ind].mean()
            if p == 2:
                return float(np.sqrt(total_cost))
            return float(total_cost ** (1.0 / p))

        if self._dim == 1:
            from scipy.stats import wasserstein_distance as _w1d

            if p == 1:
                return float(
                    _w1d(
                        self._positions[:, 0],
                        other._positions[:, 0],
                        u_weights=self._weights,
                        v_weights=other._weights,
                    )
                )
            return self._wasserstein_1d_weighted(other, p)

        if p == 1:
            return self._sinkhorn_distance(cost, self._weights, other._weights, reg=0.1)
        return float(np.sqrt(self._sinkhorn_distance(cost, self._weights, other._weights, reg=0.1)))

    @staticmethod
    def _sinkhorn_distance(
        cost: NDArray, a: NDArray, b: NDArray, reg: float = 0.1, max_iter: int = 500, tol: float = 1e-9
    ) -> float:
        """The transport cost of the entropically regularized plan, by Sinkhorn's iteration.

        The plan spreads mass over a width set by ``reg``, so the cost exceeds the optimal one. With a small
        ``reg`` the kernel exp(-cost / reg) underflows. It returns the last iterate where ``max_iter`` is reached,
        without a warning.

        Args:
            cost: Cost matrix, shape (N, M).
            a: Source weights, shape (N,), sum to 1.
            b: Target weights, shape (M,), sum to 1.
            reg: Entropic regularization, in the cost's unit.
            max_iter: Maximum Sinkhorn iterations.
            tol: Largest change of the scaling vector u at which the iteration stops.
        """
        K = np.exp(-cost / reg)
        u = np.ones_like(a)
        for _ in range(max_iter):
            u_prev = u
            u = a / (K @ (b / (K.T @ u)))
            if np.max(np.abs(u - u_prev)) < tol:
                break
        v = b / (K.T @ u)
        P = u[:, None] * K * v[None, :]
        return float(np.sum(P * cost))

    def _wasserstein_1d_weighted(self, other: ParticleMeasure, p: int) -> float:
        """W_p on a line for any weights, from the quantile functions."""
        idx_self = np.argsort(self._positions[:, 0])
        idx_other = np.argsort(other._positions[:, 0])

        x = self._positions[idx_self, 0]
        w_x = self._weights[idx_self]
        y = other._positions[idx_other, 0]
        w_y = other._weights[idx_other]

        # Both quantile functions are constant between consecutive levels
        cdf_x = np.cumsum(w_x)
        cdf_y = np.cumsum(w_y)

        all_levels = np.unique(np.concatenate([np.array([0.0]), cdf_x, cdf_y, np.array([1.0])]))
        cost = 0.0
        for i in range(len(all_levels) - 1):
            t = 0.5 * (all_levels[i] + all_levels[i + 1])
            dt = all_levels[i + 1] - all_levels[i]
            qx = x[np.searchsorted(cdf_x, t, side="left").clip(0, len(x) - 1)]
            qy = y[np.searchsorted(cdf_y, t, side="left").clip(0, len(y) - 1)]
            cost += abs(qx - qy) ** p * dt
        return float(cost ** (1.0 / p))

    @classmethod
    def from_density(
        cls,
        density: NDArray,
        grid_points: NDArray,
        n_particles: int | None = None,
    ) -> ParticleMeasure:
        """The measure with a particle at each node of positive density, weighted in proportion to the density there.

        The weights are the nodal values alone, without quadrature weights: on a graded grid it is another measure.

        Args:
            density: Density values, shape (N,). A value past the round-off gate below zero, or a non-finite one,
                is refused: a measure holds neither, and dropping it would be a repair. A negative at round-off
                counts as zero, by `clip_nonnegative_or_raise`.
            grid_points: Grid point positions, shape (N,) for 1D or (N, d) for dD.
            n_particles: If given, the nodes of largest density alone are kept, this many, and the rest of the mass
                is dropped before the weights are divided by their sum.
        """
        density = np.asarray(density, dtype=float).ravel()
        if not np.all(np.isfinite(density)):
            raise ValueError(
                f"ParticleMeasure.from_density: {int(np.count_nonzero(~np.isfinite(density)))} of {density.size} density "
                "values are not finite, and a measure has no weight to give them."
            )
        density = clip_nonnegative_or_raise(
            density,
            context="ParticleMeasure.from_density",
            remedy=(
                "A measure has no negative weight, so this density has no snapshot. What has run: the same solve without "
                "track_measure_field, whose result reports the negative."
            ),
        )
        grid = np.asarray(grid_points, dtype=float)
        if grid.ndim == 1:
            grid = grid.reshape(-1, 1)

        mask = density > 0
        positions = grid[mask]
        weights = density[mask]

        if n_particles is not None and n_particles < len(positions):
            top_idx = np.argsort(weights)[-n_particles:]
            positions = positions[top_idx]
            weights = weights[top_idx]

        return cls(positions, weights)

    def __repr__(self) -> str:
        return f"ParticleMeasure(n={self._n_particles}, d={self._dim})"
