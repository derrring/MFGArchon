"""
Fields v(t, x, mu) that depend on a whole measure mu, and not on the local density m(x) alone.

`GridMeasureField` holds one value function per stored measure and answers at the nearest of them; the coupled
iterators fill one under ``track_measure_field=True``. `FunctionalMeasureField` wraps a callable. No solver takes
either as an input.

Reference:
    Carmona & Delarue (2018), Vol II, Ch. 5: The Master Equation
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

from mfgarchon.types.callable_protocols import MEASURE_FIELD_SLOTS, BoundCallable, bound_attribute, coordinate_tuple

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from mfgarchon.core.measure import MeasureRepresentation


@runtime_checkable
class MeasureFieldProtocol(Protocol):
    """A field v(t, x, mu): Omega x P_2(R^d) x [0, T] -> R."""

    def evaluate(self, t: float, x: NDArray, mu: MeasureRepresentation) -> NDArray:
        """Evaluate v(t, x, mu) at spatial points x.

        Args:
            x: Spatial points, shape (N,) for 1D or (N, d) for dD.
            mu: Probability measure (any MeasureRepresentation).
            t: Time.

        Returns:
            Field values, shape (N,).
        """
        ...

    def spatial_gradient(self, t: float, x: NDArray, mu: MeasureRepresentation) -> NDArray:
        """Compute nabla_x v(t, x, mu).

        Args:
            x: Spatial points, shape (N,) for 1D or (N, d) for dD.
            mu: Probability measure.
            t: Time.

        Returns:
            Gradient, shape (N,) for 1D or (N, d) for dD.
        """
        ...


class GridMeasureField:
    """Value functions on one space-time grid, one per stored measure: v(x_i, mu_k, t_n).

    A read takes the stored measure nearest to the one asked for, and the time node nearest to t. Neither is
    interpolated, and ``evaluate`` returns the values at the stored nodes whatever points it is given.

    Two measures are compared by W_2 where both are `ParticleMeasure`, and otherwise by the root mean square
    difference of their densities at the nodes, which is not a Wasserstein distance.

    Parameters
    ----------
    grid_points : NDArray
        Spatial grid, shape (Nx,) for 1D or (Nx, d) for dD.
    times : NDArray
        Time grid, shape (Nt+1,).

    Example
    -------
    >>> field = GridMeasureField(x_grid, t_grid)
    >>> field.add_snapshot(mu_0, U_0)  # U_0 shape (Nt+1, Nx)
    >>> field.add_snapshot(mu_1, U_1)
    >>> v = field.evaluate(t=0.5, x=x_grid, mu=mu_query)
    """

    def __init__(self, grid_points: NDArray, times: NDArray):
        self._grid = np.asarray(grid_points, dtype=float)
        if self._grid.ndim == 1:
            self._grid = self._grid.reshape(-1, 1)
        self._times = np.asarray(times, dtype=float)
        self._nx = self._grid.shape[0]
        self._dim = self._grid.shape[1]
        self._nt = len(self._times)

        self._snapshots: list[tuple[MeasureRepresentation, NDArray]] = []

    @property
    def n_snapshots(self) -> int:
        """Number of stored measure snapshots."""
        return len(self._snapshots)

    @property
    def grid_points(self) -> NDArray:
        """Spatial grid, shape (Nx, d)."""
        return self._grid

    @property
    def times(self) -> NDArray:
        """Time grid, shape (Nt+1,)."""
        return self._times

    def add_snapshot(self, mu: MeasureRepresentation, values: NDArray) -> None:
        """Add a value function snapshot at a given measure.

        Args:
            mu: The probability measure at which v was computed.
            values: Value function v(x_i, mu, t_n), shape (Nt+1, Nx).

        Raises:
            ValueError: If the shape of ``values`` is not the grid's.
        """
        values = np.asarray(values, dtype=float)
        if values.shape != (self._nt, self._nx):
            raise ValueError(f"Values shape {values.shape} doesn't match (Nt+1={self._nt}, Nx={self._nx})")
        self._snapshots.append((mu, values.copy()))

    def get_snapshot(self, index: int) -> tuple[MeasureRepresentation, NDArray]:
        """Get the (measure, values) pair at given index."""
        return self._snapshots[index]

    def evaluate(self, t: float, x: NDArray, mu: MeasureRepresentation) -> NDArray:
        """v at the nodes, from the stored measure nearest to mu and the time node nearest to t.

        Args:
            t: Query time.
            x: Not read: the values returned are those at the stored nodes.
            mu: Query measure.

        Returns:
            Field values at the stored nodes, shape (Nx,).
        """
        if len(self._snapshots) == 0:
            raise RuntimeError("No snapshots stored. Call add_snapshot() first.")

        t_idx = int(np.argmin(np.abs(self._times - t)))

        if len(self._snapshots) == 1:
            return self._snapshots[0][1][t_idx]

        best_idx = self._find_nearest_snapshot(mu)
        return self._snapshots[best_idx][1][t_idx]

    def spatial_gradient(self, t: float, x: NDArray, mu: MeasureRepresentation) -> NDArray:
        """The gradient of the values ``evaluate`` returns, by second-order differences on a uniform 1-D grid.

        It is right on a line only: in 2-D and more the values are differenced along the flat node order, which is
        not an axis of the grid.

        Args:
            t: Query time.
            x: Not read: the gradient is at the stored nodes.
            mu: Query measure.

        Returns:
            Gradient, shape (Nx,) for 1D or (Nx, d) for dD.
        """
        t_idx = int(np.argmin(np.abs(self._times - t)))
        best_idx = self._find_nearest_snapshot(mu)
        u = self._snapshots[best_idx][1][t_idx]

        if self._dim == 1:
            dx = self._grid[1, 0] - self._grid[0, 0] if self._nx > 1 else 1.0
            return np.gradient(u, dx, edge_order=2)
        grads = []
        for axis in range(self._dim):
            spacing = self._grid[1, axis] - self._grid[0, axis] if self._nx > 1 else 1.0
            grads.append(np.gradient(u.reshape(-1), spacing, edge_order=2))
        return np.column_stack(grads)

    def restrict_to_density(self, mu: MeasureRepresentation) -> NDArray:
        """The stored value function u(t, x) of the measure nearest to mu, a copy of shape (Nt+1, Nx)."""
        if len(self._snapshots) == 0:
            raise RuntimeError("No snapshots stored.")
        best_idx = self._find_nearest_snapshot(mu)
        return self._snapshots[best_idx][1].copy()

    def lions_derivative_fd(
        self, mu: MeasureRepresentation, t: float, snapshot_idx_1: int, snapshot_idx_2: int
    ) -> NDArray:
        """The difference quotient of v between two stored measures at time t,

            (v(t, x, mu_2) - v(t, x, mu_1)) / W_2(mu_1, mu_2),

        of shape (Nx,). It is a slope along one direction in measure space, not the Lions derivative, which
        `mfgarchon.utils.functional_calculus.FunctionalDerivative` computes. Zero where the two measures coincide.
        The distance is the class's: see `GridMeasureField` for measures that are not `ParticleMeasure`.

        Args:
            mu: Not read.
            t: Time, read at the nearest node.
            snapshot_idx_1: Index of the first stored measure.
            snapshot_idx_2: Index of the second.
        """
        mu1, U1 = self._snapshots[snapshot_idx_1]
        mu2, U2 = self._snapshots[snapshot_idx_2]
        t_idx = int(np.argmin(np.abs(self._times - t)))

        from mfgarchon.core.measure import ParticleMeasure

        if isinstance(mu1, ParticleMeasure) and isinstance(mu2, ParticleMeasure):
            w_dist = mu1.wasserstein_distance(mu2, p=2)
        else:
            d1 = mu1.to_density(self._grid[:, 0] if self._dim == 1 else self._grid)
            d2 = mu2.to_density(self._grid[:, 0] if self._dim == 1 else self._grid)
            w_dist = float(np.sqrt(np.mean((d1 - d2) ** 2)))

        if w_dist < 1e-15:
            return np.zeros(self._nx)

        return (U2[t_idx] - U1[t_idx]) / w_dist

    def wasserstein_continuity_estimate(self, t: float) -> float | None:
        """The largest difference quotient max_x |v(t, x, mu_i) - v(t, x, mu_j)| / W_2(mu_i, mu_j) over the pairs of
        stored measures: a lower bound of the Lipschitz constant of v(t, x, .), not the constant. None with fewer
        than 2 stored measures. The distance is the class's: see `GridMeasureField`.
        """
        n = len(self._snapshots)
        if n < 2:
            return None

        from mfgarchon.core.measure import ParticleMeasure

        t_idx = int(np.argmin(np.abs(self._times - t)))
        max_lip = 0.0

        for i in range(n):
            for j in range(i + 1, n):
                mu_i, U_i = self._snapshots[i]
                mu_j, U_j = self._snapshots[j]

                du = float(np.max(np.abs(U_i[t_idx] - U_j[t_idx])))

                if isinstance(mu_i, ParticleMeasure) and isinstance(mu_j, ParticleMeasure):
                    w_dist = mu_i.wasserstein_distance(mu_j, p=2)
                else:
                    d_i = mu_i.to_density(self._grid[:, 0] if self._dim == 1 else self._grid)
                    d_j = mu_j.to_density(self._grid[:, 0] if self._dim == 1 else self._grid)
                    w_dist = float(np.sqrt(np.mean((d_i - d_j) ** 2)))

                if w_dist > 1e-15:
                    max_lip = max(max_lip, du / w_dist)

        return max_lip

    def _find_nearest_snapshot(self, mu: MeasureRepresentation) -> int:
        """The index of the stored measure nearest to mu."""
        if len(self._snapshots) == 1:
            return 0

        from mfgarchon.core.measure import ParticleMeasure

        best_idx = 0
        best_dist = float("inf")

        for i, (mu_i, _) in enumerate(self._snapshots):
            if isinstance(mu, ParticleMeasure) and isinstance(mu_i, ParticleMeasure):
                dist = mu.wasserstein_distance(mu_i, p=2)
            else:
                grid_1d = self._grid[:, 0] if self._dim == 1 else self._grid
                d_query = mu.to_density(grid_1d)
                d_stored = mu_i.to_density(grid_1d)
                dist = float(np.sqrt(np.mean((d_query - d_stored) ** 2)))

            if dist < best_dist:
                best_dist = dist
                best_idx = i

        return best_idx

    def __repr__(self) -> str:
        return f"GridMeasureField(Nx={self._nx}, d={self._dim}, Nt={self._nt}, snapshots={self.n_snapshots})"


def _coordinates(x: NDArray) -> tuple[Any, ...]:
    """Query points as a field callable reads them: ``(N,)`` or a float on a line, ``(N, d)`` otherwise."""
    return coordinate_tuple(x, np.shape(x)[-1] if np.ndim(x) == 2 else 1)


class FunctionalMeasureField:
    """A field given by a callable v(t, x, mu).

    Parameters
    ----------
    field_fn : Callable
        The field, read by the names it declares among ``t``, ``x`` and ``mu``, with ``x`` a coordinate tuple. It
        returns one value per point.
    gradient_fn : Callable or None
        Its gradient in x, read the same way. If None, central differences of ``field_fn``.
    grid_spacing : float
        The step of those differences.

    Example
    -------
    >>> # v(t, x, mu) = -log(mu.to_density(x))
    >>> def v_fn(t, x, mu):
    ...     m = mu.to_density(np.stack(x, axis=-1).reshape(-1, len(x)))  # to_density takes an array of points
    ...     return -np.log(np.maximum(m, 1e-15))
    >>> field = FunctionalMeasureField(v_fn)
    """

    def __init__(
        self,
        field_fn: Callable,
        gradient_fn: Callable | None = None,
        grid_spacing: float = 0.01,
    ):
        self._fn = field_fn
        self._grad_fn = gradient_fn
        self._dx = grid_spacing
        # Bound at acceptance, so a signature that cannot be matched is refused here
        self._field()
        if gradient_fn is not None:
            self._gradient()

    def _field(self) -> BoundCallable:
        return bound_attribute(self, "_fn", MEASURE_FIELD_SLOTS, role="field_fn")

    def _gradient(self) -> BoundCallable:
        return bound_attribute(self, "_grad_fn", MEASURE_FIELD_SLOTS, role="gradient_fn")

    def evaluate(self, t: float, x: NDArray, mu: MeasureRepresentation) -> NDArray:
        """Evaluate v(t, x, mu)."""
        return np.asarray(self._field()(x=_coordinates(x), mu=mu, t=t))

    def spatial_gradient(self, t: float, x: NDArray, mu: MeasureRepresentation) -> NDArray:
        """The gradient in x: ``gradient_fn``'s, or central differences of the field."""
        if self._grad_fn is not None:
            return np.asarray(self._gradient()(x=_coordinates(x), mu=mu, t=t))

        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            v_plus = self._field()(x=_coordinates(x + self._dx), mu=mu, t=t)
            v_minus = self._field()(x=_coordinates(x - self._dx), mu=mu, t=t)
            return (np.asarray(v_plus) - np.asarray(v_minus)) / (2 * self._dx)

        grads = []
        for axis in range(x.shape[1]):
            x_plus = x.copy()
            x_minus = x.copy()
            x_plus[:, axis] += self._dx
            x_minus[:, axis] -= self._dx
            v_plus = self._field()(x=_coordinates(x_plus), mu=mu, t=t)
            v_minus = self._field()(x=_coordinates(x_minus), mu=mu, t=t)
            grads.append((np.asarray(v_plus) - np.asarray(v_minus)) / (2 * self._dx))
        return np.column_stack(grads)

    def __repr__(self) -> str:
        return f"FunctionalMeasureField(fn={self._fn.__name__ if hasattr(self._fn, '__name__') else '...'})"
