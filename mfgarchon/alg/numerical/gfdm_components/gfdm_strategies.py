"""
Derivative operators on a point cloud, and boundary handlers for a caller's own assembly.

    DifferentialOperator (ABC)
    ├── TaylorOperator     - GFDM: Taylor polynomial and weighted least squares
    └── UpwindOperator     - the same on stencils biased against the flow

    BoundaryHandler (ABC)
    ├── DirectCollocationHandler  - replaces a boundary node's row by its condition
    └── GhostNodeHandler          - does nothing: the condition is to be in the function values

TaylorLeastSquares is TaylorOperator as a stencil of HJBGFDMSolver, which assembles its boundary rows itself.

Usage:

    from mfgarchon.alg.numerical.gfdm_components.gfdm_strategies import create_bc_handler, create_operator

    operator = create_operator(points, delta=0.1, method="direct")
    grad = operator.gradient(u)
    lap = operator.laplacian(u)

    bc_handler = create_bc_handler(method="direct")
    bc_handler.apply_to_matrix(A, b, boundary_indices, operator, bc_config)
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from mfgarchon.geometry.protocols.topology import periodic_axes
from mfgarchon.utils.numerical.kernels import create_kernel

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

# =============================================================================
# Numerical Tolerance Constants
# =============================================================================

# Near-zero checks (distances, denominators)
ZERO_TOL = 1e-14

# A combination of terms whose singular value is below this, or below the rounding of the largest one, counts as one that the
# neighbours do not tell. It is in the units of the weighted matrix, so the unit of length enters.
SVD_TOL = 1e-12

# Condition number above which a stencil is reported as ill-conditioned, in a warning. It decides nothing else: such a
# stencil is used, and its weights are the same.
#
# The condition number depends on the unit of length. The relative error of the weights can reach its square times 1.1e-16,
# and can be far below the number itself times 1.1e-16, so a stencil below the threshold can have lost digits without a
# warning. `_validate_stencils(cond_threshold=)` takes a stricter value.
COND_THRESHOLD = 1e12

# Added to r in the PHS weights r^m
PHS_EPSILON = 1e-14

# =============================================================================
# Abstract Base Classes
# =============================================================================


def closed_rows(stencils: dict[int, dict], n_points: int, axis: int | None = None) -> csr_matrix:
    """The matrix whose row ``i`` is ``sum_j w_j (u_j - u_i)``, over the ``"neighbor_indices"`` of ``stencils[i]`` and
    its ``"lap_weights"``, or with ``axis`` its ``"grad_weights"`` along that axis. A point without a stencil has a
    zero row.

    The weight of the point itself multiplies 0 and is not read: the entry there is minus the sum of the others. Entries
    add up, since a periodic axis can bring an index in twice, once by each image.
    """
    rows, columns, values = ([np.empty(0, dtype=kind)] for kind in (int, int, float))
    for i, stencil in stencils.items():
        indices = np.asarray(stencil["neighbor_indices"], dtype=int)
        w = stencil["lap_weights"] if axis is None else stencil["grad_weights"][axis]
        others = indices != i
        w = np.asarray(w, dtype=float)[others]
        rows.append(np.full(len(w) + 1, i))
        columns.append(np.append(indices[others], i))
        values.append(np.append(w, -w.sum()))
    entries = np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))
    return csr_matrix(entries, shape=(n_points, n_points))


def points_with_images(points: np.ndarray, geometry: Any) -> tuple[np.ndarray, np.ndarray]:
    """The points a stencil can take, the images across a periodic axis included, and the index in the cloud of each.
    Whoever looks for a neighbour searches these, and the neighbour's displacement is its position here minus the
    centre's."""
    if not periodic_axes(geometry):
        return points, np.arange(len(points))

    from mfgarchon.geometry.boundary.periodic import create_periodic_ghost_points

    # create_periodic_ghost_points takes the (d, 2) form of the bounds
    return create_periodic_ghost_points(points, np.column_stack(geometry.get_bounds()), geometry.periodic_dimensions)


def _exact_slopes(Vt: np.ndarray, untold: np.ndarray, slopes: np.ndarray) -> np.ndarray:
    """``Vt`` of the fit ``Vt.T @ diag(1 / S) @ U.T``, changed in the columns ``slopes`` so that the fit gives the slopes of
    a linear function exactly. The rows of ``untold`` are the combinations of derivatives that the neighbours do not
    tell, orthonormal to those of ``Vt``.

    The fit of least norm shares a slope among the derivatives that look like it there, such as y and y^2 on the lines
    y = 0 and y = h, in a proportion that depends on the unit of length. The slopes given here are those of the fit, among
    the ones equally near to the values, whose higher derivatives are smallest. A linear function needs none of them, so
    its slopes are exact. A term that is told has a 0 in ``untold`` and takes no part.
    """
    # Where the slopes are told, the singular values of this matrix are above about min(1, reach^(1 - order)), reach being
    # that of the neighbourhood in the unit of length. Where they are not, the smallest one is rounding, which passes the
    # cutoff only in a neighbourhood that is tiny beside its coordinates.
    share = np.linalg.pinv(untold[:, ~slopes], rcond=1e-10) @ untold[:, slopes]
    changed = Vt.copy()
    changed[:, slopes] -= Vt[:, ~slopes] @ share
    return changed


class DifferentialOperator(ABC):
    """
    Spatial derivatives on a point cloud, for collocation (strong form) methods.

    A derivative is a weighted sum over a local stencil. Implementations may differ in what the weights multiply --
    raw values `u(x_j)`, or deviations `u(x_j) - u(x_i)` -- so the form is not shared and the caller owes a row
    closure. See `get_derivative_weights` for the contract.

    Subclasses must implement:
    - gradient(u): Compute gradient at all points
    - laplacian(u): Compute Laplacian at all points
    - get_derivative_weights(point_idx): Return weights for Jacobian assembly
    """

    @property
    @abstractmethod
    def n_points(self) -> int:
        """Number of collocation points."""
        ...

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Spatial dimension."""
        ...

    @property
    @abstractmethod
    def points(self) -> np.ndarray:
        """Collocation points array, shape (n_points, dimension)."""
        ...

    @abstractmethod
    def gradient(self, u: np.ndarray) -> np.ndarray:
        """
        Compute gradient at all points.

        Args:
            u: Function values, shape (n_points,)

        Returns:
            Gradient array, shape (n_points, dimension)
        """
        ...

    @abstractmethod
    def laplacian(self, u: np.ndarray) -> np.ndarray:
        """
        Compute Laplacian at all points.

        Args:
            u: Function values, shape (n_points,)

        Returns:
            Laplacian array, shape (n_points,)
        """
        ...

    @abstractmethod
    def get_derivative_weights(self, point_idx: int) -> dict | None:
        """
        Get derivative sensitivity weights for matrix assembly.

        The caller owes the row closure. Implementations may differ in whether
        their weights multiply raw values or deviations from the center:

            raw value:  d|_i = sum_j w_j u_j          (row already sums to 0)
            deviation:  d|_i = sum_j w_j (u_j - u_i)  (row sums to something else)

        Both are returned under the same keys, so the key set does not tell
        them apart -- the contract is the **sum rule**, not the keys.
        ``TaylorOperator`` and ``UpwindOperator`` return deviation weights at their
        default ``taylor_order=2``.
        At ``taylor_order=1`` the basis carries no second-order term, so
        ``lap_weights`` is identically zero and its sum is 0.0 -- an absent Laplacian,
        not the raw-value convention, and the gradient still needs the closure.

        Assemble a row by writing the weights at their neighbor columns and
        setting the center to ``-sum(weights)``, folding in the center's own
        weight when it appears in ``neighbor_indices``::

            diag = -sum(w)
            A[i, j] += w[k] + diag if j == i else w[k]
            A[i, i] += diag                    # if i not in neighbor_indices

        **Accumulate, do not assign.** ``neighbor_indices`` is not guaranteed unique:
        a periodic geometry maps ghost images back to their originals, so one global
        index can appear twice in a stencil with different displacements and different
        weights. Assignment keeps the last and silently drops the rest.

        That closure is **mandatory** for deviation weights and **idempotent** for raw-value ones -- closing a row
        that already sums to zero returns it unchanged -- so applying it unconditionally is correct for every operator
        here, and for any future one under either convention. A consumer that skips it is correct only for raw-value
        weights, and nothing in the returned dict will tell it which it was handed.

        Args:
            point_idx: Index of the center point

        Returns:
            Dictionary with:
            - "neighbor_indices": indices of neighbors
            - "grad_weights": shape (dimension, n_neighbors), gradient sensitivity
            - "lap_weights": shape (n_neighbors,), Laplacian sensitivity
            - "displacements": shape (n_neighbors, dimension), each neighbor's place minus the center's. Across a
              periodic axis that is not the difference of their coordinates.
            Or None if data not available.
        """
        ...


class BoundaryHandler(ABC):
    """
    Enforces boundary conditions on a linear system (A, b) and on its residual.

    The handler receives:
    - The system matrix A and RHS vector b
    - Boundary point indices
    - The differential operator (for derivative weights)
    - BC configuration (type, values, normals)
    """

    @abstractmethod
    def apply_to_matrix(
        self,
        A: np.ndarray,
        b: np.ndarray,
        boundary_indices: np.ndarray | set[int],
        operator: DifferentialOperator,
        bc_config: dict,
    ) -> None:
        """
        Apply boundary conditions to system matrix (in-place).

        Args:
            A: System matrix, shape (n_points, n_points), modified in-place
            b: RHS vector, shape (n_points,), modified in-place
            boundary_indices: Indices of boundary points
            operator: Differential operator for derivative weights
            bc_config: BC configuration with keys:
                - "type": "dirichlet", "neumann", "no_flux"
                - "values": BC values at boundary points (dict or scalar)
                - "normals": Outward normal vectors (n_boundary, dimension)
        """
        ...

    @abstractmethod
    def apply_to_residual(
        self,
        residual: np.ndarray,
        u: np.ndarray,
        boundary_indices: np.ndarray | set[int],
        operator: DifferentialOperator,
        bc_config: dict,
    ) -> None:
        """
        Apply boundary conditions to residual vector (in-place).

        MUST be consistent with apply_to_matrix for Newton iteration.

        Args:
            residual: Residual vector, shape (n_points,), modified in-place
            u: Current solution, shape (n_points,)
            boundary_indices: Indices of boundary points
            operator: Differential operator for derivative computation
            bc_config: BC configuration (same as apply_to_matrix)
        """
        ...


# =============================================================================
# TaylorOperator: Taylor polynomial and weighted least squares
# =============================================================================


class TaylorOperator(DifferentialOperator):
    """
    GFDM operator: a Taylor polynomial at each point, fitted to its neighbors by weighted least squares.

    Taylor expansion around x_i:
        f(x_j) = f(x_i) + grad f|_i . (x_j - x_i) + (1/2)(x_j - x_i)^T H|_i (x_j - x_i) + ...

    The derivatives c_beta, 1 <= |beta| <= taylor_order, minimise
        sum_j w(r_ij) [f(x_j) - f(x_i) - sum_beta c_beta (x_j - x_i)^beta / beta!]^2

    so that a derivative is a combination of deviations from the center's value:
        df/dx|_i = sum_j w_ij (f(x_j) - f(x_i))

    `gradient` and `laplacian` are therefore zero on a constant, at a boundary point as at an interior one. The
    weights themselves do not sum to zero: see `get_derivative_weights`.

    It applies no boundary condition and holds no ghost points but the periodic images.

    A point with fewer neighbors than derivatives has no stencil: the constructor warns, its rows of `gradient` and
    `laplacian` are zero, and `get_derivative_weights` returns None there. A point whose neighbors do not determine
    every derivative is warned of too. It takes the least-squares solution of least norm, but for the first derivatives:
    those are exact on linear functions, as far as the neighbors determine these (`_exact_slopes`).

    Near a domain boundary the neighbors lie on one side and are fewer, so stencils are worse conditioned there;
    `get_boundary_conditioning_analysis` compares the two groups. A larger delta, or `adaptive_params`, gives such a
    point more neighbors.

    Attributes:
        delta: Neighborhood radius
        taylor_order: Order of Taylor expansion (1 or 2)
        multi_indices: List of derivative multi-indices
    """

    def __init__(
        self,
        points: np.ndarray,
        delta: float | None = 0.1,
        taylor_order: int = 2,
        weight_function: str = "wendland",
        *,
        k_neighbors: int | None = None,
        neighborhood_mode: str = "hybrid",
        geometry: object | None = None,
        adaptive_params: tuple[np.ndarray, np.ndarray] | None = None,
        obstacle_sdf: Callable[..., Any] | None = None,
        visibility_samples: int = 10,
        visibility_margin: float = 0.0,
    ):
        """
        Build the neighborhoods, the stencils and the sparse matrices.

        Args:
            points: Collocation points, shape (n_points, dimension)
            delta: Neighborhood radius for finding neighbors (scalar, or ignored
                if adaptive_params provided). "knn" alone takes None.
            taylor_order: Order of Taylor expansion (1 or 2)
            weight_function: Weight function type ("wendland", "gaussian", "uniform"). The kernel's length is delta, or
                1.01 times the farthest neighbor's distance where "hybrid" or adaptive_params takes the k nearest
                points, and in "knn" mode without a delta. The farthest neighbor then has almost no weight under a
                compact kernel.
            k_neighbors: Number of neighbors in "knn" mode and the least number in "hybrid". None: 3 times the number
                of derivatives. Raised to the number of derivatives plus one. Ignored if adaptive_params provided.
            neighborhood_mode: Neighborhood selection strategy:
                - "radius": Use the points within delta
                - "knn": Use exactly k nearest neighbors
                - "hybrid": Use delta, but ensure at least k neighbors (default)
                - "adaptive": Use per-point (k, delta) from adaptive_params
            geometry: Geometry object implementing SupportsPeriodic protocol for periodic domains (e.g.,
                Hyperrectangle with periodic_dims). If provided and periodic, enables wrap-around neighbor search.
            adaptive_params: Optional tuple (k_arr, delta_arr) of per-point arrays from
                compute_adaptive_gfdm_params(). When provided, each point has its own (k, delta), and
                neighborhood_mode is "adaptive".
            obstacle_sdf: Optional callable ``f(x) -> NDArray`` giving the signed distance to the obstacle region.
                Convention: ``obstacle_sdf(x) < 0`` means x is INSIDE obstacle. When provided, neighbors whose line of
                sight to the center crosses an obstacle are excluded from the stencil, so that no derivative couples
                two sides of a wall thinner than ``delta``. Pass the SDF of the obstacle region (e.g.,
                ``UnionDomain(...).signed_distance``), not the navigable domain.
            visibility_samples: Number of interior samples per stencil edge for visibility check. Default 10. An
                obstacle thinner than the sample spacing can be missed.
            visibility_margin: Safety margin for visibility filter; edges with
                any sample at ``obstacle_sdf <= margin`` are blocked. Default 0.0.
        """
        self._points = np.asarray(points)
        self._n_points, self._dimension = self._points.shape
        self.taylor_order = taylor_order
        self.weight_function = weight_function
        self._geometry = geometry
        self._obstacle_sdf = obstacle_sdf
        self._visibility_samples = visibility_samples
        self._visibility_margin = visibility_margin

        if adaptive_params is not None:
            k_arr, delta_arr = adaptive_params
            if len(k_arr) != self._n_points or len(delta_arr) != self._n_points:
                raise ValueError(
                    f"adaptive_params arrays must have length {self._n_points}, "
                    f"got k_arr={len(k_arr)}, delta_arr={len(delta_arr)}"
                )
            self._k_arr = np.asarray(k_arr, dtype=int)
            self._delta_arr = np.asarray(delta_arr)
            self.neighborhood_mode = "adaptive"
            # Representative scalars: the means
            self.delta = float(np.mean(self._delta_arr))
            self.k_neighbors = int(np.mean(self._k_arr))
        else:
            self._k_arr = None
            self._delta_arr = None
            if delta is None and neighborhood_mode != "knn":
                raise ValueError(
                    f"TaylorOperator: neighborhood_mode={neighborhood_mode!r} reads delta, and delta is None."
                )
            self.neighborhood_mode = neighborhood_mode
            self.delta = delta
            # k = 3 x the number of derivatives, C(d+p, p) - 1
            n_monomials = self._count_monomials(self._dimension, taylor_order)
            n_derivatives = n_monomials - 1
            if k_neighbors is None:
                overdetermination = 3.0
                self.k_neighbors = int(overdetermination * n_derivatives)
            else:
                # One more than the number of derivatives, since the center is counted and gives no equation
                self.k_neighbors = max(k_neighbors, n_derivatives + 1)

        self.multi_indices = self._build_multi_indices()
        self.n_derivatives = len(self.multi_indices)

        self._build_neighborhoods()

        self._build_taylor_matrices()
        self._validate_stencils()

        # One sparse matrix per derivative, so that gradient and laplacian are matrix products
        self._gradient_matrices: list | None = None
        self._laplacian_matrix = None
        self._preassemble_sparse_matrices()

    @property
    def n_points(self) -> int:
        return self._n_points

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def points(self) -> np.ndarray:
        return self._points

    def _count_monomials(self, dimension: int, order: int) -> int:
        """
        Count number of monomials for Taylor expansion of given order.

        Formula: C(d+p, p) = (d+p)! / (d! * p!)

        Examples:
            d=2, p=2: C(4,2) = 6 monomials (1, x, y, x², xy, y²)
            d=2, p=3: C(5,3) = 10 monomials
            d=3, p=2: C(5,2) = 10 monomials
        """
        from math import comb

        return comb(dimension + order, order)

    def _count_derivatives(self, dimension: int, order: int) -> int:
        """Count number of derivatives for given dimension and order (excludes constant)."""
        return self._count_monomials(dimension, order) - 1

    def _build_multi_indices(self) -> list[tuple[int, ...]]:
        """Generate multi-index set B(d,p) = {beta in N^d : 0 < |beta| <= p}."""
        d, p = self._dimension, self.taylor_order
        multi_indices: list[tuple[int, ...]] = []

        def generate(current: list[int], remaining_dims: int, remaining_order: int):
            if remaining_dims == 0:
                if 0 < sum(current) <= p:
                    multi_indices.append(tuple(current))
                return
            for i in range(remaining_order + 1):
                generate([*current, i], remaining_dims - 1, remaining_order - i)

        generate([], d, p)
        multi_indices.sort(key=lambda beta: (sum(beta), beta))
        return multi_indices

    # =========================================================================
    # Periodic Domain Support
    # =========================================================================

    def points_with_images(self) -> tuple[np.ndarray, np.ndarray]:
        """`points_with_images` of this operator's points."""
        return points_with_images(self._points, self._geometry)

    def _build_neighborhoods(self):
        """Build neighborhood structure for all points."""
        augmented_points, original_indices = self.points_with_images()
        tree = cKDTree(augmented_points)

        def nearest(i: int, k: int) -> tuple[np.ndarray, np.ndarray]:
            if k > len(augmented_points):
                raise ValueError(
                    f"TaylorOperator: point {i} at {np.round(self._points[i], 6).tolist()} asks for its {k} nearest points, "
                    f"and there are {len(augmented_points)}. Give more points, or a smaller k_neighbors or taylor_order."
                )
            distances, indices = tree.query(self._points[i], k=k)
            return np.array(distances), np.array(indices)

        self.neighborhoods: list[dict] = []
        self._hybrid_expanded_count = 0
        self._visibility_filtered_count = 0
        self._visibility_filtered_min_kept = self._n_points  # the smallest stencil the filter left

        for i in range(self._n_points):
            if self.neighborhood_mode == "adaptive":
                k_i = self._k_arr[i]
                delta_i = self._delta_arr[i]
            else:
                k_i = self.k_neighbors
                delta_i = self.delta

            if self.neighborhood_mode == "knn":
                distances, aug_neighbor_indices = nearest(i, k_i)
                if delta_i is None:
                    delta_i = distances.max() * 1.01
            elif self.neighborhood_mode == "radius":
                aug_neighbor_indices = tree.query_ball_point(self._points[i], delta_i)
                aug_neighbor_indices = np.array(aug_neighbor_indices)
                aug_neighbor_points = augmented_points[aug_neighbor_indices]
                distances = np.linalg.norm(aug_neighbor_points - self._points[i], axis=1)
            elif self.neighborhood_mode == "adaptive":
                aug_neighbor_indices = tree.query_ball_point(self._points[i], delta_i)
                aug_neighbor_indices = np.array(aug_neighbor_indices)

                if len(aug_neighbor_indices) < k_i:
                    # Too few neighbors within delta: the k nearest
                    distances, aug_neighbor_indices = nearest(i, k_i)
                    # The kernel's support reaches past the k-th neighbor
                    delta_i = distances.max() * 1.01
                    self._hybrid_expanded_count += 1
                else:
                    aug_neighbor_points = augmented_points[aug_neighbor_indices]
                    distances = np.linalg.norm(aug_neighbor_points - self._points[i], axis=1)
            else:
                # Hybrid mode (default)
                aug_neighbor_indices = tree.query_ball_point(self._points[i], delta_i)
                aug_neighbor_indices = np.array(aug_neighbor_indices)

                if len(aug_neighbor_indices) < k_i:
                    # Too few neighbors within delta: the k nearest
                    distances, aug_neighbor_indices = nearest(i, k_i)
                    # The kernel's support reaches past the k-th neighbor
                    delta_i = distances.max() * 1.01
                    self._hybrid_expanded_count += 1
                else:
                    aug_neighbor_points = augmented_points[aug_neighbor_indices]
                    distances = np.linalg.norm(aug_neighbor_points - self._points[i], axis=1)

            neighbor_indices = original_indices[aug_neighbor_indices]

            # The periodic images' own positions, for the displacements
            neighbor_points = augmented_points[aug_neighbor_indices]

            # The filter acts here, since the sparse matrices are assembled from these stencils
            if self._obstacle_sdf is not None and len(neighbor_indices) > 0:
                from mfgarchon.geometry.visibility import filter_visible_neighbors

                visible_mask = filter_visible_neighbors(
                    center=self._points[i],
                    candidates=neighbor_points,
                    obstacle_sdf=self._obstacle_sdf,
                    n_samples=self._visibility_samples,
                    margin=self._visibility_margin,
                )
                n_blocked = int((~visible_mask).sum())
                if n_blocked > 0:
                    neighbor_indices = neighbor_indices[visible_mask]
                    neighbor_points = neighbor_points[visible_mask]
                    distances = distances[visible_mask]
                    self._visibility_filtered_count += n_blocked
                    self._visibility_filtered_min_kept = min(self._visibility_filtered_min_kept, len(neighbor_indices))

            self.neighborhoods.append(
                {
                    "indices": neighbor_indices,  # indices into the cloud, to look values up
                    "points": neighbor_points,  # positions, periodic images included
                    "distances": distances,
                    "size": len(neighbor_indices),
                    "delta": delta_i,  # the kernel's support at this point
                }
            )

        if self.neighborhood_mode in ("hybrid", "adaptive") and self._hybrid_expanded_count > 0:
            import warnings

            pct = 100.0 * self._hybrid_expanded_count / self._n_points
            mode_str = "Adaptive" if self.neighborhood_mode == "adaptive" else "Hybrid"
            k_str = (
                f"k_arr[min={self._k_arr.min()},max={self._k_arr.max()}]"
                if self._k_arr is not None
                else f"k={self.k_neighbors}"
            )
            delta_str = (
                f"delta_arr[min={self._delta_arr.min():.4f},max={self._delta_arr.max():.4f}]"
                if self._delta_arr is not None
                else f"delta={self.delta:.4f}"
            )
            warnings.warn(
                f"{mode_str} neighborhood: {self._hybrid_expanded_count}/{self._n_points} points ({pct:.1f}%) "
                f"had fewer than {k_str} neighbors within {delta_str}. "
                f"Used k-NN fallback.",
                UserWarning,
                stacklevel=2,
            )

        if self._obstacle_sdf is not None and self._visibility_filtered_count > 0:
            import warnings

            min_kept = self._visibility_filtered_min_kept
            if min_kept < self.n_derivatives:
                warnings.warn(
                    f"Operator-level visibility filter (Issue #1124) reduced at "
                    f"least one stencil to {min_kept} neighbors, below the "
                    f"Taylor LSQ minimum {self.n_derivatives}. Taylor matrix "
                    f"construction will fall back to None at those points. "
                    f"Consider increasing delta or relaxing visibility_margin.",
                    UserWarning,
                    stacklevel=2,
                )

    def _build_taylor_matrices(self):
        """Precompute Taylor expansion matrices for all points."""
        self.taylor_matrices: list[dict | None] = []
        slopes = np.array([sum(beta) == 1 for beta in self.multi_indices])

        for i in range(self._n_points):
            neighborhood = self.neighborhoods[i]
            n_neighbors = neighborhood["size"]

            if n_neighbors < self.n_derivatives:
                self.taylor_matrices.append(None)
                continue

            A = np.zeros((n_neighbors, self.n_derivatives))
            center_point = self._points[i]
            neighbor_points = neighborhood["points"]

            for j, neighbor_point in enumerate(neighbor_points):
                delta_x = neighbor_point - center_point

                for k, beta in enumerate(self.multi_indices):
                    term = 1.0
                    factorial = 1.0
                    for dim in range(self._dimension):
                        if beta[dim] > 0:
                            term *= delta_x[dim] ** beta[dim]
                            factorial *= math.factorial(beta[dim])
                    A[j, k] = term / factorial

            delta_i = neighborhood.get("delta", self.delta)
            weights = self._compute_weights(neighborhood["distances"], delta=delta_i)
            W = np.diag(weights)
            # A factorization of sqrt(W) A, not of A^T W A, whose condition number is the square
            sqrt_W = np.sqrt(W)

            WA = sqrt_W @ A
            try:
                U, S, Vt = np.linalg.svd(WA, full_matrices=False)
                rank = np.sum(max(SVD_TOL, np.finfo(float).eps * S[0]) < S)

                # Every singular value is below the cutoff: no stencil
                if rank == 0:
                    self.taylor_matrices.append(None)
                    continue

                U, S, Vt, untold = U[:, :rank], S[:rank], Vt[:rank], Vt[rank:]
                if len(untold):
                    Vt = _exact_slopes(Vt, untold, slopes)

                # Over the singular values kept
                if S[-1] > ZERO_TOL:
                    cond = S[0] / S[-1]
                else:
                    cond = np.inf

                self.taylor_matrices.append(
                    {
                        "A": A,
                        "W": W,
                        "sqrt_W": sqrt_W,
                        "U": U,
                        "S": S,
                        "Vt": Vt,
                        "rank": rank,
                        "condition_number": cond,
                    }
                )
            except np.linalg.LinAlgError:
                self.taylor_matrices.append(None)

    def _validate_stencils(self, weight_threshold: float = 0.01, cond_threshold: float = COND_THRESHOLD) -> bool:
        """
        Warn of points whose stencil does not determine every derivative, and of ill-conditioned ones.

        Args:
            weight_threshold: Neighbors with weight <= threshold * max_weight are not counted as effective in the
                message. Default 0.01.
            cond_threshold: Condition numbers above this are warned of; nothing else depends on it (see
                COND_THRESHOLD).

        Returns:
            True if all stencils are valid, False if any are degenerate
            (rank-deficient). Ill-conditioning alone never sets this False; it
            only emits a warning.

        Notes:
        A stencil needs at least C(d+p, p) points of nonzero weight, the center included, for taylor_order p in
        dimension d: 3 in 1D, 6 in 2D and 10 in 3D at order 2. A Wendland kernel gives a neighbor at or beyond its
        length the weight 0, "cubic_spline" one at or beyond twice its length (see ``weight_function`` in the
        constructor).
        """
        import warnings

        degenerate_points = []
        ill_conditioned_points = []

        for i in range(self._n_points):
            taylor_data = self.taylor_matrices[i]
            if taylor_data is None:
                n_neighbors = self.neighborhoods[i]["size"]
                degenerate_points.append((i, "no_data", 0, n_neighbors, 0, np.inf))
                continue

            rank = taylor_data.get("rank", 0)
            cond = taylor_data.get("condition_number", np.inf)

            if rank < self.n_derivatives:
                W = taylor_data.get("W")
                if W is not None:
                    weights = np.diag(W)
                    max_w = weights.max() if len(weights) > 0 else 0
                    n_effective = int(np.sum(weights > weight_threshold * max_w))
                else:
                    n_effective = 0
                n_total = self.neighborhoods[i]["size"]
                degenerate_points.append((i, "rank_deficient", rank, n_total, n_effective, cond))
            elif cond > cond_threshold:
                n_total = self.neighborhoods[i]["size"]
                ill_conditioned_points.append((i, cond, n_total))

        valid = True

        if degenerate_points:
            valid = False
            n_issues = len(degenerate_points)
            examples = degenerate_points[:3]
            msg_lines = [
                f"TaylorOperator: {n_issues}/{self._n_points} points have degenerate stencils.",
                f"  Minimum data points needed: {self.n_derivatives + 1} "
                f"(for {self.n_derivatives} derivatives in {self._dimension}D)",
            ]
            for idx, issue_type, rank, n_total, n_effective, cond in examples:
                if issue_type == "no_data":
                    msg_lines.append(f"  Point {idx}: {n_total} neighbors, insufficient for Taylor expansion")
                else:
                    cond_str = f", cond={cond:.1e}" if np.isfinite(cond) else ""
                    msg_lines.append(
                        f"  Point {idx}: {n_effective}/{n_total} effective neighbors, "
                        f"rank={rank} < {self.n_derivatives}{cond_str}"
                    )
            if n_issues > 3:
                msg_lines.append(f"  ... and {n_issues - 3} more")
            msg_lines.append("  Fix: Increase k_neighbors, or use weight_function='gaussian' (no compact support).")
            warnings.warn("\n".join(msg_lines), UserWarning, stacklevel=3)

        if ill_conditioned_points:
            # Ill-conditioned stencils are used, so they do not make the result False
            n_issues = len(ill_conditioned_points)
            examples = ill_conditioned_points[:3]
            cond_stats = self.get_condition_numbers()
            msg_lines = [
                f"TaylorOperator: {n_issues}/{self._n_points} points have ill-conditioned stencils "
                f"(cond > {cond_threshold:.0e}).",
                f"  Condition number stats: min={cond_stats['min']:.1e}, max={cond_stats['max']:.1e}, "
                f"median={cond_stats['median']:.1e}",
            ]
            for idx, cond, n_total in examples:
                msg_lines.append(f"  Point {idx}: cond={cond:.1e} ({n_total} neighbors)")
            if n_issues > 3:
                msg_lines.append(f"  ... and {n_issues - 3} more")
            msg_lines.append(
                "  Info: High condition numbers may indicate points near boundaries or "
                "anisotropic neighbor distributions. Results may be less accurate."
            )
            warnings.warn("\n".join(msg_lines), UserWarning, stacklevel=3)

        return valid

    def _compute_weights(self, distances: np.ndarray, delta: float | None = None) -> np.ndarray:
        """
        Least-squares weights of neighbors at the given distances. Supported kernels:
        - "wendland_c0", "wendland_c2", "wendland_c4", "wendland_c6"
        - "gaussian"
        - "cubic_spline", "quintic_spline"
        - "cubic", "quartic"
        - "uniform" (special case: all weights = 1)
        - "phs", "phs3", "phs5" (Polyharmonic Spline: r^m, with m = 3 for "phs")
          "wendland" is "wendland_c4". A PHS weight grows with the distance.

        Args:
            distances: Distance array to neighbors
            delta: The kernel's length: the support radius of a Wendland kernel, half that of "cubic_spline" and a
                third of that of "quintic_spline". If None, self.delta.
        """
        if delta is None:
            delta = self.delta

        if self.weight_function == "uniform":
            return np.ones_like(distances)

        # Polyharmonic Spline: r^m, which has no support radius
        if self.weight_function.startswith("phs"):
            # "phs" is m=3
            if self.weight_function == "phs":
                m = 3
            else:
                try:
                    m = int(self.weight_function[3:])
                except ValueError:
                    m = 3
            return (distances + PHS_EPSILON) ** m

        kernel_name = self.weight_function
        if kernel_name == "wendland":
            kernel_name = "wendland_c4"

        try:
            kernel = create_kernel(kernel_name, dimension=self._dimension)
            return kernel(distances, h=delta)
        except ValueError as e:
            raise ValueError(
                f"Unknown weight function: '{self.weight_function}'. "
                f"Valid options: 'uniform', 'gaussian', 'wendland', 'wendland_c2', "
                f"'wendland_c4', 'wendland_c6', 'phs', 'phs3', 'phs5'."
            ) from e

    def _approximate_derivatives_at_point(self, u: np.ndarray, point_idx: int) -> dict[tuple[int, ...], float]:
        """Compute all Taylor derivatives at a single point."""
        taylor_data = self.taylor_matrices[point_idx]
        if taylor_data is None:
            return {}

        neighborhood = self.neighborhoods[point_idx]
        neighbor_indices = neighborhood["indices"]

        u_center = u[point_idx]
        u_neighbors = u[neighbor_indices]
        b = u_neighbors - u_center

        sqrt_W = taylor_data["sqrt_W"]
        U = taylor_data["U"]
        S = taylor_data["S"]
        Vt = taylor_data["Vt"]

        Wb = sqrt_W @ b
        UT_Wb = U.T @ Wb
        S_inv_UT_Wb = UT_Wb / S
        coeffs = Vt.T @ S_inv_UT_Wb

        return {beta: coeffs[k] for k, beta in enumerate(self.multi_indices)}

    def approximate_derivatives_at_point(self, u: np.ndarray, point_idx: int) -> dict[tuple[int, ...], float]:
        """
        The derivatives at a single point, by multi-index.

        Args:
            u: Function values at all points
            point_idx: Index of point where derivatives are computed

        Returns:
            Dict mapping multi-indices (e.g., (1,0) for ∂/∂x) to derivative values, empty where the point has no
            stencil
        """
        return self._approximate_derivatives_at_point(u, point_idx)

    def _preassemble_sparse_matrices(self) -> None:
        """Assemble the sparse gradient and Laplacian matrices."""
        N = self._n_points
        stencils = {i: dw for i in range(N) if (dw := self.get_derivative_weights(i)) is not None}
        self._gradient_matrices = [closed_rows(stencils, N, axis) for axis in range(self._dimension)]
        self._laplacian_matrix = closed_rows(stencils, N)

    def gradient(self, u: np.ndarray) -> np.ndarray:
        """Compute gradient at all points. A point without a stencil gets 0."""
        if self._gradient_matrices is not None:
            return np.column_stack([G @ u for G in self._gradient_matrices])

        # Before the matrices are assembled
        grad = np.zeros((self._n_points, self._dimension))
        for i in range(self._n_points):
            derivs = self._approximate_derivatives_at_point(u, i)
            for d in range(self._dimension):
                multi_idx = tuple(1 if j == d else 0 for j in range(self._dimension))
                grad[i, d] = derivs.get(multi_idx, 0.0)
        return grad

    def laplacian(self, u: np.ndarray) -> np.ndarray:
        """Compute Laplacian at all points. A point without a stencil gets 0, and so does every point at taylor_order=1."""
        if self._laplacian_matrix is not None:
            return self._laplacian_matrix @ u

        # Before the matrix is assembled
        lap = np.zeros(self._n_points)
        for i in range(self._n_points):
            derivs = self._approximate_derivatives_at_point(u, i)
            for d in range(self._dimension):
                multi_idx = tuple(2 if j == d else 0 for j in range(self._dimension))
                lap[i] += derivs.get(multi_idx, 0.0)
        return lap

    def hessian(self, u: np.ndarray) -> np.ndarray:
        """Compute Hessian matrix at all points. A point without a stencil gets 0, and so does every point at
        taylor_order=1.
        """
        hess = np.zeros((self._n_points, self._dimension, self._dimension))

        for i in range(self._n_points):
            derivs = self._approximate_derivatives_at_point(u, i)
            for d1 in range(self._dimension):
                for d2 in range(self._dimension):
                    multi_idx_list = [0] * self._dimension
                    multi_idx_list[d1] += 1
                    multi_idx_list[d2] += 1
                    multi_idx = tuple(multi_idx_list)
                    hess[i, d1, d2] = derivs.get(multi_idx, 0.0)

        return hess

    def get_derivative_weights(self, point_idx: int) -> dict | None:
        """Get derivative sensitivity weights for matrix assembly.

        **Deviation convention**: these weights multiply ``u_j - u_center``, so a row does not sum to zero and the
        caller must close it (see the base class). Assembled without the closure the Laplacian is wrong by
        ``u_center * sum(lap_weights)``, which grows as the stencil shrinks.
        """
        taylor_data = self.taylor_matrices[point_idx]
        if taylor_data is None:
            return None

        neighborhood = self.neighborhoods[point_idx]
        neighbor_indices = neighborhood["indices"]
        n_neighbors = len(neighbor_indices)

        sqrt_W = taylor_data["sqrt_W"]
        U = taylor_data["U"]
        S = taylor_data["S"]
        Vt = taylor_data["Vt"]

        # M maps b (neighbor deviations) to the derivatives
        M = Vt.T @ np.diag(1.0 / S) @ U.T @ sqrt_W

        grad_weights = np.zeros((self._dimension, n_neighbors))
        for d in range(self._dimension):
            multi_idx = tuple(1 if j == d else 0 for j in range(self._dimension))
            if multi_idx in self.multi_indices:
                k = self.multi_indices.index(multi_idx)
                grad_weights[d, :] = M[k, :]

        lap_weights = np.zeros(n_neighbors)
        for d in range(self._dimension):
            multi_idx = tuple(2 if j == d else 0 for j in range(self._dimension))
            if multi_idx in self.multi_indices:
                k = self.multi_indices.index(multi_idx)
                lap_weights += M[k, :]

        center_in_neighbors = -1
        for idx, n_idx in enumerate(neighbor_indices):
            if n_idx == point_idx:
                center_in_neighbors = idx
                break

        return {
            "neighbor_indices": neighbor_indices,
            "displacements": neighborhood["points"] - self._points[point_idx],
            "grad_weights": grad_weights,
            "lap_weights": lap_weights,
            "center_idx_in_neighbors": center_in_neighbors,
            "weight_matrix": M,
        }

    def get_neighborhood(self, point_idx: int) -> dict:
        """Get neighborhood data for a point."""
        return self.neighborhoods[point_idx]

    def get_taylor_data(self, point_idx: int) -> dict | None:
        """Get Taylor matrix data for a point."""
        return self.taylor_matrices[point_idx]

    def get_condition_numbers(self) -> dict:
        """
        Get condition number statistics across all stencils.

        Returns:
            Dictionary with:
            - 'values': array of condition numbers (inf for failed points)
            - 'min': minimum condition number
            - 'max': maximum finite condition number
            - 'mean': mean of finite condition numbers
            - 'median': median of finite condition numbers
            - 'n_ill_conditioned': count where κ > 1e12, the failed points included
            - 'n_failed': count where κ = inf (SVD failed or rank=0)

        Notes:
            κ = σ_max / σ_min over the singular values the stencil keeps, so a rank-deficient stencil can show a small
            one. The weights lose up to about twice log10(κ) of float64's 16 digits, and κ depends on the unit of length.
        """
        cond_numbers = []
        for taylor_data in self.taylor_matrices:
            if taylor_data is None:
                cond_numbers.append(np.inf)
            else:
                cond_numbers.append(taylor_data.get("condition_number", np.inf))

        values = np.array(cond_numbers)
        finite_values = values[np.isfinite(values)]

        return {
            "values": values,
            "min": float(np.min(finite_values)) if len(finite_values) > 0 else np.inf,
            "max": float(np.max(finite_values)) if len(finite_values) > 0 else np.inf,
            "mean": float(np.mean(finite_values)) if len(finite_values) > 0 else np.inf,
            "median": float(np.median(finite_values)) if len(finite_values) > 0 else np.inf,
            "n_ill_conditioned": int(np.sum(values > 1e12)),
            "n_failed": int(np.sum(np.isinf(values))),
        }

    def get_boundary_conditioning_analysis(
        self,
        domain_bounds: np.ndarray | None = None,
        boundary_tolerance: float | None = None,
    ) -> dict:
        """
        Condition numbers of the points near the boundary, beside those of the others.

        Args:
            domain_bounds: Domain bounds, shape (dimension, 2) with [min, max] per axis.
                          If None, inferred from point cloud bounding box.
            boundary_tolerance: Distance threshold for "near boundary" classification.
                              If None, 1.5 * delta, which an operator built without one does not have.

        Returns:
            Dictionary with:
            - 'interior_stats': Condition stats for interior points
            - 'boundary_stats': Condition stats for boundary-adjacent points
            - 'boundary_indices': Indices of points near boundary
            - 'interior_indices': Indices of interior points
            - 'boundary_fraction': Fraction of points near boundary
            - 'boundary_ill_conditioned_rate': Rate of ill-conditioning at boundary
            - 'interior_ill_conditioned_rate': Rate of ill-conditioning in interior
            - 'diagnosis': String describing the conditioning pattern

        Example:
            >>> operator = TaylorOperator(points, delta=0.1)
            >>> analysis = operator.get_boundary_conditioning_analysis()
            >>> if analysis['boundary_ill_conditioned_rate'] > 0.5:
            ...     print("Consider increasing delta near boundaries")
        """
        if boundary_tolerance is None:
            if self.delta is None:
                raise ValueError("TaylorOperator: this one has no delta, so boundary_tolerance has to be given.")
            boundary_tolerance = 1.5 * self.delta

        if domain_bounds is None:
            mins = np.min(self._points, axis=0)
            maxs = np.max(self._points, axis=0)
            domain_bounds = np.column_stack([mins, maxs])
        else:
            domain_bounds = np.asarray(domain_bounds)
            if domain_bounds.shape[1] != 2:
                domain_bounds = domain_bounds.T  # the (2, d) form

        boundary_mask = np.zeros(self._n_points, dtype=bool)
        for d in range(self._dimension):
            near_min = self._points[:, d] - domain_bounds[d, 0] < boundary_tolerance
            near_max = domain_bounds[d, 1] - self._points[:, d] < boundary_tolerance
            boundary_mask |= near_min | near_max

        boundary_indices = np.where(boundary_mask)[0]
        interior_indices = np.where(~boundary_mask)[0]

        cond_stats = self.get_condition_numbers()
        cond_values = cond_stats["values"]

        def compute_group_stats(indices: np.ndarray, values: np.ndarray) -> dict:
            if len(indices) == 0:
                return {
                    "count": 0,
                    "min": np.inf,
                    "max": np.inf,
                    "mean": np.inf,
                    "median": np.inf,
                    "n_ill_conditioned": 0,
                    "ill_conditioned_rate": 0.0,
                }
            group_values = values[indices]
            finite_values = group_values[np.isfinite(group_values)]
            n_ill = int(np.sum(group_values > 1e12))
            return {
                "count": len(indices),
                "min": float(np.min(finite_values)) if len(finite_values) > 0 else np.inf,
                "max": float(np.max(finite_values)) if len(finite_values) > 0 else np.inf,
                "mean": float(np.mean(finite_values)) if len(finite_values) > 0 else np.inf,
                "median": float(np.median(finite_values)) if len(finite_values) > 0 else np.inf,
                "n_ill_conditioned": n_ill,
                "ill_conditioned_rate": n_ill / len(indices) if len(indices) > 0 else 0.0,
            }

        boundary_stats = compute_group_stats(boundary_indices, cond_values)
        interior_stats = compute_group_stats(interior_indices, cond_values)

        diagnosis_parts = []
        if boundary_stats["count"] > 0:
            b_rate = boundary_stats["ill_conditioned_rate"]
            i_rate = interior_stats["ill_conditioned_rate"] if interior_stats["count"] > 0 else 0.0

            if b_rate > 0.5 and b_rate > 2 * i_rate:
                diagnosis_parts.append(
                    f"Boundary stencils are primary issue ({b_rate:.0%} ill-conditioned vs {i_rate:.0%} interior). "
                    "Consider: (1) increasing delta near boundaries, (2) using adaptive delta, "
                    "(3) adding explicit boundary layer points."
                )
            elif b_rate > 0.2:
                diagnosis_parts.append(
                    f"Moderate boundary conditioning issues ({b_rate:.0%} ill-conditioned). "
                    "Monitor for numerical instabilities."
                )

        if interior_stats["count"] > 0 and interior_stats["ill_conditioned_rate"] > 0.1:
            diagnosis_parts.append(
                f"Interior points also have issues ({interior_stats['ill_conditioned_rate']:.0%} ill-conditioned). "
                "Consider increasing base delta."
            )

        if not diagnosis_parts:
            diagnosis_parts.append("Stencil conditioning is acceptable.")

        return {
            "interior_stats": interior_stats,
            "boundary_stats": boundary_stats,
            "boundary_indices": boundary_indices,
            "interior_indices": interior_indices,
            "boundary_fraction": len(boundary_indices) / self._n_points if self._n_points > 0 else 0.0,
            "boundary_ill_conditioned_rate": boundary_stats["ill_conditioned_rate"],
            "interior_ill_conditioned_rate": interior_stats["ill_conditioned_rate"],
            "diagnosis": " ".join(diagnosis_parts),
        }


# =============================================================================
# UpwindOperator: stencils biased against the flow
# =============================================================================


class UpwindOperator(TaylorOperator):
    """
    TaylorOperator on stencils biased against the flow, for advection-dominated problems.

    A point's stencil is itself, the neighbors within 0.3 delta, and those within 1.5 delta on the side the velocity
    comes from; a Wendland kernel, the default, gives the ones beyond delta the weight 0. Where those are fewer than
    k_neighbors it is the k nearest points, whatever the flow, and a warning counts such points.

    It is upwind in the choice of neighbors only: the weights are the least-squares ones, whose signs no constraint
    holds, so the scheme is not monotone by construction. It reads neither `geometry` nor `obstacle_sdf` when it
    chooses neighbors: a periodic axis does not wrap, and a stencil can cross an obstacle.
    """

    def __init__(
        self,
        points: np.ndarray,
        velocity_field: np.ndarray,
        delta: float = 0.1,
        taylor_order: int = 2,
        **kwargs,
    ):
        """
        Build the operator for one velocity field; a new field needs a new operator.

        Args:
            points: Collocation points, shape (n_points, dimension)
            velocity_field: Velocity/drift at each point, shape (n_points, dimension)
            delta: Neighborhood radius
            taylor_order: Order of Taylor expansion
            **kwargs: Additional arguments passed to TaylorOperator
        """
        self.velocity_field = np.asarray(velocity_field)
        super().__init__(points, delta=delta, taylor_order=taylor_order, **kwargs)

    def _build_neighborhoods(self):
        """Build neighborhoods with upwind bias."""
        tree = cKDTree(self._points)

        self.neighborhoods: list[dict] = []
        self._hybrid_expanded_count = 0

        for i in range(self._n_points):
            search_radius = 1.5 * self.delta
            candidate_indices = tree.query_ball_point(self._points[i], search_radius)

            v = self.velocity_field[i]
            v_norm = np.linalg.norm(v)

            valid_neighbors = []
            for j in candidate_indices:
                dx = self._points[j] - self._points[i]
                dist = np.linalg.norm(dx)
                if j == i:
                    valid_neighbors.append(j)
                elif dist < 0.3 * self.delta:
                    # Whatever the direction
                    valid_neighbors.append(j)
                elif v_norm < 1e-10:
                    # No flow: the neighbors within delta
                    if dist < self.delta:
                        valid_neighbors.append(j)
                else:
                    # On the side the flow comes from
                    if np.dot(dx, v) <= 1e-10 * v_norm * dist:
                        valid_neighbors.append(j)

            neighbor_indices = np.array(valid_neighbors)

            if len(neighbor_indices) < self.k_neighbors:
                distances, neighbor_indices = tree.query(self._points[i], k=self.k_neighbors)
                neighbor_indices = np.array(neighbor_indices)
                self._hybrid_expanded_count += 1

            neighbor_points = self._points[neighbor_indices]
            distances = np.linalg.norm(neighbor_points - self._points[i], axis=1)

            self.neighborhoods.append(
                {
                    "indices": neighbor_indices,
                    "points": neighbor_points,
                    "distances": distances,
                    "size": len(neighbor_indices),
                }
            )

        if self._hybrid_expanded_count > 0:
            import warnings

            pct = 100.0 * self._hybrid_expanded_count / self._n_points
            warnings.warn(
                f"Upwind stencil: {self._hybrid_expanded_count}/{self._n_points} points ({pct:.1f}%) "
                f"had insufficient upstream neighbors. Used k-NN fallback.",
                UserWarning,
                stacklevel=2,
            )


# =============================================================================
# DirectCollocationHandler: row replacement
# =============================================================================


class DirectCollocationHandler(BoundaryHandler):
    """
    Replaces each boundary point's row by its boundary condition:
       - Dirichlet: A[i, i] = 1, b[i] = g
       - Neumann: A[i, :] = normal derivative weights, b[i] = g

    A Neumann point where the operator has no stencil gets the row `u = 0`.
    """

    def apply_to_matrix(
        self,
        A: np.ndarray,
        b: np.ndarray,
        boundary_indices: np.ndarray | set[int],
        operator: DifferentialOperator,
        bc_config: dict,
    ) -> None:
        """Apply Row Replacement to system matrix."""
        bc_type = bc_config.get("type", "neumann")
        bc_values = bc_config.get("values", {})
        normals = bc_config.get("normals")
        dimension = operator.dimension

        if isinstance(boundary_indices, set):
            boundary_indices = np.array(list(boundary_indices))

        for local_idx, global_idx in enumerate(boundary_indices):
            A[global_idx, :] = 0.0

            if bc_type == "dirichlet":
                # u = g
                A[global_idx, global_idx] = 1.0
                if isinstance(bc_values, dict):
                    b[global_idx] = bc_values.get(global_idx, 0.0)
                else:
                    b[global_idx] = bc_values

            elif bc_type in ("neumann", "no_flux"):
                # du/dn = g
                weights = operator.get_derivative_weights(global_idx)
                if weights is None:
                    # No stencil here
                    A[global_idx, global_idx] = 1.0
                    b[global_idx] = 0.0
                    continue

                neighbor_indices = weights["neighbor_indices"]
                grad_weights = weights["grad_weights"]  # Shape: (dim, n_neighbors)

                if normals is not None:
                    normal = normals[local_idx]
                else:
                    raise ValueError(
                        "Neumann BC requires normal vectors. Pass the outward normal of each boundary point in "
                        "bc_config['normals']."
                    )

                # du/dn = n . grad(u): the sum over dimensions of n[d] * grad_weights[d, :]
                center_weight = 0.0
                for k, j in enumerate(neighbor_indices):
                    if j >= 0 and j != global_idx:
                        weight = sum(normal[d] * grad_weights[d, k] for d in range(dimension))
                        A[global_idx, j] += weight
                        center_weight -= weight

                A[global_idx, global_idx] = center_weight

                if isinstance(bc_values, dict):
                    b[global_idx] = bc_values.get(global_idx, 0.0)
                else:
                    b[global_idx] = bc_values if bc_values != {} else 0.0

    def apply_to_residual(
        self,
        residual: np.ndarray,
        u: np.ndarray,
        boundary_indices: np.ndarray | set[int],
        operator: DifferentialOperator,
        bc_config: dict,
    ) -> None:
        """
        Apply BC to residual, as `apply_to_matrix` does to the matrix.
        """
        bc_type = bc_config.get("type", "neumann")
        bc_values = bc_config.get("values", {})
        normals = bc_config.get("normals")

        if isinstance(boundary_indices, set):
            boundary_indices = np.array(list(boundary_indices))

        if bc_type in ("neumann", "no_flux"):
            grad_u = operator.gradient(u)

        for local_idx, global_idx in enumerate(boundary_indices):
            if bc_type == "dirichlet":
                # u - g
                if isinstance(bc_values, dict):
                    target = bc_values.get(global_idx, 0.0)
                else:
                    target = bc_values
                residual[global_idx] = u[global_idx] - target

            elif bc_type in ("neumann", "no_flux"):
                # du/dn - g
                if normals is None:
                    raise ValueError("Neumann BC requires normal vectors.")

                normal = normals[local_idx]
                du_dn = np.dot(grad_u[global_idx], normal)

                if isinstance(bc_values, dict):
                    target = bc_values.get(global_idx, 0.0)
                else:
                    target = bc_values if bc_values != {} else 0.0

                residual[global_idx] = du_dn - target


# =============================================================================
# GhostNodeHandler
# =============================================================================


class GhostNodeHandler(BoundaryHandler):
    """
    A handler that changes neither the matrix nor the residual.

    It enforces no condition: it is for an operator whose function values already carry the condition at ghost points.
    No operator in this module does that, so with one of them a boundary point keeps its PDE row.
    """

    def __init__(self, domain_bounds: list[tuple[float, float]] | None = None):
        """
        Args:
            domain_bounds: Stored, and not read
        """
        self.domain_bounds = domain_bounds

    def apply_to_matrix(
        self,
        A: np.ndarray,
        b: np.ndarray,
        boundary_indices: np.ndarray | set[int],
        operator: DifferentialOperator,
        bc_config: dict,
    ) -> None:
        """
        Does nothing.
        """

    def apply_to_residual(
        self,
        residual: np.ndarray,
        u: np.ndarray,
        boundary_indices: np.ndarray | set[int],
        operator: DifferentialOperator,
        bc_config: dict,
    ) -> None:
        """
        Does nothing.
        """


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class OperatorConfig:
    """
    Arguments of create_operator().

    Attributes:
        method: Operator type ("direct", "upwind")
        delta: Neighborhood radius
        taylor_order: Order of Taylor expansion
        weight_function: Weight function type
        k_neighbors: Minimum neighbors (None: 3 times the number of derivatives)
        neighborhood_mode: "radius", "knn", or "hybrid"; not read by "upwind"
        velocity_field: Required for "upwind" method

    Example:
        config = OperatorConfig(method="upwind", delta=0.1, velocity_field=velocity)
        operator = config.create_operator(points)
    """

    method: str = "direct"
    delta: float = 0.1
    taylor_order: int = 2
    weight_function: str = "wendland"
    k_neighbors: int | None = None
    neighborhood_mode: str = "hybrid"
    velocity_field: np.ndarray | None = None

    def create_operator(self, points: np.ndarray) -> DifferentialOperator:
        """Create operator from this configuration."""
        return create_operator(
            points,
            delta=self.delta,
            method=self.method,
            velocity_field=self.velocity_field,
            taylor_order=self.taylor_order,
            weight_function=self.weight_function,
            k_neighbors=self.k_neighbors,
            neighborhood_mode=self.neighborhood_mode,
        )

    def with_velocity(self, velocity_field: np.ndarray) -> OperatorConfig:
        """Return a new config with velocity_field set. The method stays as it is."""
        return OperatorConfig(
            method=self.method,
            delta=self.delta,
            taylor_order=self.taylor_order,
            weight_function=self.weight_function,
            k_neighbors=self.k_neighbors,
            neighborhood_mode=self.neighborhood_mode,
            velocity_field=velocity_field,
        )


@dataclass
class BCConfig:
    """
    A handler's name and the conditions it applies.

    Attributes:
        method: BC handling method ("direct" or "ghost")
        bc_type: BC type at boundary ("dirichlet", "neumann", "no_flux")
        bc_values: BC values (scalar or dict mapping point_idx -> value)
        normals: Outward normal vectors at boundary points
        domain_bounds: Not read

    Example:
        bc_config = BCConfig(
            method="direct",
            bc_type="neumann",
            normals=normals_array,
        )
        bc_handler = bc_config.create_handler()
        bc_handler.apply_to_matrix(A, b, boundary_idx, operator, bc_config.to_dict())
    """

    method: str = "direct"
    bc_type: str = "neumann"
    bc_values: float | dict[int, float] = 0.0
    normals: np.ndarray | None = None
    domain_bounds: list[tuple[float, float]] | None = None

    def create_handler(self) -> BoundaryHandler:
        """Create BC handler from this configuration."""
        return create_bc_handler(self.method, domain_bounds=self.domain_bounds)

    def to_dict(self) -> dict:
        """Convert to dict format expected by BoundaryHandler.apply_*()."""
        return {
            "type": self.bc_type,
            "values": self.bc_values,
            "normals": self.normals,
        }


# =============================================================================
# Parameter recommendations
# =============================================================================


def compute_adaptive_gfdm_params(
    points: np.ndarray,
    taylor_order: int = 2,
    overdetermination: float = 3.0,
    safety_factor: float = 1.2,
    fill_distance: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Per-point (k, delta) for `TaylorOperator(adaptive_params=)`.

    A point with at least k_target other points within delta_base takes delta_base. Another, beside a boundary or a
    corner, takes 1.1 times the distance to its k_target-th neighbor.

        k_target   = overdetermination × (C(d+p, p) - 1)
        delta_base = fill_distance × (k_target / V_d)^(1/d) × safety_factor

    with p the Taylor order and V_d the volume of the unit ball. The kernel's decay is not taken into account, as
    `compute_gfdm_parameters` does.

    Args:
        points: Collocation points, shape (n_points, dimension)
        taylor_order: Order of Taylor expansion (default 2)
        overdetermination: Target ratio of neighbors to derivatives. Default 3.0.
        safety_factor: Multiplier for delta_base. Default 1.2.
        fill_distance: The spacing h. If None, (bounding box volume / n_points)^(1/d).

    Returns:
        k_arr: Per-point k_neighbors, shape (n_points,)
        delta_arr: Per-point support radius, shape (n_points,)

    Example:
        >>> k_arr, delta_arr = compute_adaptive_gfdm_params(points)
        >>> operator = TaylorOperator(points, adaptive_params=(k_arr, delta_arr))
    """
    from math import comb, pi

    from scipy.spatial import cKDTree

    points = np.asarray(points)
    n_points, dimension = points.shape

    if fill_distance is None:
        ranges = np.ptp(points, axis=0)
        domain_volume = np.prod(ranges)
        fill_distance = (domain_volume / n_points) ** (1.0 / dimension)

    n_monomials = comb(dimension + taylor_order, taylor_order)
    n_derivatives = n_monomials - 1
    k_target = int(overdetermination * n_derivatives)

    # V_d = π^(d/2) / Γ(d/2 + 1) is the unit ball's volume
    from math import gamma

    v_d = (pi ** (dimension / 2)) / gamma(dimension / 2 + 1)
    delta_base = fill_distance * (k_target / v_d) ** (1.0 / dimension) * safety_factor

    tree = cKDTree(points)

    k_arr = np.zeros(n_points, dtype=int)
    delta_arr = np.zeros(n_points)

    for i in range(n_points):
        neighbors_in_delta = len(tree.query_ball_point(points[i], delta_base)) - 1

        if neighbors_in_delta >= k_target:
            k_arr[i] = neighbors_in_delta
            delta_arr[i] = delta_base
        else:
            # Beside a boundary or a corner
            distances, _ = tree.query(points[i], k=k_target + 1)
            delta_arr[i] = distances[-1] * 1.1
            k_arr[i] = k_target

    return k_arr, delta_arr


def wendland_c2_effective_ratio(dimension: int) -> float:
    """
    Mean weight of the Wendland C2 kernel over its support in d dimensions.

    For points uniform in the unit ball the distance has density d r^(d-1), so

        eta(d) = E[(1-r)^4 (4r+1)] = d × [B(d,5) + 4×B(d+1,5)]

    which is 1/3 in 1D, 1/7 in 2D and 1/14 in 3D: in a higher dimension more of the points lie near the edge, where
    the weight is small. The kernel "wendland" of `TaylorOperator` is the C4 one, which this is not.

    Args:
        dimension: Spatial dimension d (1, 2, 3, ...)

    Returns:
        eta(d)
    """
    # B(d,5) = 4! / [d(d+1)(d+2)(d+3)(d+4)]
    # B(d+1,5) = 4! / [(d+1)(d+2)(d+3)(d+4)(d+5)]
    d = dimension
    prod1 = d * (d + 1) * (d + 2) * (d + 3) * (d + 4)
    prod2 = (d + 1) * (d + 2) * (d + 3) * (d + 4) * (d + 5)

    B_d_5 = 24.0 / prod1
    B_d1_5 = 24.0 / prod2

    return d * (B_d_5 + 4 * B_d1_5)


def compute_gfdm_parameters(
    points: np.ndarray,
    taylor_order: int = 2,
    *,
    effective_overdetermination: float = 1.5,
    safety_factor: float = 1.2,
    fill_distance: float | None = None,
) -> dict:
    """
    A delta and a number of neighbors for a point cloud, from its spacing and its dimension.

        n_derivatives = C(d+p, p) - 1
        k_neighbors   = ceil(effective_overdetermination × n_derivatives / eta(d))
        delta         = base_length × (k_neighbors / V_d)^(1/d) × safety_factor

    with p the Taylor order, V_d the volume of the unit ball, base_length the larger of fill_distance and cell_size,
    and eta(d) the mean weight of the Wendland C2 kernel (`wendland_c2_effective_ratio`). Dividing by eta(d) counts a
    neighbor by its weight: in a higher dimension most neighbors lie near the edge of the ball, where the weight is
    small. A point beside a boundary has fewer neighbors within delta.

    Args:
        points: Collocation points, shape (n_points, dimension)
        taylor_order: Order of Taylor expansion (default 2)
        effective_overdetermination: Target ratio of the neighbors' summed weight to the number of derivatives.
            Default 1.5.
        safety_factor: Multiplier for delta. Default 1.2.
        fill_distance: The largest gap in the cloud. If None, cell_size.

    Returns:
        Dictionary with 'delta' and 'k_neighbors', which `TaylorOperator` takes, and what they were computed from:
        - 'fill_distance', 'cell_size', 'base_length': the lengths; cell_size is (bounding box volume /
          n_points)^(1/d)
        - 'n_monomials': C(d+p, p)
        - 'n_derivatives': n_monomials - 1
        - 'nominal_overdetermination': k_neighbors / n_derivatives
        - 'wendland_effective_ratio': eta(d)
        - 'taylor_order', 'dimension', 'effective_overdetermination', 'safety_factor'

    Example:
        >>> params = compute_gfdm_parameters(points, taylor_order=2)
        >>> operator = TaylorOperator(points, delta=params["delta"], k_neighbors=params["k_neighbors"])
    """
    from math import ceil, comb, gamma, pi

    points = np.asarray(points)
    n_points, dimension = points.shape

    # The average spacing
    ranges = np.ptp(points, axis=0)  # max - min per dimension
    domain_volume = np.prod(ranges)
    cell_size = (domain_volume / n_points) ** (1.0 / dimension)

    if fill_distance is None:
        fill_distance = cell_size  # a quasi-uniform cloud

    base_length = max(fill_distance, cell_size)

    n_monomials = comb(dimension + taylor_order, taylor_order)
    n_derivatives = n_monomials - 1

    eta = wendland_c2_effective_ratio(dimension)

    k_neighbors = ceil(effective_overdetermination * n_derivatives / eta)
    nominal_overdetermination = k_neighbors / n_derivatives

    # A ball of this radius holds about k neighbors before the safety factor. V_d = pi^(d/2) / Gamma(d/2 + 1) is the
    # unit ball's volume
    v_d = (pi ** (dimension / 2)) / gamma(dimension / 2 + 1)
    delta = base_length * (k_neighbors / v_d) ** (1.0 / dimension) * safety_factor

    return {
        "delta": delta,
        "k_neighbors": k_neighbors,
        "fill_distance": fill_distance,
        "cell_size": cell_size,
        "base_length": base_length,
        "n_monomials": n_monomials,
        "n_derivatives": n_derivatives,
        "taylor_order": taylor_order,
        "dimension": dimension,
        "effective_overdetermination": effective_overdetermination,
        "nominal_overdetermination": nominal_overdetermination,
        "wendland_effective_ratio": eta,
        "safety_factor": safety_factor,
    }


# =============================================================================
# Factory Functions
# =============================================================================


def create_operator(
    points: np.ndarray,
    delta: float = 0.1,
    method: str = "direct",
    velocity_field: np.ndarray | None = None,
    **kwargs,
) -> DifferentialOperator:
    """
    Create a differential operator by name.

    Args:
        points: Collocation points, shape (n_points, dimension)
        delta: Neighborhood radius
        method: Operator type:
            - "direct" or "taylor": TaylorOperator
            - "upwind": UpwindOperator
        velocity_field: Velocity/drift at each point, shape (n_points, dimension). Required by "upwind", which takes
            neighbors from the side it comes from, and not read by the others.
        **kwargs: Additional arguments passed to operator constructor:
            - taylor_order: Order of Taylor expansion (1 or 2, default 2)
            - weight_function: the least-squares kernel (default "wendland")
            - k_neighbors: Min neighbors (None: 3 times the number of derivatives)
            - neighborhood_mode: "radius", "knn", or "hybrid"

    Returns:
        DifferentialOperator instance

    Raises:
        ValueError: If method is unknown or required parameters are missing

    Example:
        op = create_operator(points, delta=0.1, method="direct")
        op = create_operator(points, delta=0.1, method="upwind", velocity_field=velocity)

    Note:
    For an HJB the velocity is the optimal control, v*(x) = -D_p H(x, Du(x)), so it changes with u, and the operator
    has to be built again with it.
    """
    if method in ("direct", "taylor"):
        return TaylorOperator(points, delta=delta, **kwargs)

    elif method == "upwind":
        if velocity_field is None:
            raise ValueError(
                "UpwindOperator requires velocity_field parameter. "
                "This is the velocity/drift at each point, shape (n_points, dimension). "
                "For HJB problems, use v*(x) = -D_p H(x, Du(x))."
            )
        return UpwindOperator(points, velocity_field, delta=delta, **kwargs)

    else:
        raise ValueError(f"Unknown operator method: '{method}'. Valid options: 'direct', 'taylor', 'upwind'.")


def create_bc_handler(
    method: str = "direct",
    domain_bounds: list[tuple[float, float]] | None = None,
) -> BoundaryHandler:
    """
    Create a boundary handler by name.

    Args:
        method: BC handling method:
            - "direct": DirectCollocationHandler, which replaces rows
            - "ghost": GhostNodeHandler, which does nothing
        domain_bounds: Not read

    Returns:
        BoundaryHandler instance
    """
    if method == "direct":
        return DirectCollocationHandler()

    elif method == "ghost":
        return GhostNodeHandler(domain_bounds=domain_bounds)

    else:
        raise ValueError(f"Unknown BC method: {method}. Use 'direct' or 'ghost'.")
