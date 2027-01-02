"""The least-squares stencil: ``HJBGFDMSolver(stencil=TaylorLeastSquares(...))``."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any

import numpy as np

from mfgarchon.alg.numerical.gfdm_components.gfdm_strategies import TaylorOperator, closed_rows
from mfgarchon.alg.numerical.gfdm_components.stencil_rows import Cloud, StencilRows

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass(frozen=True, kw_only=True)
class TaylorLeastSquares:
    """A Taylor polynomial at each node, fitted to its neighbours by weighted least squares:
    ``HJBGFDMSolver(stencil=TaylorLeastSquares(...))``, and the fit that `JointSOCP` starts from.

    **Its rows are not monotone.** A weight of the Laplacian off the diagonal can be negative, so the discrete problem has no
    comparison principle, and a row beside a boundary can give derivatives that oscillate.

    **The slope at a node is exact on linear functions, in any unit of length,** wherever its neighbours tell a linear
    function. That is up to rounding, which grows with the reach of the neighbourhood in that unit, the faster the higher
    the order. `HJBGFDMSolver` refuses a row that misses by more than a hundredth of what its weights add up to, as it
    does for every stencil.

    The neighbours may tell a linear function and still not every term of the polynomial: those of a wall's node may lie
    on two lines along the wall, as on a grid with one spacing twice the other. The slope of a quadratic function across
    the lines then has an error of first order in their distance. At second order a neighbourhood that reaches a third
    line tells every term, and at third order one that reaches a fourth.

    The neighbours of a node are the points within ``delta``, or with ``k_neighbors`` the nearest ones. With both they are
    the points within ``delta``, and the nearest ones at a node that has fewer there. One of the two has to be given. What
    else the fit holds, such as its neighbourhoods, is in the `TaylorOperator` that `operator` returns.

    Attributes
    ----------
    delta : float
        The radius of a neighbourhood, and the length of its kernel: the support of the Wendland kernels, half that of
        "cubic_spline", and the width of "gaussian".
    k_neighbors : int
        How many nearest points are a neighbourhood, the node among them. A number below that of the derivatives and one
        more, ``C(d + p, p)`` at order p, is raised to it. Where the nearest points are taken, the kernel's length is 1.01
        times the distance of the farthest one, which then has almost no weight under a compact kernel.
    taylor_order : int
        The order of the polynomial, 2 or more: the diffusion term reads the second derivatives. Default 2.
    weight_function : str
        The kernel: "wendland" (default, C4), "wendland_c2", "wendland_c6", "cubic_spline", "gaussian", "uniform", or
        "phs3" and the like.
    obstacle_sdf : Callable
        ``f(x) -> float``, negative inside the obstacle: a neighbour whose line of sight crosses the obstacle is dropped.
        Give the obstacle's own ``signed_distance``, such as ``Hypersphere(...).signed_distance``, and not that of a
        ``DifferenceDomain``, which is negative in the region that is left. Default None: every neighbour is kept.
    visibility_samples : int
        Points each line of sight is read at first. Where ``obstacle_sdf`` is the distance to the obstacle, or less, the
        line is then read more finely wherever it may cross one (`mfgarchon.geometry.visibility.segments_clear`). Default 10.
    visibility_margin : float
        A line with a sample at ``obstacle_sdf`` at or below this is blocked. Default 0.
    """

    delta: float | None = None
    k_neighbors: int | None = None
    taylor_order: int = 2
    weight_function: str = "wendland"
    obstacle_sdf: Callable[..., Any] | None = None
    visibility_samples: int = 10
    visibility_margin: float = 0.0

    def __post_init__(self) -> None:
        if self.delta is None and self.k_neighbors is None:
            raise ValueError(
                "TaylorLeastSquares: a neighbourhood needs a size. Give delta, the radius of each, or k_neighbors, the "
                "number of nearest points, or both."
            )
        if self.delta is not None and not (isinstance(self.delta, Real) and 0.0 < self.delta < np.inf):
            raise ValueError(
                f"TaylorLeastSquares: delta is {self.delta!r}, and a radius is one positive, finite number."
            )
        if self.k_neighbors is not None and not (isinstance(self.k_neighbors, Integral) and self.k_neighbors >= 1):
            raise ValueError(
                f"TaylorLeastSquares: k_neighbors is {self.k_neighbors!r}, and a count of points is an integer of at least 1."
            )
        if not (isinstance(self.taylor_order, Integral) and self.taylor_order >= 2):
            raise ValueError(
                f"TaylorLeastSquares: taylor_order is {self.taylor_order!r}, and it is an integer of at least 2: a fit of "
                "lower order has no second derivative, which the diffusion term reads."
            )

    def operator(self, points: np.ndarray, geometry: object | None = None) -> TaylorOperator:
        """The fit at ``points``, (N, d): its ``neighborhoods``, ``taylor_matrices`` and derivatives. ``geometry`` is what
        declares the periodic axes, if there are any. A solver fits again and does not read this one."""
        return TaylorOperator(points, geometry=geometry, **self._arguments())

    def _on(self, cloud: Cloud) -> TaylorOperator:
        """`operator` at the nodes of a cloud and their images."""
        return _OnACloud(cloud, **self._arguments())

    def __call__(self, cloud: Cloud) -> StencilRows:
        fit = self._on(cloud)
        weights = {i: fit.get_derivative_weights(i) for i in range(len(cloud.points))}
        return rows_of({i: given for i, given in weights.items() if given is not None}, cloud)

    def _arguments(self) -> dict[str, Any]:
        chosen_by = "radius" if self.k_neighbors is None else "knn" if self.delta is None else "hybrid"
        return {
            "delta": self.delta,
            "k_neighbors": self.k_neighbors,
            "neighborhood_mode": chosen_by,
            "taylor_order": self.taylor_order,
            "weight_function": self.weight_function,
            "obstacle_sdf": self.obstacle_sdf,
            "visibility_samples": self.visibility_samples,
            "visibility_margin": self.visibility_margin,
        }


class _OnACloud(TaylorOperator):
    """A `TaylorOperator` that searches the images which a `Cloud` holds."""

    def __init__(self, cloud: Cloud, **arguments: Any) -> None:
        self._images = cloud.points_with_images
        super().__init__(cloud.points, **arguments)

    def points_with_images(self) -> tuple[np.ndarray, np.ndarray]:
        return self._images


def rows_of(weights: dict[int, dict], cloud: Cloud) -> StencilRows:
    """The rows of the nodes' weights, each as ``TaylorOperator.get_derivative_weights`` gives them. A node without any has
    empty rows."""
    n, d = cloud.points.shape
    half_a_turn = np.where(cloud.periods > 0, cloud.periods / 2 * (1 - 1e-9), np.inf)
    past_it = [i for i, of_node in weights.items() if np.any(np.abs(of_node["displacements"]) >= half_a_turn)]
    return StencilRows(
        laplacian=closed_rows(weights, n),
        gradient=[closed_rows(weights, n, axis) for axis in range(d)],
        folded=np.array(past_it, dtype=int),
    )
