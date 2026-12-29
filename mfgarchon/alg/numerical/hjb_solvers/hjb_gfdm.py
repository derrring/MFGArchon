from __future__ import annotations

import importlib.util
import inspect
import warnings
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from scipy.linalg import lstsq
from scipy.optimize import approx_fprime

from mfgarchon.alg.numerical.gfdm_components import (
    BoundaryHandler,
    GridCollocationMapper,
    JointSOCP,
    NeighborhoodBuilder,
    PositiveQPFan,
)
from mfgarchon.alg.numerical.gfdm_components.gfdm_strategies import TaylorOperator
from mfgarchon.alg.numerical.gfdm_components.positive_qp_fan import PositiveQPFanOperator
from mfgarchon.alg.numerical.hjb_solvers.h_eval import (
    assemble_hjb_jacobian_diag,
    assemble_hjb_residual,
    eval_dH_dp_batch,
    eval_H_batch,
)
from mfgarchon.geometry.boundary.applicator_base import DiscretizationType
from mfgarchon.geometry.boundary.bc_utils import _describe_bc_value
from mfgarchon.geometry.boundary.conditions import BoundaryConditions, _equal_as_stored, wrapped_axes
from mfgarchon.geometry.boundary.tolerances import BOUNDARY_TOL
from mfgarchon.geometry.boundary.types import BCSegment, BCType, BoundaryFace, segment_robin_coefficients
from mfgarchon.geometry.grids.tensor_grid import geometry_grid_axes, points_are_grid_nodes
from mfgarchon.geometry.protocols.topology import SupportsPeriodic, periodic_axes
from mfgarchon.types.callable_protocols import coordinate_tuple, evaluate_solver_source
from mfgarchon.utils.mfg_logging import get_logger
from mfgarchon.utils.non_finite_read import refuse_a_non_finite_read
from mfgarchon.utils.numerical.volatility import diffusion_from_volatility
from mfgarchon.utils.pde_coefficients import resolve_diffusion_source, resolve_volatility_override

from .base_hjb import (
    DEFAULT_NEWTON_MAX_ITERATIONS,
    BaseHJBSolver,
    InnerSolveFailure,
    checked_inner_budget,
    checked_inner_tolerance,
    density_the_hjb_step_reads,
    hjb_residual_norm,
    inner_stop_of_a_step,
    level_of_a_step,
)

logger = get_logger(__name__)

CVXPY_AVAILABLE = importlib.util.find_spec("cvxpy") is not None

if TYPE_CHECKING:
    from collections.abc import Callable

    from mfgarchon.core.derivatives import DerivativeTensors
    from mfgarchon.core.mfg_problem import MFGProblem, SpatialMeasure


def _joint_socp_refusal(unplaced: dict[int, str], points: np.ndarray) -> str:
    """The refusal for interior rows the joint SOCP could not place: their count, the first ten with their coordinates
    and reasons, and the way forward for each reason present."""
    rows = sorted(unplaced)
    listed = "; ".join(f"{i} at {np.round(points[i], 6).tolist()}: {unplaced[i]}" for i in rows[:10])
    reasons = set(unplaced.values())
    remedies = []
    if any(reason.startswith("SOCP-infeasible") for reason in reasons):
        remedies.append(
            "Where the SOCP is infeasible: JointSOCP(max_stencil_enlargements=N) retries each such row with up to "
            "N * enlargement_step more neighbours. The added points are visibility-filtered only when obstacle_sdf "
            "is passed; without it they can cross a wall, so a domain with obstacles should pass it. Unless it is "
            "already set, JointSOCP(allow_relaxed_rows=True) accepts relaxed-SOCP rows, which carry slack on the "
            "M-matrix or the cone constraint: they are reported, not monotone, and not counted as feasible. A reason "
            "that lists the relaxed SOCP means the row failed that too."
        )
    if "its neighbourhood does not contain it" in reasons:
        remedies.append(
            "A row whose neighbourhood does not contain it has obstacle_sdf at most visibility_margin at its node, so "
            "the visibility filter removed the node from its own stencil. A node on or inside the obstacle "
            "(obstacle_sdf <= 0) is not an interior node of the domain: remove it, or make it a boundary node. "
            "Otherwise move it out of the margin, or reduce visibility_margin. allow_relaxed_rows does not apply to it."
        )
    if "no neighbourhood" in reasons:
        remedies.append("A row with no neighbourhood is refused whatever the options.")
    return (
        f"HJBGFDMSolver(stencil=JointSOCP(...)): {len(rows)} interior row(s) have no joint-SOCP stencil, so it cannot give "
        f"them monotone weights (#1689). Rows, first 10: {listed}. " + " ".join(remedies)
    )


_TENSOR_VOLATILITY_REFUSAL = (
    "HJBGFDMSolver does not support a tensor volatility (volatility_kind='tensor'). "
    "The GFDM Laplacian target (e_lap in joint_socp.py) has zero weight on "
    "the cross-derivative column, so off-diagonal D_ij d^2u/dx_i dx_j "
    "terms would be dropped (Issue #1079). HJBSemiLagrangianSolver discretises that "
    "term, measured first order on an off-diagonal Sigma (Issue #2198), and reads a "
    "constant tensor volatility from the same problem. Otherwise pass a scalar volatility "
    "or a scalar-valued field (volatility_kind='field')."
)


def _bc_row(segment: BCSegment) -> tuple:
    """The boundary row HJB-GFDM writes for ``segment`` (``_bc_row_for_point``): a value row for DIRICHLET and a
    normal-derivative row for NEUMANN and NO_FLUX, each with the segment's datum; ROBIN's with its coefficients, as
    stored. A type GFDM writes no row for is compared by type."""
    if segment.bc_type is BCType.DIRICHLET:
        return ("value", segment.value)
    if segment.bc_type in (BCType.NEUMANN, BCType.NO_FLUX):
        return ("normal derivative", segment.value)
    if segment.bc_type is BCType.ROBIN:
        where = "HJB-GFDM, comparing two Robin segments at a boundary point"
        return ("robin", segment.value, *segment_robin_coefficients(segment, where=where, as_stored=True))
    return (segment.bc_type,)


def _outward_normal(axis: int, side: int, dimension: int) -> tuple[float, ...]:
    """The outward unit normal of a box face, ``side`` 0 the min face and 1 the max face, as a tuple."""
    normal = [0.0] * dimension
    normal[axis] = -1.0 if side == 0 else 1.0
    return tuple(normal)


def _same_bc_row(first: BCSegment, second: BCSegment) -> bool:
    """HJB-GFDM's equivalence for the boundary owner: two segments it writes the same row for. The row reads the type,
    with NEUMANN and NO_FLUX one row, and the datum, compared as stored; it does not read ``flux_capacity``, which
    no HJB reads: at a capped exit the HJB side reads u = g."""
    a, b = _bc_row(first), _bc_row(second)
    return len(a) == len(b) and a[0] == b[0] and all(_equal_as_stored(x, y) for x, y in zip(a[1:], b[1:], strict=True))


class HJBGFDMSolver(BaseHJBSolver):
    """
    Generalized finite differences for the HJB equation on a cloud of collocation points.

    Experimental: docs/user/numerical_methods.md has its known limits.

    The derivatives at a point are those of a Taylor polynomial fitted to its neighbours by weighted least squares,
    or, with ``stencil``, of a monotone construction. Each backward time step is a nonlinear system, solved by
    Newton's method or by policy iteration (``inner_solver``). Do not move the points between the iterations of a
    coupled solve: the stencils are built once, at construction.
    """

    from mfgarchon.alg.base_solver import SchemeFamily

    _scheme_family = SchemeFamily.GFDM

    _SUPPORTED_BC_TYPES: frozenset = frozenset(
        {
            BCType.DIRICHLET,
            BCType.NEUMANN,
            BCType.NO_FLUX,  # the Neumann row, the segment's value included (#3004)
            BCType.ROBIN,  # only alpha = 0, beta = 1, the row n.grad u = g: the row builder refuses any other
            # A periodic axis is the geometry's, not a BC type: `_detect_boundary_indices` finds no boundary point on
            # it, and the operator's periodic images make the wrap.
        }
    )

    @property
    def discretization_type(self) -> DiscretizationType:
        """GFDM, for the boundary layer."""
        return DiscretizationType.GFDM

    _neighborhood_builder: NeighborhoodBuilder | None = None

    @property
    def neighborhoods(self) -> dict:
        """Each point's neighbours, by point index (`NeighborhoodBuilder`)."""
        if self._neighborhood_builder is not None:
            return self._neighborhood_builder.neighborhoods
        try:
            return self._neighborhoods
        except AttributeError:
            return {}

    @neighborhoods.setter
    def neighborhoods(self, value: dict) -> None:
        """Replace the neighbourhoods."""
        if self._neighborhood_builder is not None:
            self._neighborhood_builder.neighborhoods = value
        else:
            self._neighborhoods = value

    @property
    def taylor_matrices(self) -> dict:
        """Each point's Taylor matrices, by point index; None where it has fewer neighbours than derivatives."""
        if self._neighborhood_builder is not None:
            return self._neighborhood_builder.taylor_matrices
        try:
            return self._taylor_matrices
        except AttributeError:
            return {}

    @taylor_matrices.setter
    def taylor_matrices(self, value: dict) -> None:
        """Replace the Taylor matrices."""
        if self._neighborhood_builder is not None:
            self._neighborhood_builder.taylor_matrices = value
        else:
            self._taylor_matrices = value

    @property
    def adaptive_stats(self) -> dict:
        """What ``adaptive_neighborhoods`` enlarged."""
        if self._neighborhood_builder is not None:
            return self._neighborhood_builder.adaptive_stats
        try:
            return self._adaptive_stats
        except AttributeError:
            return {"n_adapted": 0, "adaptive_enlargements": [], "max_delta_used": 0.0}

    @adaptive_stats.setter
    def adaptive_stats(self, value: dict) -> None:
        """Replace the statistics."""
        if self._neighborhood_builder is not None:
            self._neighborhood_builder.adaptive_stats = value
        else:
            self._adaptive_stats = value

    def __init__(
        self,
        problem: MFGProblem,
        collocation_points: np.ndarray,
        delta: float = 0.1,
        taylor_order: int = 2,
        weight_function: str = "wendland",
        weight_scale: float = 1.0,
        max_newton_iterations: int | None = None,
        newton_tolerance: float | None = None,
        on_inner_failure: str = "raise",
        inner_solver: str = "newton",
        boundary_indices: np.ndarray | None = None,
        boundary_conditions: BoundaryConditions | None = None,
        *,
        stencil: JointSOCP | PositiveQPFan | None = None,
        adaptive_neighborhoods: bool = False,
        k_min: int | None = None,
        max_delta_multiplier: float = 5.0,
        k_neighbors: int | None = None,
        neighborhood_mode: str = "hybrid",
        use_local_coordinate_rotation: bool = False,
        use_ghost_nodes: bool = False,
        use_wind_dependent_bc: bool = False,
        collocation_geometry: object | None = None,
        obstacle_sdf: Callable[..., np.ndarray] | None = None,
        visibility_samples: int = 10,
        visibility_margin: float = 0.0,
        llf_augmentation: bool = False,
        llf_cone_constant: float = 0.5,
        llf_l_H: float | np.ndarray | None = None,
    ):
        """
        Args:
            problem: The MFG problem. A tensor volatility is refused: the stencils have no cross derivative.
            collocation_points: The points, shape (N, d)
            delta: The radius of a point's neighbourhood, and the length of its kernel: the support of the Wendland
                kernels, and half that of "cubic_spline". Where "hybrid" takes the k nearest points, the length is
                1.01 times the farthest one's distance.
            taylor_order: The order of the polynomial fitted at each point, 2 or more: a first-order fit has no second
                derivative, which the diffusion term reads unless a ``stencil`` gives it.
            weight_function: The kernel of the least-squares fit: "wendland" (default, C4), "wendland_c2",
                "wendland_c6", "cubic_spline", "gaussian", "uniform", or "phs3" and the like. Where this solver
                rebuilds a stencil (an enlarged or rotated one, or one with ghosts), the support of "wendland" and of
                "cubic_spline" is delta, and "wendland_c2", "wendland_c6" and the "phs" kernels are refused.
            weight_scale: The Gaussian kernel's width at the points whose stencil this solver rebuilds. At every other
                point the width is the length given under ``delta``.
            max_newton_iterations: Newton's budget for one time step. Default 30. Policy iteration does not read it.
            newton_tolerance: The inner stop's relative tolerance, rtol in `base_hjb.hjb_step_threshold`. Default
                1e-6. Policy iteration does not read it.
            on_inner_failure: What a time step whose Newton, or Howard, exhausts its budget does: "raise" (the
                default) refuses it; "record" keeps the iterate, records the step in ``inner_solve_failures()`` and
                warns.
            inner_solver: How each time step is solved. ``"newton"``, the default, is Newton with an Armijo line
                search on the collocation operator. ``"howard"`` is `HJBHowardSolver`'s policy iteration, which has no
                line search. It needs an H that is a quadratic control cost's plus a term free of the momentum; another
                H is refused when the solve starts. Without a ``stencil`` it warns that its matrices are not guaranteed
                monotone.
                **In d >= 2 the choice also changes the advection's discretisation.** Howard is handed
                ``discretisation="upwind_projection"``, a one-sided stencil along the policy direction, which is first
                order in space; in 1-D it is handed ``"central"``. Under ``stencil=PositiveQPFan()``, which is 2-D
                only, it is handed ``"guarded_fan"`` instead of either.
            boundary_indices: The indices of the boundary points. None finds the points on the faces of the
                collocation domain's box.
            boundary_conditions: A BoundaryConditions, or None to use the problem's, read again at each solve
            stencil: How the interior rows' weights are built.
                - None, the default: weighted least squares on a Taylor expansion. **These stencils are not
                  monotone.** Off-centre Laplacian weights can be negative, so the discrete problem has no comparison
                  principle, and a row beside a boundary can give derivatives that oscillate.
                - ``JointSOCP(...)``: non-negative off-centre Laplacian weights and the per-edge cone $\\|D_{ij}\\|_2
                  \\leq (C / h_i) L_{ij}$, solved for each interior row. It runs in 1-D and 2-D, with either
                  ``inner_solver``. It holds row by row, which does not make the assembled matrix $I/dt - D L +
                  \\alpha D_{grad}$ an M-matrix: a large drift can turn an off-diagonal positive.
                  ``JointSOCP(check_dmp=True)`` warns when a solve's drift is large enough for that, and
                  ``monotonicity_enforcer.verify_assembled_m_matrix`` checks one matrix.
                - ``PositiveQPFan(...)``: the positive Laplacian rows and the guarded fans, with Howard's exact policy
                  over a fan's sectors. Every interior row of the policy-evaluation matrix is an M-matrix row, for
                  every policy. It needs two dimensions, ``inner_solver="howard"`` and a ``SeparableHamiltonian`` with
                  a ``QuadraticControlCost``. It closes Dirichlet faces and homogeneous reflecting faces (no-flux, or
                  Neumann with g = 0) of an axis-aligned box, whole faces in any combination. An obstacle in a domain
                  with a reflecting face, a door, a curved reflecting boundary, a no-flux or Neumann datum not
                  verifiably 0, a Robin face and a periodic face are refused by name; so is a row it cannot build.
                A boundary row is its boundary condition's, and a no-flux or Neumann one is not an M-matrix row,
                except under ``PositiveQPFan``, which writes a value-copy row there. The parameters of the last two
                are documented on `gfdm_components.JointSOCP` and `gfdm_components.PositiveQPFan`, and both need
                cvxpy.
            adaptive_neighborhoods: Enlarge delta at a point with fewer than k_min neighbours, or at a boundary point
                with too few inward ones. The kernel keeps its support, so under a compact kernel the added neighbours
                have weight 0 (#2286).
            k_min: The least number of neighbours that stops the enlargement. None is the number of derivatives
                fitted, C(d + p, p) - 1 at order p, and a smaller value is raised to it with a warning.
            max_delta_multiplier: The enlargement stops once delta's factor has reached this. The factor grows by 1.2
                at a time, so it can end above.
            k_neighbors: The number of neighbours of "knn", and the least number of "hybrid". None is 3 times the
                number of derivatives.
            neighborhood_mode: How a point's neighbours are chosen:
                - "radius": the points within delta
                - "knn": the k nearest points
                - "hybrid" (default): the points within delta, and at least k
            use_local_coordinate_rotation: Fit a boundary point's polynomial in axes turned to its normal. On a
                stencil of full rank the fit does not depend on its axes, so a solve's derivatives change only where
                the rebuilt stencil has another kernel (see ``weight_function``). Under JointSOCP in one dimension,
                `approximate_derivatives` gives the left wall's derivative with its sign reversed.
            use_ghost_nodes: At a Neumann or no-flux point, keep the equation's row, on a stencil with the neighbours
                mirrored across the wall, in place of the condition's own row. The condition's value is not read
                (#2516). **The matrices of a solve leave the mirrored neighbours' weights out, so the Laplacian of
                such a row is about half the true one, at every resolution (#3085).** It takes precedence over
                use_local_coordinate_rotation, and is refused with a ``stencil`` and, at a solve, with
                ``inner_solver="howard"``.
            use_wind_dependent_bc: Accepted with use_ghost_nodes=True, and has no effect: every ghost takes its
                mirror's value.
            collocation_geometry: The geometry the points lie in, where it is not the problem's. It must declare the
                same periodic axes as the problem's; a geometry with periodic axes (e.g. Hyperrectangle(bounds,
                periodic_dims=(0, 1))) makes the neighbourhoods wrap.
            obstacle_sdf: A callable ``f(x) -> float``, negative INSIDE the obstacle: a neighbour whose line of sight
                crosses the obstacle is dropped. Pass the obstacle's own ``.signed_distance`` (e.g.
                ``Hypersphere(...).signed_distance``), and not a ``DifferenceDomain.signed_distance``, which is
                negative in the navigable region. See `NeighborhoodBuilder`.
            visibility_samples: Samples along each stencil edge for the line-of-sight test. An obstacle thinner than
                their spacing can be missed.
            visibility_margin: An edge with a sample at ``obstacle_sdf`` at or below this is dropped. Default 0.
            llf_augmentation: Add a local Lax-Friedrichs viscosity: at node i the diffusion coefficient is raised to
                ``C l_H(i) delta`` where sigma^2/2 is below it, which keeps ``l_H delta / (2 D)`` at most 1 / (2 C).
                It changes the equation solved by a term of first order in delta. Default False.
            llf_cone_constant: The C above. Default 0.5.
            llf_l_H: The bound ``l_H(i)`` on |dH/dp| at each node, a number or an array of shape (N,). Required with
                llf_augmentation.
        """
        super().__init__(problem)

        if taylor_order < 2:
            raise ValueError(
                f"HJBGFDMSolver: taylor_order is {taylor_order}. A fit of order below 2 has no second derivative, and the "
                "diffusion term reads the fit's unless a stencil gives it. Use taylor_order=2, the default, or more."
            )

        # The stencils' Laplacian has no cross-derivative column, so an off-diagonal D_ij d^2u/dx_i dx_j is never
        # discretized: a tensor volatility is refused rather than solved as if it were isotropic.
        if getattr(self.problem, "volatility_kind", None) == "tensor":
            raise NotImplementedError(_TENSOR_VOLATILITY_REFUSAL)

        if stencil is not None and not isinstance(stencil, (JointSOCP, PositiveQPFan)):
            raise TypeError(
                "HJBGFDMSolver: stencil must be None, JointSOCP(...) or PositiveQPFan(...), both from "
                f"mfgarchon.alg.numerical.gfdm_components; got {stencil!r}."
            )
        self.stencil = stencil
        self.hjb_method_name = "GFDM" if stencil is None else f"GFDM-{type(stencil).__name__}"

        if max_newton_iterations is None:
            max_newton_iterations = DEFAULT_NEWTON_MAX_ITERATIONS

        self.collocation_points = collocation_points
        self.n_points = collocation_points.shape[0]
        self.dimension = collocation_points.shape[1]
        self.delta = delta
        self.taylor_order = taylor_order
        self.weight_function = weight_function
        self.weight_scale = weight_scale

        self.max_newton_iterations = checked_inner_budget(
            max_newton_iterations, "max_newton_iterations", "HJBGFDMSolver"
        )
        self.on_inner_failure = on_inner_failure
        self.newton_tolerance = checked_inner_tolerance(newton_tolerance, "newton_tolerance", "HJBGFDMSolver")

        if inner_solver not in ("newton", "howard"):
            raise ValueError(f"inner_solver must be 'newton' or 'howard', got {inner_solver!r}")
        self.inner_solver = inner_solver
        if isinstance(stencil, PositiveQPFan):
            self._refuse_outside_positive_qp_fan_scope()

        # Boundary detection and the operator's periodic wrap read the periodic axes of this one object. Read from two,
        # a periodic problem with a non-periodic collocation domain has neither a boundary row nor a wrap on that axis.
        self._collocation_geometry = collocation_geometry if collocation_geometry is not None else problem.geometry
        self._refuse_collocation_topology_disagreeing_with_problem()

        if boundary_indices is not None:
            self.boundary_indices = boundary_indices
        else:
            self.boundary_indices = self._detect_boundary_indices(collocation_points)
        if boundary_conditions is not None:
            if not isinstance(boundary_conditions, BoundaryConditions):
                # Anything else would have some of its attributes read and the rest dropped.
                raise TypeError(
                    f"Unsupported boundary_conditions type: {type(boundary_conditions).__name__}. Expected "
                    "BoundaryConditions from mfgarchon.geometry.boundary, or None to use the problem's (#2597)."
                )
            # Refused where part of it would be dropped: the problem's geometry decides which axes wrap.
            wrapped_axes(boundary_conditions, problem.geometry)
            self.boundary_conditions = boundary_conditions
            # The caller's own BC, which no solve reads again
            self._bc_from_geometry = False
        else:
            # The problem's BC, from its one owner
            self.boundary_conditions = self.get_boundary_conditions()
            # Read again at each solve: on a geometry that declares no BC, the components' boundary_conditions can still
            # be given after this solver is built.
            self._bc_from_geometry = True
        # A type GFDM writes no row for (REFLECTING, EXTRAPOLATION_*) is refused here. A Robin condition passes, and the
        # row builder refuses the coefficients it cannot write.
        self._validate_bc_support(self.boundary_conditions)
        self.interior_indices = np.setdiff1d(np.arange(self.n_points), self.boundary_indices)

        # The drift above which an interior row stops being an M-matrix row, computed once, and whether the user has
        # been told
        self._dmp_alpha_crit: float | None = None
        self._dmp_warned = False

        # The volatility a solve was given, and the one it uses: a number or one value per point. Every diffusion term
        # reads `_solve_sigma`.
        self._volatility_override: float | np.ndarray | Callable | None = None
        self._solve_sigma: float | np.ndarray | None = None

        # |dH/dp|'s bound at each point, and the volatility with the added viscosity in it
        self.llf_augmentation: bool = llf_augmentation
        self._llf_cone_constant: float = float(llf_cone_constant)
        if llf_augmentation:
            if llf_l_H is None:
                raise ValueError(
                    "llf_augmentation=True requires llf_l_H: the per-node |dH/dp| "
                    "Lipschitz bound (scalar float or shape (n_points,) array). "
                    "Provide llf_l_H=<value> to enable LLF augmented diffusion. "
                    "See Issue #1059."
                )
            l_H_raw = np.asarray(llf_l_H, dtype=float)
            self._llf_l_H: np.ndarray = np.broadcast_to(l_H_raw, (self.n_points,)).copy()
            if np.any(self._llf_l_H < 0.0):
                raise ValueError(
                    f"llf_l_H must be non-negative at every node; got min={float(np.min(self._llf_l_H)):.3g} < 0."
                )
            # Computed below, once the grid-collocation mapper exists: a field volatility goes through it.
            self._llf_sigma_eff: np.ndarray | None = None
        else:
            self._llf_l_H = None  # type: ignore[assignment]
            self._llf_sigma_eff = None

        self._current_point_idx = 0

        self.adaptive_neighborhoods = adaptive_neighborhoods
        self.max_delta_multiplier = max_delta_multiplier

        self._n_spatial_grid_points = self._compute_n_spatial_grid_points()

        self.domain_bounds = self._get_domain_bounds()

        from math import comb

        n_derivatives_required = comb(self.dimension + taylor_order, taylor_order) - 1
        if k_min is None:
            self.k_min = n_derivatives_required
        else:
            if k_min < n_derivatives_required:
                warnings.warn(
                    f"k_min={k_min} is less than required for Taylor order {taylor_order} "
                    f"in {self.dimension}D (need {n_derivatives_required}). "
                    f"Using k_min={n_derivatives_required} instead.",
                    UserWarning,
                    stacklevel=2,
                )
                self.k_min = n_derivatives_required
            else:
                self.k_min = k_min

        self._use_local_coordinate_rotation = use_local_coordinate_rotation

        self._use_ghost_nodes = use_ghost_nodes

        self._use_wind_dependent_bc = use_wind_dependent_bc

        # Read by nothing here: the handler has its own
        self._wind_bc_hyperviscosity = 0.0

        if self._use_ghost_nodes and self._use_local_coordinate_rotation:
            warnings.warn(
                "Both use_ghost_nodes and use_local_coordinate_rotation are enabled. "
                "Ghost nodes take precedence and LCR will be disabled for boundary points.",
                UserWarning,
                stacklevel=2,
            )

        # Ghost nodes keep the PDE row at a Neumann boundary node, so that row's Laplacian is read; both constructions
        # build monotone rows for interior nodes only, and a boundary row would carry bare Wendland-Taylor weights
        # beside them.
        if self._use_ghost_nodes and stencil is not None:
            name = type(stencil).__name__
            raise ValueError(
                f"HJBGFDMSolver(stencil={name}(...), use_ghost_nodes=True) is refused: ghost nodes keep the PDE row at a "
                f"Neumann boundary node, and {name} gives monotone weights to interior rows only, so that row would carry "
                "bare Wendland-Taylor weights (#1689). Use use_ghost_nodes=False, where a Neumann node's row is its BC "
                "row, or stencil=None."
            )

        if self._use_wind_dependent_bc and not self._use_ghost_nodes:
            raise ValueError(
                "use_wind_dependent_bc=True requires use_ghost_nodes=True. "
                "Wind-dependent BC is a modification of the ghost nodes method."
            )

        # The detected boundary, not the constructor's parameter, which is None by default.
        if self._use_wind_dependent_bc:
            logger.info(f"Wind-dependent BC enabled with {len(self.boundary_indices)} boundary points")

        self._gfdm_operator = TaylorOperator(
            points=collocation_points,
            delta=delta,
            taylor_order=taylor_order,
            weight_function=weight_function,
            k_neighbors=k_neighbors,
            neighborhood_mode=neighborhood_mode,
            # The resolved geometry, so this and boundary detection agree about which axes are periodic.
            geometry=self._collocation_geometry,
            # The visibility filter acts in the operator, so D_lap and D_grad respect obstacles too.
            obstacle_sdf=obstacle_sdf,
            visibility_samples=visibility_samples,
            visibility_margin=visibility_margin,
        )

        self._boundary_handler = BoundaryHandler(
            collocation_points=collocation_points,
            dimension=self.dimension,
            domain_bounds=self.domain_bounds,
            boundary_indices=self.boundary_indices,
            neighborhoods={},  # set below, once they are built
            boundary_conditions=self.boundary_conditions,
            use_ghost_nodes=self._use_ghost_nodes,
            use_wind_dependent_bc=self._use_wind_dependent_bc,
            gfdm_operator=self._gfdm_operator,
            bc_property_getter=lambda prop, default=None: self._get_boundary_condition_property(prop) or default,
            gradient_computer=None,  # nothing sets one, so use_wind_dependent_bc has no effect
        )

        self._boundary_normals = self._boundary_handler.compute_boundary_normals()
        self._boundary_handler.boundary_normals = self._boundary_normals

        self._bc_config = self._boundary_handler.create_bc_config()

        # Every boundary point is matched to its segment now, so an unmatched one is an error here and not a zero
        # Jacobian row in a solve.
        self._preclassify_boundary_points()

        self._neighborhood_builder = NeighborhoodBuilder(
            collocation_points=collocation_points,
            dimension=self.dimension,
            delta=delta,
            taylor_order=taylor_order,
            weight_function=weight_function,
            weight_scale=weight_scale,
            k_min=self.k_min,
            adaptive_neighborhoods=adaptive_neighborhoods,
            max_delta_multiplier=max_delta_multiplier,
            boundary_indices=self.boundary_indices,
            n_derivatives=0,  # set below, from the operator
            multi_indices=[],  # set below, from the operator
            gfdm_operator=self._gfdm_operator,
            use_local_coordinate_rotation=self._use_local_coordinate_rotation,
            boundary_handler=self._boundary_handler,
            obstacle_sdf=obstacle_sdf,
            visibility_samples=visibility_samples,
            visibility_margin=visibility_margin,
        )

        self.multi_indices = self._gfdm_operator.multi_indices
        self.n_derivatives = len(self.multi_indices)

        if self._neighborhood_builder is not None:
            self._neighborhood_builder.multi_indices = self.multi_indices
            self._neighborhood_builder.n_derivatives = self.n_derivatives

        # The grid's node counts per axis
        self._output_spatial_shape = tuple(self.problem.geometry.get_grid_shape())

        # On the grid's own node axes, so a graded grid is interpolated on its nodes. A geometry whose nodes are not a
        # tensor grid, such as an implicit domain's sampled points, has no grid to map from: its input must already be
        # at the collocation points.
        self._mapper: GridCollocationMapper | None = None
        self._points_are_grid_nodes = False
        grid_axes = geometry_grid_axes(self.problem.geometry)
        if grid_axes is not None:
            self._mapper = GridCollocationMapper(
                collocation_points=collocation_points,
                grid_shape=self._output_spatial_shape,
                grid_axes=grid_axes,
            )
            grid_nodes = np.stack([g.ravel() for g in np.meshgrid(*grid_axes, indexing="ij")], axis=1)
            self._points_are_grid_nodes = points_are_grid_nodes(collocation_points, grid_nodes)
        self._measure = self._collocation_measure()
        if self.llf_augmentation:
            self._llf_sigma_eff = self._compute_llf_sigma_eff()

        if self._neighborhood_builder is not None:
            self._neighborhood_builder.build_neighborhood_structure()
        else:
            self._build_neighborhood_structure()

        if self._boundary_handler is not None:
            self._boundary_handler.neighborhoods = self.neighborhoods

        # Before the Taylor matrices are built, since this adds points to the neighbourhoods
        if self._use_ghost_nodes:
            if self._boundary_handler is not None:
                # By each point's own type, so with mixed conditions a wall is mirrored and a Dirichlet exit is not.
                self._boundary_handler.apply_ghost_nodes_to_neighborhoods(
                    bc_type_for_point=self._get_bc_type_for_point,
                )
            else:
                self._apply_ghost_nodes_to_neighborhoods()
        elif self._use_local_coordinate_rotation:
            if self._boundary_handler is not None:
                self._boundary_handler.apply_local_coordinate_rotation()
            else:
                self._apply_local_coordinate_rotation()

        # Which rows a point enters, for the sparse Jacobian
        if self._neighborhood_builder is not None:
            self._neighborhood_builder.build_reverse_neighborhoods()
        else:
            self._build_reverse_neighborhoods()

        if self._neighborhood_builder is not None:
            self._neighborhood_builder.build_taylor_matrices()
        else:
            self._build_taylor_matrices()

        self._joint_socp_stencils = None
        if isinstance(stencil, JointSOCP):
            from mfgarchon.alg.numerical.gfdm_components.joint_socp import (
                PrecomputedJointSocpStencils,
            )

            interior_indices = np.setdiff1d(np.arange(self.n_points), self.boundary_indices)
            self._joint_socp_stencils = PrecomputedJointSocpStencils(
                points=self.collocation_points,
                interior_indices=interior_indices,
                delta=delta,
                neighborhoods=self.neighborhoods,
                cone_constant_C=8.0,
                eps_pos=0.0,
                # C_max = C, so the C-bisection never steps here: a step needs C * cone_constant_C_growth <= C_max.
                cone_constant_C_max=8.0,
                # The relaxed SOCP's rows carry slack on the M-matrix or the cone constraint, so they are not the
                # weights this construction names: they are taken only when the caller opts in, and reported.
                use_relaxed_fallback=stencil.allow_relaxed_rows,
                lambda_M=1.0e4,
                lambda_C=1.0e4,
                max_stencil_enlargements=stencil.max_stencil_enlargements,
                enlargement_step=stencil.enlargement_step,
                # The filter the neighbourhoods were built with, so that enlarging a stencil does not add back a
                # neighbour across a wall
                obstacle_sdf=obstacle_sdf,
                visibility_samples=visibility_samples,
                visibility_margin=visibility_margin,
            )
            stencils = self._joint_socp_stencils
            stats = stencils.stats
            if stencils.unplaced_rows:
                raise ValueError(_joint_socp_refusal(stencils.unplaced_rows, self.collocation_points))
            relax_C_msg = (
                f"; {stats['n_relaxed_C']} C-relaxed (max C={stats['max_achieved_C']:.2f})"
                if stats.get("n_relaxed_C", 0) > 0
                else ""
            )
            enlarge_msg = (
                f"; {stats['n_enlarged']} via adaptive enlargement "
                f"(max {stats['max_enlargement_steps']} steps, Issue #1106)"
                if stats.get("n_enlarged", 0) > 0
                else ""
            )
            logger.info(
                f"Precomputed joint SOCP stencils: feasible {stats['n_feasible']}/"
                f"{stats['n_interior']} interior "
                f"({stats['n_fast_path']} via Wendland-LSQ fast-path, "
                f"{stats['n_socp']} via CLARABEL SOCP{relax_C_msg}{enlarge_msg}); "
                f"{len(stencils.relaxed_rows)} relaxed, in {stats['time_ms']:.1f}ms"
            )
            if stencils.relaxed_rows:
                rows = sorted(stencils.relaxed_rows)
                logger.warning(
                    f"HJBGFDMSolver(stencil=JointSOCP(allow_relaxed_rows=True)): {len(rows)} interior row(s) use "
                    f"relaxed-SOCP weights, max eps_M = {stats['max_eps_M']:.4g}. They carry slack on the M-matrix or "
                    f"the cone constraint, so they are not monotone and are not counted as feasible (#1689). Rows, "
                    f"first 10: {rows[:10]}."
                )

        # The positive Laplacian rows and the guarded fans of the interior nodes, each admitted by its certificate, read
        # by HJBHowardSolver(discretisation="guarded_fan").
        self._positive_qp_fan: PositiveQPFanOperator | None = None
        if isinstance(stencil, PositiveQPFan):
            faces, reflecting = self._positive_qp_fan_closure()
            interior_indices = np.setdiff1d(np.arange(self.n_points), self.boundary_indices)
            self._positive_qp_fan = PositiveQPFanOperator(
                self.collocation_points,
                interior_indices,
                stencil,
                obstacle_sdf=obstacle_sdf,
                visibility_samples=visibility_samples,
                visibility_margin=visibility_margin,
                reflecting_faces=faces,
                reflecting_nodes=reflecting,
            )
            self._positive_qp_fan_faces = faces
            logger.info(f"PositiveQPFan: {len(interior_indices)} interior rows, {self._positive_qp_fan.report}")

        # Built at the first use
        self._D_grad: list | None = None
        self._D_lap: Any | None = None
        self._cached_derivative_weights: dict | None = None

    def _refuse_outside_positive_qp_fan_scope(self) -> None:
        """Refuse what ``PositiveQPFan`` cannot make monotone. A geometry with a periodic axis is refused here: its
        closure is built for the faces of a box, and a periodic axis has none, so the boundary loop of
        `_positive_qp_fan_closure` would find nothing to refuse."""
        from mfgarchon.core.hamiltonian import QuadraticControlCost, why_the_cost_is_not_the_hamiltonians

        head = "HJBGFDMSolver(stencil=PositiveQPFan(...))"
        if self.dimension != 2:
            raise ValueError(
                f"{head} is two-dimensional: its fan is angular, and this cloud has dimension {self.dimension} (#1689). "
                "Use stencil=JointSOCP()."
            )
        periodic = sorted(periodic_axes(self.problem.geometry))
        if periodic:
            raise ValueError(
                f"{head}: {type(self.problem.geometry).__name__} declares axes {periodic} periodic, and the scheme closes "
                "the faces of a box, not a periodic face (#2713)."
            )
        if self.inner_solver != "howard":
            raise ValueError(
                f"{head} needs inner_solver='howard': its policy is Howard's exact argmin over each node's fan "
                f"sectors, and inner_solver is {self.inner_solver!r} (#1689)."
            )
        hamiltonian = getattr(self.problem, "hamiltonian_class", None)
        control_cost = getattr(hamiltonian, "control_cost", None)
        # The fan's policy is read from the cost, which stands for the Hamiltonian only as the library ships both.
        why = why_the_cost_is_not_the_hamiltonians(hamiltonian, cost=QuadraticControlCost)
        if why is not None:
            raise ValueError(
                f"{head} needs a SeparableHamiltonian with a QuadraticControlCost as the library ships them: its exact "
                f"sector argmin is the projection a quadratic cost makes it, and its policy and Lagrangian are read from "
                f"the cost; this problem's Hamiltonian is {type(hamiltonian).__name__} with {type(control_cost).__name__}, "
                f"which is not ({why}) (#1689, #2901). Use stencil=JointSOCP() with inner_solver='newton'."
            )

    def _positive_qp_fan_closure(self) -> tuple[dict[tuple[float, ...], float], np.ndarray]:
        """How ``PositiveQPFan`` closes the boundary: the reflecting faces of the box, each an outward normal mapped
        to its offset (`PositiveQPFanOperator`'s ``reflecting_faces``), and the boundary points that take
        value-copy rows.

        Each boundary point's classified condition decides, with no BC value evaluated beyond a stored datum: a
        Dirichlet point takes its Dirichlet row; a reflecting one -- no-flux, or Neumann, with a datum
        `bc_utils._describe_bc_value` calls zero -- takes the value-copy row to its nearest interior node, and its
        box face reflects. A point several faces share takes the condition the boundary owner's corner rule gives
        it (priority, then a Dirichlet condition before another), so a corner of a Dirichlet face whose neighbour
        outranks it takes a value-copy row. A GFDM normal-gradient row is never installed: at taylor_order 2 it has
        mixed signs.

        Refused by name: a no-flux or Neumann datum not verifiably 0 (a nonzero, complex, callable or unrecognised
        value); a Robin face; a reflecting point on a boundary read from ``domain_sdf`` or off the axis-aligned
        faces of the box; and a face whose points off its corners carry both a Dirichlet and a reflecting condition
        (a door).

        Run at construction, before the operator is built, and by HJBHowardSolver(discretisation="guarded_fan") at
        each step, before it reads the BC rows it installs: a BC adopted after construction whose reflecting faces,
        or whose value-copy points, are not the ones the operator was built with is refused."""
        head = "HJBGFDMSolver(stencil=PositiveQPFan(...))"
        reflecting_types = (BCType.NO_FLUX, BCType.NEUMANN)
        refused: list[tuple[int, str]] = []
        reflecting: list[int] = []
        conditions: dict[tuple[int, int], set[str]] = {}
        bounds = self._get_domain_bounds_for_detection()
        on_sdf = (
            isinstance(self.boundary_conditions, BoundaryConditions) and self.boundary_conditions.domain_sdf is not None
        )
        for i, bc_enum, segment, _ in self._classified_boundary_points():
            point = self.collocation_points[i]
            faces = (
                []
                if bounds is None
                else [
                    (axis, side)
                    for axis, (low, high) in enumerate(bounds)
                    for side, bound in ((0, low), (1, high))
                    if abs(point[axis] - bound) < BOUNDARY_TOL
                ]
            )
            if bc_enum == BCType.DIRICHLET:
                kind = "dirichlet"
            elif bc_enum in reflecting_types:
                # HJB-GFDM writes NEUMANN and NO_FLUX as one row with the segment's datum (`_bc_row`), so both are read,
                # zero as the library's one owner of that question calls it.
                value = getattr(segment, "value", 0.0) if segment is not None else 0.0
                if _describe_bc_value(value) is not None:
                    refused.append(
                        (
                            i,
                            f"a {bc_enum.value} datum not verifiably 0 ({value!r}): only g = 0 reflects, the affine "
                            "correction b_N(g) is not ported",
                        )
                    )
                    continue
                if on_sdf:
                    refused.append(
                        (
                            i,
                            "a reflecting point on a boundary read from domain_sdf, whose mirror across the tangent plane "
                            "of the SDF's gradient is not ported (#2675)",
                        )
                    )
                    continue
                if not faces:
                    refused.append((i, "a reflecting point off the axis-aligned faces of the box"))
                    continue
                kind = "reflecting"
                reflecting.append(i)
            else:
                refused.append(
                    (i, f"a {getattr(bc_enum, 'value', bc_enum)} condition, which the scheme has no row for")
                )
                continue
            if len(faces) == 1:
                conditions.setdefault(faces[0], set()).add(kind)
        doors = sorted(face for face, kinds in conditions.items() if len(kinds) > 1)
        if refused or doors:
            shown = "; ".join(
                f"{i} at {np.round(self.collocation_points[i], 6).tolist()}: {why}" for i, why in refused[:10]
            )
            door = (
                f" These faces carry both a Dirichlet and a reflecting condition: {doors} (axis, 0 = min / 1 = max), a "
                "door, for which exp09's reflected candidate pool and its images at junctions are not ported."
                if doors
                else ""
            )
            raise ValueError(
                f"{head}: {len(refused)} boundary point(s) the scheme cannot close (#1689 R-D3)"
                + (f". First 10: {shown}." if refused else ".")
                + door
                + " It closes Dirichlet faces and homogeneous reflecting faces (no-flux, or Neumann with g = 0) of "
                "an axis-aligned box, in any combination of whole faces. stencil=JointSOCP() runs such a "
                "problem, with monotone interior rows only."
            )
        faces_reflecting = {
            _outward_normal(axis, side, len(bounds)): float(-bounds[axis][0] if side == 0 else bounds[axis][1])
            for (axis, side), kinds in sorted(conditions.items())
            if kinds == {"reflecting"}
        }
        built = getattr(self, "_positive_qp_fan_faces", None)
        if built is not None and faces_reflecting != built:
            raise ValueError(
                f"{head}: the boundary conditions now reflect on the faces {sorted(faces_reflecting)} (outward normals), "
                f"and the operator's mirror rows were built for {sorted(built)} at construction (#1689). Build the "
                "solver on the boundary conditions it solves with."
            )
        fan = getattr(self, "_positive_qp_fan", None)
        if fan is not None and set(reflecting) != set(fan.copy_rows):
            moved = sorted(set(reflecting) ^ set(fan.copy_rows))
            raise ValueError(
                f"{head}: the boundary conditions now give {len(moved)} boundary point(s) another row than the operator "
                f"was built with -- a value-copy row where it had a Dirichlet row, or the reverse -- first 10 {moved[:10]} "
                "(#1689). Build the solver on the boundary conditions it solves with."
            )
        return faces_reflecting, np.asarray(reflecting, dtype=int)

    def _positive_qp_fan_bc_rows(self, time_idx: int) -> dict[int, tuple[np.ndarray, float]]:
        """``PositiveQPFan``'s boundary rows ``{i: (row_coeffs, bc_target)}`` for HJBHowardSolver: a Dirichlet point's
        value-form row (`_bc_row_for_point`, as `_value_form_bc_rows` builds it), and a reflecting point's
        value-copy row ``u_b - u_j = 0`` to its nearest interior node (`PositiveQPFanOperator.copy_rows`). A point
        whose PDE row `_keeps_pde_row` keeps gets none, as in `_value_form_bc_rows`."""
        n = self.n_points
        current_time = time_idx * (self.problem.T / self.problem.Nt)
        copy_rows = self._positive_qp_fan.copy_rows
        rows: dict[int, tuple[np.ndarray, float]] = {}
        for i, bc_enum, segment, normal in self._classified_boundary_points():
            if self._keeps_pde_row(i, bc_enum):
                continue
            if i in copy_rows:
                row = np.zeros(n)
                row[i], row[copy_rows[i]] = 1.0, -1.0
                rows[i] = (row, 0.0)
            elif bc_enum == BCType.DIRICHLET:
                rows[i] = self._bc_row_for_point(i, bc_enum, segment, normal, self.dimension, n, current_time)
            else:
                raise ValueError(
                    f"HJBGFDMSolver(stencil=PositiveQPFan(...)): boundary point {i} has a {bc_enum} condition "
                    "and no value-copy row; the scheme writes no other row for it (#1689). `_positive_qp_fan_closure` "
                    "refuses such a BC first."
                )
        return rows

    def _compute_n_spatial_grid_points(self) -> int:
        """The number of the grid's nodes."""
        grid_shape = self.problem.geometry.get_grid_shape()
        return int(np.prod(grid_shape))

    def _get_boundary_condition_property(self, property_name: str) -> Any:
        """A property of the boundary conditions, or None where there is no condition, no such property, or mixed
        conditions have no single value for it.
        """
        if self.boundary_conditions is None:
            return None

        try:
            return getattr(self.boundary_conditions, property_name)
        except AttributeError:
            return None
        except ValueError:
            # Mixed conditions: each point is read by its own segment instead.
            if not getattr(self, "_mixed_bc_warned", False):
                logger.info(
                    f"Mixed BC detected: '{property_name}' is not uniform. "
                    f"Per-point BC types will be applied (DIRICHLET at exits, NEUMANN at walls)."
                )
                self._mixed_bc_warned = True
            return None

    def _get_bc_type_for_point(self, point_idx: int) -> str:
        """The type of the condition at a boundary point: the BCType's value in lower case, but "neumann" for a NO_FLUX
        segment of a mixed condition.

        Mixed conditions are read from the segments `_preclassify_boundary_points` matched, and a uniform condition
        from ``_bc_config``. A point with no matched segment is refused, not given the default condition: every
        boundary point is matched at construction, so one without a segment entered ``boundary_indices`` after
        that.
        """
        try:
            is_mixed = self.boundary_conditions.is_mixed
        except AttributeError:
            is_mixed = False

        if is_mixed:
            try:
                segment = self._bc_segment_per_point[point_idx]
            except (AttributeError, KeyError) as exc:
                raise ValueError(
                    f"_get_bc_type_for_point({point_idx}): point not in pre-classified "
                    f"table. boundary_indices was likely mutated after solver __init__, "
                    f"or this method was called before HJBGFDMSolver.__init__ completed. "
                    f"Pre-classified count: "
                    f"{len(getattr(self, '_bc_segment_per_point', {}))}/"
                    f"{len(self.boundary_indices)}."
                ) from exc
            if segment.bc_type == BCType.DIRICHLET:
                return "dirichlet"
            if segment.bc_type in (BCType.NEUMANN, BCType.NO_FLUX):
                return "neumann"
            return segment.bc_type.value.lower()

        bc_type = self._bc_config.get("type") if self._bc_config else None
        if bc_type is None:
            raise ValueError(
                "BC type required but not specified in config (uniform BC path). "
                "Provide boundary_conditions= when constructing HJBGFDMSolver."
            )
        return bc_type

    def _refresh_boundary_conditions_if_changed(self) -> None:
        """Take up the problem's boundary conditions where they changed since the last solve.

        On a geometry that declares none, the components' ``boundary_conditions`` can be given after this solver is
        built. A condition passed to the constructor stays.
        """
        if not self._bc_from_geometry:
            return
        live_bc = self.get_boundary_conditions()
        if live_bc is None or live_bc is self.boundary_conditions:
            return
        self.boundary_conditions = live_bc
        # create_bc_config reads the handler's own reference. The normals are the geometry's, and stay.
        self._boundary_handler.boundary_conditions = live_bc
        self._bc_config = self._boundary_handler.create_bc_config()
        self._preclassify_boundary_points()

    def _preclassify_boundary_points(self) -> None:
        """Match every boundary point to its segment, its face and its normal, under mixed conditions.

        - ``self._bc_face_per_point[i]``: the BoundaryFace the point lies on.
        - ``self._bc_segment_per_point[i]``: the BCSegment that applies to ``i``.
        - ``self._bc_normal_per_point[i]``: the outward unit normal the owner gives with that face: the face's own
          where the faces are read from a box, the SDF's normal at the point where they are read from
          ``domain_sdf`` (``BoundaryConditions.face_segments_at_point``).

        A point on no face, or that no segment holds, is an error here and not a zero Jacobian row found during the
        solve. A uniform condition needs no match.
        """
        self._bc_face_per_point: dict[int, BoundaryFace] = {}
        self._bc_segment_per_point: dict[int, BCSegment] = {}
        self._bc_normal_per_point: dict[int, np.ndarray] = {}

        if len(self.boundary_indices) == 0 or self.boundary_conditions is None:
            return
        try:
            is_mixed = self.boundary_conditions.is_mixed
        except AttributeError:
            return
        if not is_mixed:
            return

        # The owner decides each point, on the problem's geometry and at GFDM's BOUNDARY_TOL: collocation generators may
        # place a boundary point within it of the wall rather than on it (SDF-clipped points), which the owner's default
        # SDF_BOUNDARY_TOL would read as interior. The equivalence is GFDM's own row.
        geometry = self.problem.geometry
        bc = self.boundary_conditions
        unmatched: list[tuple[int, np.ndarray, str]] = []

        for i in self.boundary_indices:
            i = int(i)
            point = self.collocation_points[i]
            try:
                readings = bc.face_segments_at_point(
                    point, geometry=geometry, tolerance=BOUNDARY_TOL, equivalent=_same_bc_row
                )
                if not readings:
                    unmatched.append((i, point, "on no face the boundary owner reads for this BC"))
                    continue
                segment = bc.segment_for_point(
                    point, geometry=geometry, tolerance=BOUNDARY_TOL, equivalent=_same_bc_row
                )
            except (ValueError, TypeError, NotImplementedError) as exc:
                # The owner refuses with ValueError, a region_name segment it cannot read at the point included
                # (`region_name_holds_point`); TypeError and NotImplementedError are for a geometry or a value the point
                # readers cannot handle.
                unmatched.append((i, point, f"refused by the boundary owner: {exc}"))
                continue
            # The normal at a corner: the first face, in face order, whose segment at the point writes the row the
            # point's segment writes. The point's segment is one of the readings, so one matches. The owner gives the
            # normal with the face, so on a curved domain_sdf it is the SDF's, not the face axis.
            face, normal = next((f, n) for f, seg, n in readings if _same_bc_row(seg, segment))

            self._bc_face_per_point[i] = face
            self._bc_segment_per_point[i] = segment
            self._bc_normal_per_point[i] = normal

        if unmatched:
            lines = [
                f"HJBGFDMSolver: BC pre-classification failed for "
                f"{len(unmatched)}/{len(self.boundary_indices)} boundary points.",
                "",
                "Common causes:",
                f"  1. The point lies on no face the boundary owner reads for this BC: more than {BOUNDARY_TOL:.0e} "
                "from every face of its box (domain_bounds, or the geometry's bounds when the BC has neither bounds "
                "nor domain_sdf), or off the boundary its own domain_sdf describes. A BC whose domain_sdf is an "
                "obstacle's needs domain_bounds for the outer box.",
                "  2. The boundary owner refuses the point: the reason is on its line below.",
                "",
                "Unmatched points (first 5):",
            ]
            for i, point, reason in unmatched[:5]:
                lines.append(f"  pt {i} at {point.tolist()}: {reason}")
            if len(unmatched) > 5:
                lines.append(f"  ... and {len(unmatched) - 5} more")
            raise ValueError("\n".join(lines))
        # A segment that governs none of these points has its condition dropped unless it writes the same row as each
        # segment that outranks it where it is held -- or, held nowhere, as every segment read; the owner refuses it by
        # name, reading these points as GFDM read them.
        bc.refuse_segments_governing_no_point(
            [(self.collocation_points[i], None, segment) for i, segment in self._bc_segment_per_point.items()],
            type(self).__name__,
            f"its {len(self.boundary_indices)} boundary collocation points",
            geometry=geometry,
            tolerance=BOUNDARY_TOL,
            equivalent=_same_bc_row,
        )

    def _detect_boundary_indices(self, collocation_points: np.ndarray) -> np.ndarray:
        """The indices of the points within BOUNDARY_TOL of a face of the collocation domain's box, its periodic axes
        left out. Empty where the geometry gives no bounds.

        Args:
            collocation_points: The points, shape (N, d)
        """
        bounds = self._get_domain_bounds_for_detection()
        if bounds is None or len(bounds) == 0:
            return np.array([], dtype=int)

        # A periodic axis has no boundary: its two faces are the same place, so a point on one is an interior point of
        # the torus.
        periodic_dims = self._periodic_dims_for_detection()

        tol = BOUNDARY_TOL
        boundary_mask = np.zeros(len(collocation_points), dtype=bool)

        for d, (d_min, d_max) in enumerate(bounds):
            if d in periodic_dims:
                continue
            if d < collocation_points.shape[1]:
                at_min = np.abs(collocation_points[:, d] - d_min) < tol
                at_max = np.abs(collocation_points[:, d] - d_max) < tol
                boundary_mask |= at_min | at_max

        return np.where(boundary_mask)[0]

    def _periodic_dims_for_detection(self) -> tuple[int, ...]:
        """Which axes are periodic, by the geometry that gives the bounds and from which the operator's periodic wrap
        is built, so that none of the three can disagree.
        """
        return tuple(sorted(periodic_axes(self._collocation_geometry)))

    def _refuse_collocation_topology_disagreeing_with_problem(self) -> None:
        """Refuse a `collocation_geometry` whose periodic axes are not the problem's.

        A periodic axis and a wall on that axis are different problems. Taken together they would be solved with
        neither: a periodic problem on a non-periodic collocation domain has no wrap, and a problem with a wall on
        a periodic one has no boundary row there.
        """
        if self._collocation_geometry is self.problem.geometry:
            return

        if not isinstance(self.problem.geometry, SupportsPeriodic):
            return  # the problem's geometry states no topology
        collocation_periodic = self._periodic_dims_for_detection()
        problem_periodic = tuple(sorted(periodic_axes(self.problem.geometry)))
        if set(collocation_periodic) != set(problem_periodic):
            raise ValueError(
                f"collocation_geometry declares periodic axes {collocation_periodic or '()'} while the "
                f"problem's geometry declares {problem_periodic or '()'}. A periodic axis has no "
                f"boundary and a wall is a boundary, so these describe different problems and the "
                f"solver cannot honour both. Pass a collocation_geometry whose periodic_dims match "
                f"the problem's geometry, or omit it and the problem's own geometry is used."
            )

    def _get_domain_bounds_for_detection(self) -> list[tuple[float, float]] | None:
        """The box of the collocation domain, in which the points are classified, or None where it gives no bounds. It
        is read from the object `_periodic_dims_for_detection` reads.
        """
        try:
            geom = self._collocation_geometry
            if geom is not None:
                try:
                    bounds_result = geom.get_bounds()
                    if bounds_result is not None:
                        min_coords, max_coords = bounds_result
                        return [(float(min_coords[d]), float(max_coords[d])) for d in range(len(min_coords))]
                except AttributeError:
                    pass
                try:
                    return list(geom.bounds)
                except AttributeError:
                    pass
        except AttributeError:
            pass
        return None

    def _get_domain_bounds(self) -> list[tuple[float, float]]:
        """The box of the problem's geometry, or the extent of the points where it gives no bounds:
        ``[(min, max), ...]``.
        """
        try:
            geom = self.problem.geometry
            if geom is not None:
                try:
                    bounds_result = geom.get_bounds()
                    if bounds_result is not None:
                        min_coords, max_coords = bounds_result
                        return [(float(min_coords[d]), float(max_coords[d])) for d in range(len(min_coords))]
                except AttributeError:
                    pass
                try:
                    return list(geom.bounds)
                except AttributeError:
                    pass
        except AttributeError:
            pass

        mins = self.collocation_points.min(axis=0)
        maxs = self.collocation_points.max(axis=0)
        return list(zip(mins.astype(float).tolist(), maxs.astype(float).tolist(), strict=True))

    def _get_domain_sdf(self) -> callable | None:
        """The geometry's signed distance function, or None."""
        try:
            return self.problem.geometry.sdf
        except AttributeError:
            return None

    def _compute_domain_volume(self) -> float:
        """The volume of the domain's box."""
        try:
            return self._domain_volume
        except AttributeError:
            pass

        bounds = self.domain_bounds
        volume = 1.0
        for d_min, d_max in bounds:
            volume *= d_max - d_min

        self._domain_volume = volume
        return volume

    def _compute_gradient_at_point(self, u_values: np.ndarray, point_idx: int) -> np.ndarray:
        """
        ∇u at one point. Nothing calls it, and it raises KeyError: no builder writes the ``weights`` it reads.

        Args:
            u_values: u at the points, shape (N,)
            point_idx: The point's index
        """
        neighborhood = self.neighborhoods[point_idx]
        neighbor_indices = neighborhood["indices"]

        weights = neighborhood["weights"]

        # Columns 1 to d are the first derivatives: [u, u_x, u_y, u_xx, u_xy, u_yy, ...] in 2-D
        grad_weights = weights[:, 1 : 1 + self.dimension]

        # The wind-dependent rule needs this gradient, so it cannot choose the ghosts' values here: they are the
        # mirrors'.
        if self._use_ghost_nodes and self._boundary_handler is not None:
            ghost_to_mirror = {}
            for ghost_info in self._boundary_handler.ghost_node_map.values():
                ghost_to_mirror.update(ghost_info["ghost_to_mirror"])

            u_neighbors_list = []
            for idx in neighbor_indices:
                if idx < 0:
                    mirror_idx = ghost_to_mirror.get(int(idx))
                    u_neighbors_list.append(u_values[mirror_idx] if mirror_idx is not None else 0.0)
                else:
                    u_neighbors_list.append(u_values[int(idx)])
            u_neighbors = np.array(u_neighbors_list)
        else:
            u_neighbors = u_values[neighbor_indices]

        grad_u = grad_weights.T @ u_neighbors

        return grad_u

    def _build_differentiation_matrices(self) -> None:
        """
        Build the sparse matrices of the gradient and the Laplacian over the cloud: ``D_grad[d] @ u`` and
        ``D_lap @ u``.

        A row holds the weights of the point's real neighbours, and closes on minus their sum, so it is 0 on a
        constant. On a periodic axis a neighbour can enter twice, once a stencil reaches past half the period: the row
        then keeps one image's weight while the sum has both, and it is not 0 on a constant. The weights of ghost
        neighbours are left out, so a ghost counts as the point itself and not as its mirror (#3085). A point with no
        stencil has a zero row.
        """
        from scipy.sparse import lil_matrix

        n = self.n_points
        d = self.dimension

        D_grad_lil = [lil_matrix((n, n)) for _ in range(d)]
        D_lap_lil = lil_matrix((n, n))

        lcr_boundary_set = set()
        if self._use_local_coordinate_rotation and self._boundary_handler is not None:
            lcr_boundary_set = set(self._boundary_handler.boundary_rotations.keys())

        for i in range(n):
            if i in lcr_boundary_set:
                if self._neighborhood_builder is not None:
                    boundary_rotations = self._boundary_handler.boundary_rotations if self._boundary_handler else None
                    weights = self._neighborhood_builder.compute_derivative_weights_from_taylor(i, boundary_rotations)
                else:
                    weights = self._compute_derivative_weights_from_taylor(i)
            else:
                # The builder's weights, since its neighbourhoods are the ones the solver reads and may be enlarged;
                # where the stencil is the operator's own, they are the operator's.
                if self._neighborhood_builder is not None:
                    weights = self._neighborhood_builder.compute_derivative_weights_from_taylor(i)
                    if weights is None:
                        weights = self._gfdm_operator.get_derivative_weights(i)
                else:
                    weights = self._gfdm_operator.get_derivative_weights(i)

            if weights is None:
                continue

            neighbor_indices = weights["neighbor_indices"]
            grad_weights = weights["grad_weights"]  # (d, n_neighbors)
            lap_weights = weights["lap_weights"]  # (n_neighbors,)

            # The joint SOCP's weights at the interior nodes. A boundary node keeps the least-squares weights, and its
            # row is replaced by its BC row before any solve reads it.
            if self._joint_socp_stencils is not None and self._joint_socp_stencils.has_stencil(i):
                socp_weights = self._joint_socp_stencils.get_weights_dict(i)
                if socp_weights is not None:
                    # The weights come with their own neighbours, which enlargement may have added to.
                    neighbor_indices = socp_weights["neighbor_indices"]
                    lap_weights = socp_weights["lap_weights"]
                    grad_weights = socp_weights["grad_weights"]
                    assert grad_weights.shape[1] == len(neighbor_indices) == len(lap_weights), (
                        f"JointSOCP stencil weight/index length mismatch at point {i}: "
                        f"grad {grad_weights.shape}, lap {len(lap_weights)}, "
                        f"neighbors {len(neighbor_indices)} (Issue #1106 enlargement contract)"
                    )

            for dim in range(d):
                real_grad_sum = 0.0
                for k, j in enumerate(neighbor_indices):
                    if j >= 0:
                        D_grad_lil[dim][i, j] = grad_weights[dim, k]
                        real_grad_sum += grad_weights[dim, k]
                center_weight = -real_grad_sum
                D_grad_lil[dim][i, i] += center_weight

            real_lap_sum = 0.0
            for k, j in enumerate(neighbor_indices):
                if j >= 0:
                    D_lap_lil[i, j] = lap_weights[k]
                    real_lap_sum += lap_weights[k]
            D_lap_lil[i, i] += -real_lap_sum

        self._D_grad = [D.tocsr() for D in D_grad_lil]
        self._D_lap = D_lap_lil.tocsr()

    def _compute_derivatives_vectorized(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        The gradient and the Laplacian at every point, by the differentiation matrices.

        Args:
            u: The values at the points, shape (N,)

        Returns:
            The gradient, shape (N, d), and the Laplacian, shape (N,)
        """
        if self._D_grad is None:
            self._build_differentiation_matrices()

        grad_u = np.column_stack([D @ u for D in self._D_grad])
        lap_u = self._D_lap @ u

        return grad_u, lap_u

    def approximate_derivatives(self, u_values: np.ndarray, point_idx: int) -> dict[tuple[int, ...], float]:
        """
        The derivatives at one point, ``{multi-index: value}``. Under ghosts or JointSOCP they are of this solver's
        stencil; otherwise they are the operator's own fit, which knows neither the rotation nor an enlarged stencil.

        Args:
            u_values: The values at the points, shape (N,)
            point_idx: The point's index

        Returns:
            The derivatives, or {} where the point has no stencil. Under JointSOCP the gradient and the Laplacian of
            an interior point are its weights', and the second derivatives are shifted equally so that their trace is
            that Laplacian.
        """
        self._current_point_idx = point_idx

        neighborhood = self.neighborhoods[point_idx]
        has_ghost = neighborhood.get("has_ghost", False)

        # The operator's own fit, where there are no ghosts and no joint SOCP weights
        if not isinstance(self.stencil, JointSOCP) and not has_ghost:
            return self._gfdm_operator.approximate_derivatives_at_point(u_values, point_idx)

        # This solver's fit, for ghosts and under JointSOCP
        if self.taylor_matrices[point_idx] is None:
            return {}

        taylor_data = self.taylor_matrices[point_idx]

        neighbor_indices = neighborhood["indices"]
        u_center = u_values[point_idx]

        if self._use_ghost_nodes:
            if self._boundary_handler is not None:
                u_neighbors = self._boundary_handler.get_values_with_ghosts(
                    u_values, neighbor_indices, point_idx=point_idx
                )
            else:
                u_neighbors = self._get_values_with_ghosts(u_values, neighbor_indices, point_idx=point_idx)
        else:
            # A neighbour outside the cloud, at a Neumann or no-flux point, takes the point's own value.
            u_neighbors = np.array([u_values[idx] if idx >= 0 else u_center for idx in neighbor_indices])  # type: ignore[attr-defined]

        u_neighbors = np.array(u_neighbors)  # type: ignore[assignment]

        # u(x_j) - u(x_0), the fit's right-hand side. A ghost with the centre's value gives 0.
        b = u_neighbors - u_center

        if taylor_data.get("use_svd", False):  # type: ignore[attr-defined]
            sqrt_W = taylor_data["sqrt_W"]
            U = taylor_data["U"]
            S = taylor_data["S"]
            Vt = taylor_data["Vt"]

            Wb = sqrt_W @ b

            # x = V S^{-1} U^T W^{1/2} b
            UT_Wb = U.T @ Wb
            S_inv_UT_Wb = UT_Wb / S
            derivative_coeffs = Vt.T @ S_inv_UT_Wb

        elif taylor_data.get("use_qr", False):  # type: ignore[attr-defined]
            sqrt_W = taylor_data["sqrt_W"]
            Q = taylor_data["Q"]
            R = taylor_data["R"]

            Wb = sqrt_W @ b
            QT_Wb = Q.T @ Wb

            try:
                derivative_coeffs = np.linalg.solve(R, QT_Wb)
            except np.linalg.LinAlgError:
                # R is singular: least squares on A
                A_matrix = taylor_data.get("A")  # type: ignore[attr-defined]
                if A_matrix is not None:
                    lstsq_result = lstsq(A_matrix, b)
                    derivative_coeffs = lstsq_result[0] if lstsq_result is not None else np.zeros(len(b))
                else:
                    derivative_coeffs = np.zeros(len(b))

        else:
            # Neither factorization was built: least squares on A, and not the normal equations, whose condition number
            # is the square.
            A_matrix = taylor_data.get("A")  # type: ignore[attr-defined]
            if A_matrix is not None:
                lstsq_result = lstsq(A_matrix, b)
                derivative_coeffs = lstsq_result[0] if lstsq_result is not None else np.zeros(len(b))
            else:
                derivative_coeffs = np.zeros(len(b))

        if derivative_coeffs is None:
            derivative_coeffs = np.zeros(len(self.multi_indices))

        derivatives = {}
        for k, beta in enumerate(self.multi_indices):
            derivatives[beta] = derivative_coeffs[k]

        # Back from the rotated axes
        if (
            self._use_local_coordinate_rotation
            and self._boundary_handler is not None
            and point_idx in self._boundary_handler.boundary_rotations
        ):
            derivatives = self._boundary_handler.rotate_derivatives_back(
                derivatives, self._boundary_handler.boundary_rotations[point_idx]
            )

        # The residual of a step under JointSOCP reads these derivatives, so the joint SOCP's weights replace the fit's
        # here. With the fit's, Newton would converge, if at all, to the root of the fit's discretization.
        if self._joint_socp_stencils is not None and self._joint_socp_stencils.has_stencil(point_idx):
            socp = self._joint_socp_stencils.get_weights_dict(point_idx)
            if socp is not None:
                L_w = socp["lap_weights"]  # (n_neighbors,)
                D_w = socp["grad_weights"]  # (d, n_neighbors)
                # On the stencil's own neighbours, which enlargement may have added to. The joint SOCP places interior
                # points only, so none is a ghost.
                socp_nbr = socp["neighbor_indices"]
                assert D_w.shape[1] == len(socp_nbr) == len(L_w), (
                    f"JointSOCP stencil weight/index length mismatch at point {point_idx}: "
                    f"grad {D_w.shape}, lap {len(L_w)}, neighbors {len(socp_nbr)} "
                    f"(Issue #1106 enlargement contract)"
                )
                b_socp = u_values[socp_nbr] - u_center
                for d in range(self.dimension):
                    beta = tuple(1 if k == d else 0 for k in range(self.dimension))
                    derivatives[beta] = float(D_w[d] @ b_socp)
                # The Laplacian, by an equal shift of the pure second derivatives. The mixed ones stay the fit's.
                target_lap = float(L_w @ b_socp)
                current_lap = sum(
                    float(derivatives.get(beta, 0.0))
                    for beta in self.multi_indices
                    if len(beta) == self.dimension and sum(beta) == 2 and max(beta) == 2
                )
                adjustment = (target_lap - current_lap) / self.dimension
                for d in range(self.dimension):
                    beta = tuple(2 if k == d else 0 for k in range(self.dimension))
                    if beta in derivatives:
                        derivatives[beta] = float(derivatives[beta]) + adjustment

        return derivatives

    def compute_all_derivatives(self, u: np.ndarray) -> dict[int, dict[tuple[int, ...], float]]:
        """
        `approximate_derivatives` at every point: ``{point: {multi-index: value}}``, with multi-indices such as (1,)
        and (2,) in 1-D and (1, 0), (0, 1), (2, 0) in 2-D.

        Args:
            u: The values at the points, shape (N,)
        """
        return {i: self.approximate_derivatives(u, i) for i in range(self.n_points)}

    def _approximate_all_derivatives_cached(self, u: np.ndarray) -> dict[int, dict[tuple[int, ...], float]]:
        """`approximate_derivatives` at every point, which one step's residual and Jacobian share."""
        all_derivs: dict[int, dict[tuple[int, ...], float]] = {}
        for i in range(self.n_points):
            all_derivs[i] = self.approximate_derivatives(u, i)
        return all_derivs

    def _compute_hjb_residual_hamiltonian(
        self,
        u_current: np.ndarray,
        u_n_plus_1: np.ndarray,
        m_n_plus_1: np.ndarray,
        grad_u: np.ndarray,
        lap_u: np.ndarray,
        H_class: Any,
        current_time: float,
        additive_source: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        The step's PDE residual at every point, in one call of the Hamiltonian (`assemble_hjb_residual`).

        Args:
            u_current: The iterate, shape (N,)
            u_n_plus_1: u at the next time level, shape (N,)
            m_n_plus_1: The density the step reads, shape (N,)
            grad_u: The iterate's gradient, shape (N, d)
            lap_u: The iterate's Laplacian, shape (N,)
            H_class: The Hamiltonian
            current_time: The step's time
            additive_source: What is added to H, shape (N,), or None

        Returns:
            The residual, shape (N,). The boundary rows are not in it.
        """
        dt = self.problem.T / self.problem.Nt
        u_t = (u_n_plus_1 - u_current) / dt
        # sigma and not D: a number, or one value per point
        sigma = self._sigma_for_assembly()
        return assemble_hjb_residual(
            H_class=H_class,
            x=self.collocation_points,
            m=m_n_plus_1,
            p=grad_u,
            lap_u=lap_u,
            volatility=sigma,
            t=current_time,
            u_t=u_t,
            additive_source=additive_source,
        )

    def _compute_hjb_jacobian_hamiltonian(
        self,
        grad_u: np.ndarray,
        m_n_plus_1: np.ndarray,
        H_class: Any,
        current_time: float,
    ):
        """
        The Jacobian of `_compute_hjb_residual_hamiltonian`,
        ``I/dt + sum_d diag(dH/dp_d) D_grad[d] - diag(sigma^2/2) D_lap``, in CSR.

        Args:
            grad_u: The iterate's gradient, shape (N, d)
            m_n_plus_1: The density the step reads, shape (N,)
            H_class: The Hamiltonian
            current_time: The step's time
        """
        if self._D_grad is None:
            self._build_differentiation_matrices()

        dt = self.problem.T / self.problem.Nt
        # sigma and not D: a number, or one value per point
        sigma = self._sigma_for_assembly()
        return assemble_hjb_jacobian_diag(
            H_class=H_class,
            x=self.collocation_points,
            m=m_n_plus_1,
            p=grad_u,
            volatility=sigma,
            t=current_time,
            dt=dt,
            D_grad=self._D_grad,
            D_lap=self._D_lap,
        )

    def _compute_hjb_residual_with_cache(
        self,
        u_current: np.ndarray,
        u_n_plus_1: np.ndarray,
        m_n_plus_1: np.ndarray,
        time_idx: int,
        cached_derivs: dict[int, dict[tuple[int, ...], float]],
        additive_source: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        The step's PDE residual point by point, through ``problem.H``: the path of JointSOCP's weights, and of a
        problem with no hamiltonian_class.
        """
        from mfgarchon.core.derivatives import from_multi_index_dict

        residual = np.zeros(self.n_points)
        dimension = self.problem.dimension
        dt = self.problem.T / self.problem.Nt
        u_t = (u_n_plus_1 - u_current) / dt

        for i in range(self.n_points):
            x_pos = self.collocation_points[i]
            derivs = cached_derivs[i]
            p_derivs = from_multi_index_dict(derivs, dimension=dimension)
            laplacian = p_derivs.laplacian or 0.0

            H = self.problem.H(i, m_n_plus_1[i], derivs=p_derivs, x_position=x_pos)

            if additive_source is not None:
                H = H + additive_source[i]

            sigma_val = self._get_volatility_value(i)
            diffusion_term = diffusion_from_volatility(sigma_val) * laplacian
            residual[i] = -u_t[i] + H - diffusion_term

        return residual

    def assemble_hjb_iteration_matrix(self, grad_u: np.ndarray):
        """The interior matrix of a Newton step at a given gradient,
        ``I/dt + Σ_d diag(∂H/∂p_d) D_grad[d] - diag(σ²/2) D_lap``, in CSR, to check whether it is an M-matrix.

        ∂H/∂p is taken at m = 0 and t = 0, so this is a solve's matrix only where ∂H/∂p depends on neither, as for
        a separable quadratic H. No solve calls it.

        Args:
            grad_u: The gradient, shape (N, d)
        """
        H_class = getattr(self.problem, "hamiltonian_class", None)
        if H_class is None:
            raise ValueError(
                "assemble_hjb_iteration_matrix requires problem.hamiltonian_class to derive "
                "∂H/∂p via the single-source assembler (Issue #1071)."
            )
        return self._compute_hjb_jacobian_hamiltonian(grad_u, np.zeros(self.n_points), H_class, 0.0)

    def _maybe_warn_dmp(self, u_current: np.ndarray) -> None:
        """Warn once where the drift is large enough that the assembled matrix may stop being an M-matrix, under
        ``JointSOCP(check_dmp=True)``. The solve is unchanged.

        A feasible joint SOCP row does not make ``I/dt - D L + α · D_grad`` an M-matrix: the drift term turns an
        off-diagonal positive once ``|α|`` exceeds ``D min_edge(L_ij / ‖D_grad_ij‖)``
        (:func:`critical_drift_for_dmp`). So the discrete maximum principle holds only where diffusion dominates.

        The drift is read from the iterate as ``|grad u| / lambda`` with the control cost's ``lambda``. That is the
        drift only where the Hamiltonian and its quadratic cost are as the library ships them
        (`why_the_drift_is_not_the_control_costs`); elsewhere the check is not run, and says so once (#2966).
        """
        if self._dmp_warned or not (isinstance(self.stencil, JointSOCP) and self.stencil.check_dmp):
            return
        from mfgarchon.utils.pde_coefficients import why_the_drift_is_not_the_control_costs

        hamiltonian = self.problem.hamiltonian_class
        why = why_the_drift_is_not_the_control_costs(hamiltonian)
        if why is not None:
            logger.warning(
                "DMP check not run (JointSOCP, Issue #1074): %s is not as the library ships it (%s), so no control "
                "cost's lambda is read and |grad u| / lambda is not known to be its drift (#2901). The solve is "
                "unaffected.",
                type(hamiltonian).__name__,
                why,
            )
            self._dmp_warned = True
            return
        # JointSOCP's per-point path does not build them.
        if self._D_grad is None or self._D_lap is None:
            self._build_differentiation_matrices()
        if self._dmp_alpha_crit is None:
            from mfgarchon.alg.numerical.gfdm_components.monotonicity_enforcer import critical_drift_for_dmp

            sigma = self._sigma_for_assembly()
            diffusion_coeff = (
                diffusion_from_volatility(sigma, kind="field")
                if isinstance(sigma, np.ndarray)
                else diffusion_from_volatility(sigma)
            )
            self._dmp_alpha_crit = critical_drift_for_dmp(
                self._D_lap, self._D_grad, diffusion_coeff, interior_indices=self.interior_indices
            )
        lambda_val = self._control_cost_lambda()
        grad = np.stack([self._D_grad[d] @ u_current for d in range(self.dimension)], axis=1)
        max_alpha = float(np.max(np.linalg.norm(grad, axis=1)) / lambda_val)
        if max_alpha > self._dmp_alpha_crit:
            logger.warning(
                "DMP not guaranteed (JointSOCP, Issue #1074): max|drift| = %.3g exceeds the "
                "assembled-M-matrix threshold alpha_crit = %.3g. Per-stencil SOCP feasibility does "
                "not imply an assembled M-matrix once |drift| > alpha_crit (advection-dominated); the "
                "discrete maximum principle holds only for |drift| <= alpha_crit.",
                max_alpha,
                self._dmp_alpha_crit,
            )
            self._dmp_warned = True

    def _compute_hjb_jacobian_sparse(
        self,
        u_current: np.ndarray,
        m_n_plus_1: np.ndarray,
        time_idx: int,
        cached_derivs: dict[int, dict[tuple[int, ...], float]],
    ):
        """The Jacobian of `_compute_hjb_residual_with_cache`, point by point, in CSR."""
        from scipy.sparse import lil_matrix

        from mfgarchon.core.derivatives import from_multi_index_dict, to_multi_index_dict

        n = self.n_points
        d = self.problem.dimension
        dt = self.problem.T / self.problem.Nt

        # The joint SOCP's weights where it placed the point, which `approximate_derivatives` gives the residual too,
        # and the operator's elsewhere.
        if self._cached_derivative_weights is None:
            self._cached_derivative_weights = [self._gfdm_operator.get_derivative_weights(i) for i in range(n)]
            if self._joint_socp_stencils is not None:
                for i in range(n):
                    if self._joint_socp_stencils.has_stencil(i):
                        socp_w = self._joint_socp_stencils.get_weights_dict(i)
                        if socp_w is not None:
                            self._cached_derivative_weights[i] = socp_w

        jacobian = lil_matrix((n, n))

        degenerate_rows: list[int] = []
        for i in range(n):
            weights = self._cached_derivative_weights[i]
            if weights is None:
                # No stencil at this point: an identity row, so that Newton can go on, reported after the loop.
                jacobian[i, i] = 1.0 / dt
                degenerate_rows.append(i)
                continue

            neighbor_indices = weights["neighbor_indices"]
            grad_weights = weights["grad_weights"]
            lap_weights = weights["lap_weights"]

            p_derivs = from_multi_index_dict(cached_derivs[i], dimension=d)

            dH_dp = self.problem.dH_dp(
                x_idx=i,
                m_at_x=m_n_plus_1[i],
                derivs=to_multi_index_dict(p_derivs),
                t_idx=time_idx,
                x_position=self.collocation_points[i],
            )
            if dH_dp is None:
                dH_dp = self._compute_dH_dp_fd(i, m_n_plus_1[i], p_derivs, time_idx)
            else:
                from mfgarchon.core.hamiltonian import checked_control

                dH_dp = checked_control(
                    dH_dp,
                    p_derivs.grad,
                    reader="HJBGFDMSolver._compute_hjb_jacobian_sparse",
                    source=self.problem.hamiltonian_class,
                    m=m_n_plus_1[i],
                    method="dp",
                )

            sigma_val = self._get_volatility_value(i)
            diffusion_coeff = diffusion_from_volatility(sigma_val)

            for k, j in enumerate(neighbor_indices):
                if j < 0:
                    continue  # a ghost
                val = np.dot(dH_dp, grad_weights[:, k]) - diffusion_coeff * lap_weights[k]
                jacobian[i, j] = val

            center_grad_weight = -np.sum(grad_weights, axis=1)
            center_lap_weight = -np.sum(lap_weights)
            jacobian[i, i] += np.dot(dH_dp, center_grad_weight) - diffusion_coeff * center_lap_weight
            jacobian[i, i] += 1.0 / dt

        if degenerate_rows:
            logger.warning(
                "HJBGFDMSolver: %d collocation point(s) have a degenerate stencil "
                "(singular Taylor matrix); used an identity Jacobian row there, which degrades "
                "Newton convergence at those points. Indices: %s%s",
                len(degenerate_rows),
                degenerate_rows[:10],
                "..." if len(degenerate_rows) > 10 else "",
            )
        return jacobian.tocsr()

    _BC_STR_TO_ENUM: ClassVar[dict[str, BCType]] = {
        "dirichlet": BCType.DIRICHLET,
        "neumann": BCType.NEUMANN,
        "no_flux": BCType.NO_FLUX,
        "robin": BCType.ROBIN,
    }

    def _classified_boundary_points(self):
        """``(i, bc_enum, segment, normal)`` for every boundary point, by `_classify_boundary_point`, in the order of
        ``self.boundary_indices``. No BC value is evaluated."""
        try:
            use_per_point_bc = self.boundary_conditions.is_mixed
        except AttributeError:
            use_per_point_bc = False
        global_bc_type = self._get_boundary_condition_property("type") if not use_per_point_bc else None
        legacy_normals = self._bc_config.get("normals", None) if not use_per_point_bc and self._bc_config else None
        for local_idx, i in enumerate(self.boundary_indices):
            i = int(i)
            yield (i, *self._classify_boundary_point(i, local_idx, use_per_point_bc, global_bc_type, legacy_normals))

    def _classify_boundary_point(self, i: int, local_idx: int, use_per_point_bc: bool, global_bc_type, legacy_normals):
        """``(bc_enum, segment, normal)`` of boundary point ``i``, for Newton's rows and Howard's alike.

        Mixed conditions are read from the maps `_preclassify_boundary_points` fills. A uniform condition gives its
        one segment, so that its value is read through ``segment.get_value`` as on the mixed path, and the outward
        normal computed here.
        """
        if use_per_point_bc:
            segment = self._bc_segment_per_point[i]
            return segment.bc_type, segment, self._bc_normal_per_point[i]
        bc_str = (global_bc_type or "neumann").lower()
        if bc_str not in self._BC_STR_TO_ENUM:
            raise ValueError(
                f"Unknown BC type {bc_str!r} at boundary point {i} (uniform path). "
                f"Supported: {tuple(self._BC_STR_TO_ENUM)}."
            )
        bc_enum = self._BC_STR_TO_ENUM[bc_str]
        if legacy_normals is not None and local_idx < len(legacy_normals):
            normal = legacy_normals[local_idx]
        elif self._boundary_handler is not None:
            normal = self._boundary_handler.compute_outward_normal(i)
        else:
            normal = self._compute_outward_normal(i)
        segment = (
            self.boundary_conditions.uniform_segment
            if isinstance(self.boundary_conditions, BoundaryConditions)
            else None
        )
        return bc_enum, segment, normal

    def _bc_row_for_point(
        self,
        i: int,
        bc_enum,
        segment,
        normal,
        dimension: int,
        n: int,
        current_time: float,
    ) -> tuple[np.ndarray, float]:
        """The boundary row of point ``i``, ``(row_coeffs, bc_target)``, for ``row_coeffs @ u = bc_target``.

        Howard writes it as it is, and Newton as the residual ``row_coeffs @ u_current - bc_target``. A ROBIN
        segment is refused unless alpha = 0 and beta = 1, which is the Neumann row n.grad u = g.
        """
        match bc_enum:
            case BCType.DIRICHLET:
                new_row = np.zeros(n)
                new_row[i] = 1.0
                bc_target = self._eval_bc_dirichlet_value(i, segment, current_time)
            case BCType.NEUMANN | BCType.NO_FLUX:
                new_row, bc_target = self._build_neumann_bc_row(i, normal, dimension, segment, current_time)
            case BCType.ROBIN:
                # alpha = 0, beta = 1 is n.grad u = g, the Neumann row. That row has no alpha*u term and no 1/beta
                # scaling, so any other Robin condition is refused.
                if segment is not None:
                    from mfgarchon.geometry.boundary.types import segment_robin_coefficients

                    alpha, beta = segment_robin_coefficients(segment, where=f"HJB-GFDM's Robin row of {segment.name!r}")
                else:
                    alpha, beta = 1.0, 0.0
                if abs(alpha) > 0.0:
                    raise NotImplementedError(
                        f"ROBIN BC with alpha={alpha!r} at boundary point {i} is not supported "
                        f"by HJBGFDMSolver: the normal-derivative row encodes only "
                        f"beta*(n.grad u) = g and cannot represent the alpha*u term. Only "
                        f"ROBIN(alpha=0, beta=1), the condition n.grad u = g, is supported "
                        f"(Issue #1118 PR2b)."
                    )
                if abs(beta - 1.0) > 0.0:
                    raise NotImplementedError(
                        f"ROBIN BC with beta={beta!r} at boundary point {i} is not supported: "
                        f"the delegated Neumann row assumes coefficient 1 on n.grad u and does "
                        f"not apply a 1/beta scaling. Only beta=1 (the condition n.grad u = g) "
                        f"is supported (Issue #1118 PR2b)."
                    )
                new_row, bc_target = self._build_neumann_bc_row(i, normal, dimension, segment, current_time)
            case _:
                raise ValueError(
                    f"Unhandled BCType {bc_enum!r} at boundary point {i}. "
                    f"This indicates a new BCType value not yet wired into HJBGFDMSolver "
                    f"BC row construction."
                )
        return new_row, float(bc_target)

    def _keeps_pde_row(self, i: int, bc_enum: BCType) -> bool:
        """Whether boundary point ``i``, classified ``bc_enum``, keeps its PDE row rather than taking the BC's: a
        NEUMANN or NO_FLUX point under ghost nodes. The Newton writer, `_value_form_bc_rows` and the stop's PDE
        rows (`_pde_rows`) all read it here."""
        return (
            bc_enum in (BCType.NEUMANN, BCType.NO_FLUX)
            and self._use_ghost_nodes
            and self._boundary_handler is not None
            and i in self._boundary_handler.ghost_node_map
        )

    def _pde_rows(self) -> np.ndarray:
        """The rows of the step residual that hold the PDE: every point but the boundary points whose row the BC
        writer replaces."""
        rows = np.ones(self.n_points, dtype=bool)
        for i, bc_enum, _, _ in self._classified_boundary_points():
            if not self._keeps_pde_row(i, bc_enum):
                rows[i] = False
        return rows

    def _collocation_measure(self) -> SpatialMeasure:
        """The measure the inner stop's norms read, over the collocation points. On the grid's nodes, in C order, the
        problem's weights; otherwise the point average, 1/N each, since no weight of the grid's can be applied to
        them by index."""
        from mfgarchon.core.mfg_problem import SpatialMeasure

        if self._points_are_grid_nodes:
            measure = self.problem.spatial_measure()
            return SpatialMeasure(np.asarray(measure.weights, dtype=float).ravel(), measure.name)
        return SpatialMeasure.point_average(self.n_points)

    def _value_form_bc_rows(self, time_idx: int) -> dict[int, tuple[np.ndarray, float]]:
        """The boundary rows ``{i: (row_coeffs, bc_target)}`` for Howard, by the classifier and the row builder that
        Newton's rows use. A point that keeps its PDE row is left out.
        """
        dimension = self.dimension
        n = self.n_points
        current_time = time_idx * (self.problem.T / self.problem.Nt)

        rows: dict[int, tuple[np.ndarray, float]] = {}
        for i, bc_enum, segment, normal in self._classified_boundary_points():
            if self._keeps_pde_row(i, bc_enum):
                continue
            row, target = self._bc_row_for_point(i, bc_enum, segment, normal, dimension, n, current_time)
            rows[i] = (row, target)
        return rows

    def _apply_boundary_conditions_to_sparse_system(
        self,
        jacobian_sparse,
        residual: np.ndarray,
        time_idx: int,
        u_current: np.ndarray,
    ):
        """Replace the boundary points' rows of the Newton system by their conditions' rows.

        A boundary row of the Jacobian is `_bc_row_for_point`'s, and its residual is the iterate's violation of the
        condition, ``row @ u_current - target``: with the target alone, the matrix and the right-hand side would
        not belong to one Newton step.

        With ``jacobian_sparse=None`` only the residual's rows are formed.
        """
        if len(self.boundary_indices) == 0:
            return jacobian_sparse, residual

        jac_lil = jacobian_sparse.tolil() if jacobian_sparse is not None else None
        residual_bc = residual.copy()

        try:
            use_per_point_bc = self.boundary_conditions.is_mixed
        except AttributeError:
            use_per_point_bc = False

        global_bc_type = self._get_boundary_condition_property("type") if not use_per_point_bc else None
        legacy_normals = self._bc_config.get("normals", None) if not use_per_point_bc and self._bc_config else None

        dimension = self.dimension
        n = self.n_points
        current_time = time_idx * (self.problem.T / self.problem.Nt)

        for local_idx, i in enumerate(self.boundary_indices):
            i = int(i)

            bc_enum, segment, normal = self._classify_boundary_point(
                i, local_idx, use_per_point_bc, global_bc_type, legacy_normals
            )

            if self._keeps_pde_row(i, bc_enum):
                continue

            new_row, bc_target = self._bc_row_for_point(i, bc_enum, segment, normal, dimension, n, current_time)
            new_rhs = float(new_row @ u_current) - bc_target

            if jac_lil is not None:
                jac_lil[i, :] = new_row
            residual_bc[i] = new_rhs

        return (jac_lil.tocsr() if jac_lil is not None else None), residual_bc

    def _eval_bc_dirichlet_value(
        self,
        point_idx: int,
        segment: BCSegment | None,
        current_time: float,
    ) -> float:
        """The Dirichlet value at a boundary point: ``segment.get_value(point, t)``, or 0 with no segment, which only
        a solver with no BC reaches.
        """
        if segment is not None:
            return float(segment.get_value(self.collocation_points[point_idx], t=current_time))
        return 0.0

    def _build_neumann_bc_row(
        self,
        point_idx: int,
        normal: np.ndarray,
        dimension: int,
        segment: BCSegment | None,
        current_time: float,
    ) -> tuple[np.ndarray, float]:
        """The row and the value of a Neumann or no-flux condition at a boundary point.

        The row is ``Σ_j (normal · grad_weights_j) (u_j - u_i)``, from the point's gradient stencil, rotated where
        use_local_coordinate_rotation rotated it. The value is the segment's, or 0 with no segment.
        """
        if (
            self._use_local_coordinate_rotation
            and self._boundary_handler is not None
            and point_idx in self._boundary_handler.boundary_rotations
        ):
            if self._neighborhood_builder is not None:
                boundary_rotations = self._boundary_handler.boundary_rotations
                weights = self._neighborhood_builder.compute_derivative_weights_from_taylor(
                    point_idx, boundary_rotations
                )
            else:
                weights = self._compute_derivative_weights_from_taylor(point_idx)
        else:
            weights = self._gfdm_operator.get_derivative_weights(point_idx)

        n = self.n_points
        new_row = np.zeros(n)

        if weights is None:
            # No stencil: an identity row with value 0, which sets u = 0 here whatever the condition (#2752).
            new_row[point_idx] = 1.0
            return new_row, 0.0

        neighbor_indices = weights["neighbor_indices"]
        grad_weights = weights["grad_weights"]

        center_weight = 0.0
        for k, j in enumerate(neighbor_indices):
            if j >= 0 and j != point_idx:
                w = sum(normal[d] * grad_weights[d, k] for d in range(dimension))
                new_row[j] = w
                center_weight -= w
        new_row[point_idx] = center_weight

        rhs = (
            float(segment.get_value(self.collocation_points[point_idx], t=current_time)) if segment is not None else 0.0
        )

        return new_row, rhs

    def _compute_llf_sigma_eff(self) -> np.ndarray:
        """The volatility with the Lax-Friedrichs viscosity in it, at each point.

        ``nu_i = max(0, C l_H(i) delta - sigma^2/2)`` and ``sigma_eff_i = sqrt(sigma^2 + 2 nu_i)``, with C =
        ``llf_cone_constant`` and l_H = ``llf_l_H``. Where the bracket is negative, sigma_eff_i is sigma. delta
        stands for the stencil's size; under neighborhood_mode "knn" and "hybrid" a neighbour can lie beyond it.

        Computed once per solve, not per sweep or Newton iteration: a viscosity that followed the iterate would
        feed back on it.
        """
        sigma = self._solve_sigma if self._solve_sigma is not None else self._get_volatility_value(None)
        D_base = (
            diffusion_from_volatility(sigma, kind="field")
            if isinstance(sigma, np.ndarray)
            else diffusion_from_volatility(sigma)
        )

        nu_i = np.maximum(0.0, self._llf_cone_constant * self._llf_l_H * self.delta - D_base)

        return np.sqrt(sigma**2 + 2.0 * nu_i)

    def _get_volatility_value(self, point_idx: int | None = None) -> float:
        """
        The volatility sigma (not D = sigma^2/2) at a point, or everywhere.

        Args:
            point_idx: The point's index. None gives a number, or for the problem's own field or callable one value
                per point, without the Lax-Friedrichs viscosity; the array of the last solve's override then gives
                its mean.

        In order of precedence: `_llf_sigma_eff` at a point, under llf_augmentation; the running solve's
        `_solve_sigma` at a point; the solve's override; ``problem.nu``; the problem's volatility.
        """
        if self.llf_augmentation and point_idx is not None and self._llf_sigma_eff is not None:
            if point_idx < len(self._llf_sigma_eff):
                return float(self._llf_sigma_eff[point_idx])

        if point_idx is not None and self._solve_sigma is not None:
            if isinstance(self._solve_sigma, np.ndarray):
                return float(self._solve_sigma[point_idx])
            return self._solve_sigma

        if self._volatility_override is not None:
            return self._resolve_diffusion_source(self._volatility_override, point_idx)

        nu = getattr(self.problem, "nu", None)
        if nu is not None:
            return float(nu)

        volatility = self.problem.volatility
        if isinstance(volatility, (int, float)):
            return float(volatility)
        # A field or a callable is normalised as a solve does it, never reduced to one number. A problem's own field is
        # indexed by the grid exactly when its domain is a grid.
        field = self._resolve_sigma_for_solve(
            None, is_meshfree_input=getattr(self.problem, "domain_type", None) != "grid"
        )
        if point_idx is None or not isinstance(field, np.ndarray):
            return field
        return float(field[point_idx])

    def _sigma_for_assembly(self) -> float | np.ndarray:
        """The volatility that every assembly reads: a number, or one value per point."""
        if self.llf_augmentation and self._llf_sigma_eff is not None:
            return self._llf_sigma_eff
        if self._solve_sigma is not None:
            return self._solve_sigma
        return self._get_volatility_value(None)

    def _resolve_sigma_for_solve(
        self,
        volatility: float | np.ndarray | Callable | None,
        *,
        is_meshfree_input: bool,
    ) -> float | np.ndarray:
        """One volatility source as a number or one value per point, shape ``(N,)``.

        ``volatility`` is a per-solve override already read by ``resolve_volatility_override``, or None for the
        problem's own. Which of the two it is decides how an array is indexed, and nothing else.
        """
        problem_field = self.problem.volatility
        source_is_problem_field = volatility is None

        if volatility is not None:
            source = volatility
        else:
            legacy_nu = getattr(self.problem, "nu", None)
            if legacy_nu is not None:
                source = legacy_nu
                source_is_problem_field = False
            else:
                source = problem_field

        if callable(source):
            try:
                parameters = list(inspect.signature(source).parameters.values())
            except (TypeError, ValueError) as exc:
                raise NotImplementedError(
                    "HJBGFDMSolver supports only a space-only volatility callable sigma(x) "
                    "whose one-argument signature can be inspected. Time- or density-dependent "
                    "sigma(t, x, m) is unsupported."
                ) from exc
            if len(parameters) != 1 or parameters[0].kind not in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            ):
                raise NotImplementedError(
                    "HJBGFDMSolver supports only a space-only volatility callable sigma(x); "
                    f"got signature {inspect.signature(source)}. Time- or density-dependent "
                    "sigma(t, x, m) cannot be frozen into one solve-level spatial field."
                )
            return np.array(
                [self._resolve_diffusion_source(source, i) for i in range(self.n_points)],
                dtype=float,
            )

        sigma = np.asarray(source, dtype=float)
        if sigma.ndim == 0:
            return float(sigma)

        # An override's array is indexed as M_density is. The problem's own follows its geometry even when a caller
        # supplies the density at the points: a grid problem owns a grid field, an implicit one a node-indexed field.
        problem_field_is_grid_indexed = source_is_problem_field and getattr(self.problem, "domain_type", None) == "grid"
        grid_indexed = not is_meshfree_input or problem_field_is_grid_indexed
        if grid_indexed:
            grid_shape = tuple(self._grid_mapper().grid_shape)
            grid_size = int(np.prod(grid_shape))
            if sigma.shape == grid_shape:
                sigma_grid = sigma.reshape(-1)
            elif sigma.shape == (grid_size,):
                sigma_grid = sigma
            else:
                raise ValueError(
                    "volatility shape mismatch: a grid-indexed scalar-volatility field "
                    f"must have native shape {grid_shape} or flattened one-dimensional shape "
                    f"({grid_size},), got {sigma.shape}; collocation space has "
                    f"{self.n_points} points."
                )
            resolved = np.asarray(self._grid_mapper().map_grid_to_collocation(sigma_grid), dtype=float)
        else:
            if sigma.shape != (self.n_points,):
                raise ValueError(
                    "volatility shape mismatch: a meshfree scalar-volatility field "
                    f"must have one-dimensional collocation shape ({self.n_points},), "
                    f"got {sigma.shape}."
                )
            resolved = sigma

        if resolved.shape != (self.n_points,):
            raise AssertionError(
                "volatility normalization violated the collocation-space invariant: "
                f"expected ({self.n_points},), got {resolved.shape}."
            )
        return resolved

    def _resolve_diffusion_source(self, source: float | np.ndarray | Callable, point_idx: int | None) -> float:
        """sigma of one source at a point (`mfgarchon.utils.pde_coefficients.resolve_diffusion_source`). With
        ``point_idx=None`` an array gives its mean and a callable its value at the domain's centre.
        """
        return resolve_diffusion_source(source, index=point_idx, points=self.collocation_points)

    def solve_hjb_system(
        self,
        M_density: np.ndarray | None = None,
        U_terminal: np.ndarray | None = None,
        U_coupling_prev: np.ndarray | None = None,
        show_progress: bool | None = None,
        volatility: float | np.ndarray | Callable | None = None,
        source_term: Callable | None = None,
        volatility_kind: str | None = None,
    ) -> np.ndarray:
        """
        Solve the HJB equation backward in time (`BaseHJBSolver.solve_hjb_system`).

        Args:
            M_density: The density at the Nt + 1 time levels, either on the problem's grid, ``(Nt + 1, *grid_shape)``
                or ``(Nt + 1, n_grid_nodes)``, or at the collocation points, ``(Nt + 1, N)``. Its shape decides which,
                and the terminal value is read in the same representation. When the shape fits both, a grid with as many
                nodes as there are collocation points, M is read as the grid's and mapped to the points, which is what
                the coupling iterators pass; only where the points are the grid's nodes in its
                order, so that the two readings agree, is it used as it stands. A density at the points whose count
                happens to equal the grid's is therefore read as grid values. On a geometry with no tensor grid, M
                must be at the collocation points.
            U_terminal: The terminal value u(T, x), one value per node or point
            U_coupling_prev: Not read: each step starts from the next time level's u.
            show_progress: Whether to show a progress bar over the time steps
            source_term: S(t, x), one value per point, ``x`` a coordinate tuple. The equation solved is
                ``-u_t + H - (sigma^2/2) lap u = S``. The potential ``V(t, x)`` and the coupling ``f(m)`` belong to
                the Hamiltonian, not here.
            volatility: Overrides the problem's volatility: a number, a callable ``sigma(x)`` of one argument,
                evaluated at each collocation point, or an array with ``volatility_kind="field"``. An array on the
                grid, in the grid's shape or flat, is mapped to the points; with M at the points it has shape
                ``(N,)``. A callable of time or density, an array over time and a tensor are refused.
            volatility_kind: "field" or "tensor" for an array override

        Returns:
            U: at the points, shape ``(Nt + 1, N)``, where M_density is, and else on the grid, in the grid's shape
        """
        # The terminal value is refused here if it is not finite, before any work. Every other array is judged by the
        # step that reads it.
        refuse_a_non_finite_read(
            f"{type(self).__name__}.solve_hjb_system",
            "its door",
            {"U_terminal": U_terminal},
        )
        self._volatility_override = None
        self._solve_sigma = None
        # None stays None, so the problem's own volatility keeps its problem-geometry indexing in
        # _resolve_sigma_for_solve.
        if volatility is not None or volatility_kind is not None:
            volatility, volatility_kind = resolve_volatility_override(
                volatility, volatility_kind, problem=self.problem, consumer="HJBGFDMSolver.solve_hjb_system"
            )
            if volatility_kind == "tensor":
                raise NotImplementedError(_TENSOR_VOLATILITY_REFUSAL)
        self._volatility_override = volatility

        self._refresh_boundary_conditions_if_changed()

        if U_terminal is None:
            raise ValueError("U_terminal is required")

        if len(self.boundary_indices) > 0 and (self._bc_config is None or self._bc_config.get("type") is None):
            raise ValueError(
                f"Boundary conditions required for solving but not specified. "
                f"Found {len(self.boundary_indices)} boundary points. "
                f"Pass boundary_conditions parameter to solver or set BC on problem.geometry."
            )

        # A missing density is refused: any value put in its place is a value of the coupling, not the absence of one.
        if M_density is None:
            raise ValueError("M_density is required")
        # Nt + 1
        n_time_points = M_density.shape[0]

        self._output_spatial_shape = M_density.shape[1:]

        # S is the only term a caller adds. V and f(m) are the Hamiltonian's and enter through it, on Newton's path and
        # on Howard's.
        self._mms_source_fn: Callable[[int], np.ndarray] | None = None
        if source_term is not None:
            _dt = self.problem.T / self.problem.Nt
            _x = self.collocation_points

            def _source_at(n: int, _dt: float = _dt, _x: np.ndarray = _x) -> np.ndarray:
                # h_eval adds its source to the left-hand side, `-u_t + H + additive_source - D lap u = 0`, and S stands
                # on the right, so additive_source = -S.
                s_n = np.asarray(
                    evaluate_solver_source(source_term, t=n * _dt, x=_x, dimension=self.problem.dimension, hjb_step=n),
                    dtype=float,
                )
                # Refused rather than reshaped: a 2-D array in another point order has the right size and gives a
                # different value function.
                if s_n.shape != (self.n_points,):
                    # (N, 1) and (1, N) have one reading.
                    if s_n.size == self.n_points and s_n.ndim <= 2 and 1 in s_n.shape:
                        s_n = s_n.reshape(-1)
                if s_n.shape != (self.n_points,):
                    raise ValueError(
                        f"source_term must return shape ({self.n_points},) at the collocation "
                        f"points, got {s_n.shape}. A flattened grid array may be in the wrong "
                        f"point order; index it by the solver's collocation_points."
                    )
                return -s_n

            self._mms_source_fn = _source_at

        is_meshfree_input = self._density_is_at_collocation_points(M_density)

        self._solve_sigma = self._resolve_sigma_for_solve(
            volatility,
            is_meshfree_input=is_meshfree_input,
        )
        self._dmp_alpha_crit = None
        if self.llf_augmentation:
            self._llf_sigma_eff = self._compute_llf_sigma_eff()

        U_solution_collocation = np.zeros((n_time_points, self.n_points))

        if is_meshfree_input:
            M_collocation = M_density.copy()
            U_solution_collocation[n_time_points - 1, :] = U_terminal.copy()
        else:
            M_collocation = self._grid_mapper().map_grid_to_collocation_batch(M_density)
            U_solution_collocation[n_time_points - 1, :] = self._grid_mapper().map_grid_to_collocation(
                U_terminal.flatten()
            )

        self._begin_inner_solve_record()
        if self.inner_solver == "howard":
            # Howard owns the whole backward sweep and works at the points.
            U_solution_collocation = self._solve_backward_howard(
                M_collocation, U_solution_collocation[n_time_points - 1, :]
            )
            # Howard's sweep does not pass `_solve_timestep`, where Newton runs this check.
            for n in range(n_time_points - 1):
                self._maybe_warn_dmp(U_solution_collocation[n, :])
        else:
            from mfgarchon.utils.progress import create_progress_bar, should_show_progress

            timestep_range = create_progress_bar(
                range(n_time_points - 2, -1, -1),
                verbose=should_show_progress(show_progress),
                desc="HJB (backward)",
            )

            for n in timestep_range:
                rc_n = self._mms_source_fn(n) if self._mms_source_fn is not None else None

                U_solution_collocation[n, :] = self._solve_timestep(
                    U_solution_collocation[n + 1, :],
                    density_the_hjb_step_reads(M_collocation, n),
                    n,
                    additive_source=rc_n,
                )

        if is_meshfree_input:
            return U_solution_collocation
        else:
            U_solution = self._grid_mapper().map_collocation_to_grid_batch(U_solution_collocation)
            return U_solution

    def _grid_mapper(self) -> GridCollocationMapper:
        """The grid-to-collocation mapper, refused by name where the geometry has no tensor grid to map from."""
        if self._mapper is None:
            raise ValueError(
                "HJBGFDMSolver: this field is grid-indexed, and the problem's geometry "
                f"({type(self.problem.geometry).__name__}) has no tensor grid to map it from: its get_spatial_grid() "
                "rows are not the C-order nodes of get_grid_shape(). Pass it at the collocation points, "
                f"shape ({self.n_points},) per time (#2756)."
            )
        return self._mapper

    def _density_is_at_collocation_points(self, M_density: np.ndarray) -> bool:
        """Whether ``M_density`` is already at the collocation points, rather than on the problem's grid.

        The spatial shape decides when it fits only one of the two. When it fits both, a grid with as many nodes as
        there are collocation points, the density is at the points only where the points are the grid's nodes in
        its order, where the two readings agree. Otherwise it is the grid's, which is what the coupling iterators
        pass: read by index, it would put node i's value at point i.
        """
        spatial = tuple(M_density.shape[1:])
        at_points = spatial == (self.n_points,)
        grid_shape = None if self._mapper is None else tuple(self._mapper.grid_shape)
        on_grid = grid_shape is not None and spatial in (grid_shape, (int(np.prod(grid_shape)),))
        if at_points and on_grid:
            return self._points_are_grid_nodes
        if at_points or on_grid:
            return at_points
        grid_text = (
            f"the problem's grid {grid_shape} (or {int(np.prod(grid_shape))} flattened)"
            if grid_shape is not None
            else f"a grid: the problem's geometry ({type(self.problem.geometry).__name__}) has none to map from"
        )
        raise ValueError(
            f"HJBGFDMSolver.solve_hjb_system: M_density has spatial shape {spatial}, which is neither the "
            f"{self.n_points} collocation points' ({self.n_points},) nor {grid_text} (#2756)."
        )

    def _solve_backward_howard(self, M_collocation: np.ndarray, U_terminal_colloc: np.ndarray) -> np.ndarray:
        """The backward sweep by Howard's policy iteration, at the collocation points.

        Howard solves the HJB equation through the control cost's Lagrangian, with every term of H that is free of
        the momentum in its running cost: the potential, the coupling and the source S. So H(t, x, p, m) - H(t, x,
        0, m) must be the quadratic control cost's own Hamiltonian, or |p|^2/2 where no cost is declared. A
        Hamiltonian that declares another cost, a CongestionHamiltonian, and one that departs from this on the
        probe below are refused.
        """
        from mfgarchon.alg.numerical.hjb_solvers.hjb_howard import HJBHowardSolver

        # What the refusals below advise. PositiveQPFan is a Howard discretisation and refuses Newton.
        newton = (
            "stencil=JointSOCP() with inner_solver='newton'"
            if isinstance(self.stencil, PositiveQPFan)
            else "inner_solver='newton'"
        )

        H_class = getattr(self.problem, "hamiltonian_class", None)
        if H_class is None:
            raise ValueError(
                "inner_solver='howard' requires problem.hamiltonian_class to derive the optimal "
                "control alpha* = -dH/dp; the legacy no-Hamiltonian LQ path is unsupported."
            )
        # A CongestionHamiltonian's kinetic part carries a factor c(m) that its control cost does not, so the checks of
        # the cost below do not see it. It is refused first, by the reason a caller can act on.
        if getattr(H_class, "_congestion_factor", None) is not None:
            raise NotImplementedError(
                "inner_solver='howard' does not support multiplicative kinetic congestion c(m) "
                "(CongestionHamiltonian): Howard hardcodes the unit-quadratic Lagrangian "
                "(1/2)|alpha|^2 with no c(m) factor, so the value function silently decouples from "
                "the congestion. Use inner_solver='newton' (deferred, Issue #1071/#1118 PR2)."
            )

        control_cost = getattr(H_class, "control_cost", None)
        if control_cost is not None:
            from mfgarchon.core.hamiltonian import QuadraticControlCost, why_the_cost_is_not_the_hamiltonians

            # Howard reads the cost's Lagrangian as the Hamiltonian's kinetic part, which it is only as the library
            # ships both.
            why = why_the_cost_is_not_the_hamiltonians(H_class)
            if why is not None:
                raise NotImplementedError(
                    f"HJBGFDMSolver(inner_solver='howard'), run on a {self.dimension}-D problem: Howard reads the control "
                    "cost's Lagrangian as the Hamiltonian's kinetic part, which is known to be the Hamiltonian's only for "
                    "a SeparableHamiltonian or QuadraticMFGHamiltonian and a cost as the library ships them, and this "
                    f"problem's {type(H_class).__name__} is not ({why}) (#2901). Use inner_solver='newton', which reads "
                    "the Hamiltonian's own dp."
                )

            # Any quadratic cost is exact, whatever its lambda. Another cost's Lagrangian is not smooth, and Howard's
            # convergence on one has not been established here.
            if not isinstance(control_cost, QuadraticControlCost):
                raise NotImplementedError(
                    "inner_solver='howard' supports a quadratic control cost (its Lagrangian "
                    "L(alpha) = lambda/2 |alpha|^2 is wired into the policy-evaluation RHS, any "
                    f"lambda), but the Hamiltonian's control cost is {type(control_cost).__name__}. "
                    "Non-quadratic control costs have a non-smooth Lagrangian whose Howard "
                    "convergence is unvalidated; use inner_solver='newton' (Issue #1071)."
                )
        # Every Hamiltonian is probed, one that declares a quadratic cost included: a subclass can add a term that its
        # cost does not show.
        if True:
            # The probe compares H(t, x, p, m) - H(t, x, 0, m) with the kinetic part Howard substitutes, on this solve's
            # own density, at its own points and times.
            _dt_probe = float(self.problem.T) / int(self.problem.Nt)
            _pts = np.asarray(self.collocation_points, dtype=float)
            _rng = np.random.default_rng(0)
            # Every time level: the substituted Lagrangian is one for the whole horizon, so a kinetic part that varies
            # with t is refused, and at a few levels the variation could vanish. A departure of any size is refused,
            # since none is harmless.
            _slices = np.arange(M_collocation.shape[0])

            # The momenta reach the size of the solve's own: `_gT` is the largest |u_T(x_i) - u_T(x_j)| / |x_i - x_j|,
            # the scale of the terminal value's gradient, which settles under refinement. Too large a value is safe,
            # since a quadratic kinetic part matches its reference at every |p|.
            _uT = np.asarray(U_terminal_colloc, dtype=float).ravel()
            _dists = np.linalg.norm(_pts[:, None, :] - _pts[None, :, :], axis=-1)
            np.fill_diagonal(_dists, np.inf)
            if _pts.shape[0] > 1 and _uT.size == _pts.shape[0]:
                _du = np.abs(_uT[:, None] - _uT[None, :])
                with np.errstate(invalid="ignore", divide="ignore"):
                    _ratios = np.where(np.isfinite(_dists) & (_dists > 0.0), _du / _dists, 0.0)
                _gT = float(np.max(_ratios)) if _ratios.size else 0.0
            else:
                _gT = 0.0
            _gT = _gT if np.isfinite(_gT) and _gT > 0.0 else 1.0
            # Twelve magnitudes from at most 0.5 to at least 2 _gT, evenly spaced in the logarithm, with six fixed ones.
            # This is a probe and not a proof: a departure confined to a band of |p| between two of them, about 1.6
            # apart in ratio at _gT = 40, is not seen.
            _lo = min(0.5, _gT / 4.0)
            _mags = sorted(
                set(np.geomspace(_lo, max(2.0 * _gT, 2.0 * _lo), 12).tolist())
                | {0.5, 1.0, 2.0, 0.5 * _gT, _gT, 2.0 * _gT}
            )
            _dirs = [np.eye(self.dimension)[0] * _m for _m in _mags]
            _dirs += [v / np.linalg.norm(v) * _m for _m in _mags for v in (_rng.normal(size=self.dimension),)]

            # The control cost's own Hamiltonian where one is declared, and |p|^2/2 where none is
            def _kinetic_ref(_d):
                if control_cost is not None:
                    return float(np.asarray(control_cost.evaluate(np.asarray(_d, dtype=float))).ravel()[0])
                return 0.5 * float(np.dot(_d, _d))

            # np.maximum keeps a NaN, and a comparison with NaN is False, so a non-finite probe is refused after the
            # loop.
            _af = _ke = _scale = 0.0
            _x_probe = coordinate_tuple(_pts, self.dimension)
            try:
                for _n in _slices:
                    _m_n = np.asarray(M_collocation[_n], dtype=float).ravel()
                    _t_n = float(_n) * _dt_probe
                    _h0 = eval_H_batch(H_class, _x_probe, _m_n, np.zeros((self.n_points, self.dimension)), _t_n)
                    _af = np.maximum(_af, np.abs(_h0).max())
                    for _d in _dirs:
                        _P = np.tile(np.asarray(_d, dtype=float), (self.n_points, 1))
                        _h = eval_H_batch(H_class, _x_probe, _m_n, _P, _t_n)
                        _scale = np.maximum(_scale, np.abs(_h).max())
                        _ke = np.maximum(_ke, np.abs((_h - _h0) - _kinetic_ref(_d)).max())
            except (TypeError, ValueError, AttributeError, IndexError) as _exc:
                # What a Hamiltonian that cannot take a batch raises. Anything else is a fault inside H and leaves as it
                # is.
                raise NotImplementedError(
                    f"inner_solver='howard' could not probe {type(H_class).__name__} to verify its "
                    f"policy-evaluation assumptions ({type(_exc).__name__}: {_exc}). Howard needs a "
                    f"batch-callable H(t, x, p, m); use {newton} (Issue #2011)."
                ) from _exc
            # Relative to the probed |H|: a momentum-free part of size K leaves a round-off of about K eps in the
            # difference.
            if not (np.isfinite(_af) and np.isfinite(_ke) and np.isfinite(_scale)):
                raise NotImplementedError(
                    f"inner_solver='howard' could not evaluate {type(H_class).__name__} over this "
                    f"problem's probe: the decomposition check produced a non-finite value "
                    f"(max|H(x,m,0,t)| = {_af}, kinetic departure = {_ke}, |H| scale = {_scale}). "
                    f"A non-finite probe cannot certify that Howard's substituted Lagrangian holds, "
                    f"and comparing it against a tolerance silently ACCEPTS -- `nan > tol` is False. "
                    f"Probed at momentum magnitudes {[round(float(m), 4) for m in _mags]} over "
                    f"{len(_dirs)} directions. Use {newton}, which reads the "
                    f"Hamiltonian through H() and dp() and needs no decomposition. (Issue #2072)"
                )

            _tol = 1e-10 * max(1.0, _scale)
            # Within the tolerance, Howard's equation is the Hamiltonian's: its Lagrangian gives back H(p) - H(0), and
            # its running cost holds H(t, x, 0, m), whatever that is. That the declared cost's `evaluate` and its
            # `lagrangian` are conjugate is not checked here.
            if _ke > _tol:
                raise NotImplementedError(
                    f"inner_solver='howard' cannot decompose {type(H_class).__name__}: "
                    f"{'it exposes no `control_cost`, and probing' if control_cost is None else 'probing'} "
                    f"it on this problem's own density, times and momentum scale shows Howard's "
                    f"substituted assumptions do not hold "
                    f"(its alpha-free part max|H(x,m,0,t)| = {_af:.3e} is extracted and is not the "
                    f"problem; H(t, x, p, m) - H(t, x, 0, m) departs from (1/2)|p|^2 by {_ke:.3e}, which is; "
                    f"tolerance {_tol:.1e}, relative to a probed |H| of {_scale:.3e}). Probed at "
                    f"all {len(_slices)} M_collocation slices, times {round(float(_slices[0]) * _dt_probe, 4)} "
                    f"to {round(float(_slices[-1]) * _dt_probe, 4)}, "
                    f"and {len(_dirs)} momentum vectors at |p| in {[round(float(m), 4) for m in _mags]} "
                    f"(scaled to a terminal-gradient bound of {_gT:.4g}). Howard would silently substitute "
                    f"L(alpha) = {'its declared quadratic Lagrangian' if control_cost is not None else '(1/2)|alpha|^2'} "
                    f"and drop the alpha-free part bitwise (Issue #2011). "
                    f"Use {newton}, which reads the Hamiltonian through H() and dp() "
                    f"and needs no decomposition."
                )

        # Read from the segments, since mixed conditions have no single type. A Robin condition passes here, and the row
        # builder refuses the coefficients it cannot write.
        allowed_bc = {"no_flux", "neumann", "dirichlet", "robin"}
        segments = getattr(self.boundary_conditions, "segments", None)
        if segments:
            for seg in segments:
                seg_type = seg.bc_type.value if hasattr(seg.bc_type, "value") else str(seg.bc_type)
                if seg_type not in allowed_bc:
                    raise NotImplementedError(
                        f"inner_solver='howard' supports no-flux/Neumann/Dirichlet/Robin BC; "
                        f"segment {getattr(seg, 'name', '?')!r} is {seg_type!r}."
                    )
        else:
            try:
                uniform_type = self.boundary_conditions.type
            except Exception:
                uniform_type = None
            if uniform_type is not None and uniform_type not in allowed_bc:
                raise NotImplementedError(
                    f"inner_solver='howard' supports no-flux/Neumann/Dirichlet/Robin BC, got {uniform_type!r}."
                )

        dt = float(self.problem.T) / int(self.problem.Nt)

        def alpha_star(t_idx, x, p, m):
            # The feedback control -dH/dp, from the dp that Newton's Jacobian reads
            from mfgarchon.core.hamiltonian import checked_control

            return -checked_control(
                eval_dH_dp_batch(H_class, x, m, p, t_idx * dt),
                p,
                reader="HJBGFDMSolver._solve_backward_howard",
                source=H_class,
                m=m,
                method="evaluate_dp",
            )

        # The sign: Howard's running cost stands on the Lagrangian's side,
        # `(u^n - u^{n+1})/dt + |grad u|^2/2 - D lap u = rc`, and Newton's equation has `H(t, x, 0, m) - S` on the left,
        # so rc = S - H(t, x, 0, m), which is S + V + f(m) for a separable H.
        potential = getattr(H_class, "_potential", None)
        coupling = getattr(H_class, "_coupling", None)
        mms_src = self._mms_source_fn
        # A term declared as the potential or the coupling is always taken, and any other wherever the probe saw one.
        has_H_extra = potential is not None or coupling is not None or _af > _tol

        howard_running_cost = None
        if has_H_extra or mms_src is not None:
            colloc_pts = self.collocation_points
            p_zero = np.zeros((self.n_points, self.dimension))

            def howard_running_cost(t_idx):
                rc = np.zeros(self.n_points)
                if has_H_extra:
                    # H(t, x, 0, m) at the density the step reads, in the call Newton's residual uses
                    rc = (
                        rc
                        + np.asarray(
                            eval_H_batch(
                                H_class,
                                colloc_pts,
                                density_the_hjb_step_reads(M_collocation, t_idx),
                                p_zero,
                                t_idx * dt,
                            ),
                            dtype=float,
                        ).ravel()
                    )
                if mms_src is not None:
                    # -S
                    rc = rc + np.asarray(mms_src(t_idx), dtype=float).ravel()
                return -rc

        control_lagrangian = (lambda alpha: control_cost.lagrangian(alpha)) if control_cost is not None else None
        assembly_sigma = self._sigma_for_assembly()
        # PositiveQPFan's policy and its Lagrangian are both the control cost's.
        guarded = isinstance(self.stencil, PositiveQPFan)
        howard = HJBHowardSolver(
            self.problem,
            stencil_provider=self,
            alpha_star=None if guarded else alpha_star,
            running_cost=howard_running_cost,
            control_lagrangian=None if guarded else control_lagrangian,
            control_cost=control_cost if guarded else None,
            discretisation="guarded_fan" if guarded else ("central" if self.dimension == 1 else "upwind_projection"),
            volatility=assembly_sigma,
            # a number, or one value per point
            volatility_kind="field" if isinstance(assembly_sigma, np.ndarray) else None,
            use_provider_bc_rows=True,
            on_inner_failure=self.on_inner_failure,
        )
        U = howard.solve_hjb_system(M_collocation, U_terminal_colloc)
        # A step Howard recorded is a step of this solve.
        self._inner_solve_failures.extend(howard.inner_solve_failures() or ())
        return U

    def _solve_timestep(
        self,
        u_n_plus_1: np.ndarray,
        m_n_plus_1: np.ndarray,
        time_idx: int,
        additive_source: np.ndarray | None = None,
    ) -> np.ndarray:
        """Solve one time step by Newton's method with an Armijo line search.

        A step alpha delta is taken once ``|r(u + alpha delta)| <= (1 - c1 alpha) |r(u)|``, from alpha = 1 by
        halves (Nocedal & Wright, Numerical Optimization, § 3.1). Where no alpha down to about MIN_ALPHA meets it,
        the smallest one tried is taken all the same, a trial with a non-finite residual included (#2380).
        """
        from scipy.sparse.linalg import spsolve

        u_current = u_n_plus_1.copy()

        # In one call of the Hamiltonian over the points; point by point under JointSOCP, and without a
        # hamiltonian_class.
        H_class = getattr(self.problem, "hamiltonian_class", None)
        use_hamiltonian_batch = H_class is not None and not isinstance(self.stencil, JointSOCP)

        current_time = time_idx * (self.problem.T / self.problem.Nt)

        # The residual that Newton solves: the PDE's, with its boundary rows replaced by the conditions'. The stop, the
        # merit and the line search read this one, since the PDE's rows alone hold no boundary value and the Newton
        # direction need not reduce them. Returns the derivatives, the PDE residual, the residual with its boundary
        # rows, and its norm.
        def _residual(u_trial: np.ndarray) -> tuple[Any, np.ndarray, np.ndarray, float]:
            derivs: Any
            if use_hamiltonian_batch:
                grad_u, lap_u = self._compute_derivatives_vectorized(u_trial)
                derivs = (grad_u, lap_u)
                pde = self._compute_hjb_residual_hamiltonian(
                    u_trial,
                    u_n_plus_1,
                    m_n_plus_1,
                    grad_u,
                    lap_u,
                    H_class,
                    current_time,
                    additive_source=additive_source,
                )
            else:
                cached = self._approximate_all_derivatives_cached(u_trial)
                derivs = cached
                pde = self._compute_hjb_residual_with_cache(
                    u_trial,
                    u_n_plus_1,
                    m_n_plus_1,
                    time_idx,
                    cached,
                    additive_source=additive_source,
                )
            _, residual_with_bc = self._apply_boundary_conditions_to_sparse_system(None, pde, time_idx, u_trial)
            return derivs, pde, residual_with_bc, hjb_residual_norm(residual_with_bc, self._measure)

        ARMIJO_C1 = 1e-4  # the sufficient decrease
        BACKTRACK_FACTOR = 0.5
        MIN_ALPHA = 1e-6  # no halving below this

        residual_at_start = _residual(u_current)[2]
        # A wall's row that reads u itself is one entry: a Dirichlet point's, or that of a point with no weights. A
        # Robin row would read it with more, and `_bc_row_for_point` refuses one unless its coefficient of u is 0
        reads_u = np.zeros(self.n_points, dtype=bool)
        for i, (row, _) in self._value_form_bc_rows(time_idx).items():
            reads_u[i] = np.count_nonzero(row) == 1
        # The PDE residual at every point: a boundary row holds no running cost, so c would miss that part of it
        level = level_of_a_step(lambda u: _residual(u)[1], u_n_plus_1, reads_u, float(self.problem.dt))
        u_n_plus_1 = u_n_plus_1 - level
        u_current = u_n_plus_1.copy()
        threshold, stop_norm = inner_stop_of_a_step(
            self.newton_tolerance,
            self._measure,
            u_n_plus_1,
            residual_at_start,
            self._pde_rows(),
            self.problem,
            reads_u,
            lambda u: _residual(u)[2],
        )
        for _newton_iter in range(self.max_newton_iterations):
            derivs, residual, all_rows, r0_norm = _residual(u_current)
            if stop_norm(all_rows) <= threshold:
                break
            if use_hamiltonian_batch:
                jacobian_sparse = self._compute_hjb_jacobian_hamiltonian(derivs[0], m_n_plus_1, H_class, current_time)
            else:
                jacobian_sparse = self._compute_hjb_jacobian_sparse(u_current, m_n_plus_1, time_idx, derivs)

            self._maybe_warn_dmp(u_current)

            jacobian_bc, residual_bc = self._apply_boundary_conditions_to_sparse_system(
                jacobian_sparse, residual, time_idx, u_current
            )

            try:
                delta_u = spsolve(jacobian_bc, -residual_bc)
            except Exception as e:
                logger.warning(f"Sparse solver failed in Newton iteration (using dense fallback): {e}")
                delta_u = np.linalg.lstsq(jacobian_bc.toarray(), -residual_bc, rcond=None)[0]

            # The Newton direction reduces the residual's norm, but its full step can overshoot.
            alpha = 1.0
            u_trial = u_current + alpha * delta_u
            u_trial = self._apply_boundary_conditions_to_solution(u_trial, time_idx)
            r_trial_norm = _residual(u_trial)[3]
            if not np.isfinite(r_trial_norm):
                r_trial_norm = float("inf")
            while r_trial_norm > (1.0 - ARMIJO_C1 * alpha) * r0_norm and alpha > MIN_ALPHA:
                alpha *= BACKTRACK_FACTOR
                u_trial = u_current + alpha * delta_u
                u_trial = self._apply_boundary_conditions_to_solution(u_trial, time_idx)
                r_trial_norm = _residual(u_trial)[3]
                if not np.isfinite(r_trial_norm):
                    r_trial_norm = float("inf")

            # The accepted trial, or the smallest where none was accepted
            u_current = u_trial
        else:
            # Out of iterations: the iterate is not a root, unless the last step made it one.
            r0_norm = stop_norm(_residual(u_current)[2])
            if not r0_norm <= threshold:
                self._inner_solve_failed(
                    InnerSolveFailure(
                        t_idx=int(time_idx),
                        residual=float(r0_norm),
                        tolerance=threshold,
                        steps=self.max_newton_iterations,
                        reason="HJB-GFDM Newton iteration budget exhausted",
                        measure="the norm of the returned step's residual that it stops on, its boundary rows included",
                    )
                )

        return u_current + level

    def _compute_dH_dp_fd(
        self,
        point_idx: int,
        m_at_x: float,
        derivs: DerivativeTensors,
        time_idx: int | None = None,
    ) -> np.ndarray:
        """
        dH/dp at a point of a problem whose ``dH_dp`` returns None: p / lambda for a standard quadratic Hamiltonian,
        and forward differences of ``problem.H`` for any other.

        Args:
            point_idx: The point's index
            m_at_x: The density there
            derivs: The derivatives there
            time_idx: Not read
        """
        p = derivs.grad if derivs.grad is not None else np.zeros(self.problem.dimension)

        # No public construction reaches this branch: ``is_custom`` is True on every problem one builds.
        is_custom = getattr(self.problem, "is_custom", False)
        if not is_custom:
            return p / self._control_cost_lambda()

        x_pos = self.collocation_points[point_idx]
        hess = derivs.hess if derivs.hess is not None else np.zeros((len(p), len(p)))

        def H_of_p(p_vec: np.ndarray) -> float:
            """H as a function of the momentum alone."""
            from mfgarchon.core.derivatives import DerivativeTensors

            d = DerivativeTensors.from_arrays(grad=p_vec, hess=hess)
            return self.problem.H(point_idx, m_at_x, derivs=d, x_position=x_pos)

        return approx_fprime(p, H_of_p, epsilon=1e-7)

    def _apply_boundary_conditions_to_solution(self, u: np.ndarray, time_idx: int) -> np.ndarray:
        """Write the Dirichlet value onto the Dirichlet points of ``u``, by the classifier and the values the boundary
        rows use. A Neumann point needs no write: its row holds the condition.
        """
        if len(self.boundary_indices) == 0:
            return u

        try:
            use_per_point_bc = self.boundary_conditions.is_mixed
        except AttributeError:
            use_per_point_bc = False
        global_bc_type = self._get_boundary_condition_property("type") if not use_per_point_bc else None
        if not use_per_point_bc and str(global_bc_type or "").lower() != "dirichlet":
            return u
        legacy_normals = self._bc_config.get("normals", None) if not use_per_point_bc and self._bc_config else None
        current_time = time_idx * (self.problem.T / self.problem.Nt)

        for local_idx, i in enumerate(self.boundary_indices):
            i = int(i)
            bc_enum, segment, _ = self._classify_boundary_point(
                i, local_idx, use_per_point_bc, global_bc_type, legacy_normals
            )
            if bc_enum == BCType.DIRICHLET:
                u[i] = self._eval_bc_dirichlet_value(i, segment, current_time)

        return u
