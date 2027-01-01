from __future__ import annotations

import importlib.util
import inspect
import warnings
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from scipy.sparse import csr_matrix, diags, eye

from mfgarchon.alg.numerical.gfdm_components import (
    BoundaryHandler,
    GridCollocationMapper,
    JointSOCP,
    NeighborhoodBuilder,
    PositiveQPFan,
)
from mfgarchon.alg.numerical.gfdm_components.gfdm_strategies import TaylorOperator, closed_rows, points_with_images
from mfgarchon.alg.numerical.gfdm_components.positive_qp_fan import ConePolicy, PositiveQPFanOperator, cone_policy
from mfgarchon.alg.numerical.gfdm_components.stencil_rows import (
    BoundaryNode,
    Cloud,
    StencilRows,
    checked_rows,
    sectors_of,
)
from mfgarchon.alg.numerical.hjb_solvers.h_eval import (
    assemble_hjb_jacobian_diag,
    assemble_hjb_residual,
    eval_H_batch,
)
from mfgarchon.geometry.boundary.applicator_base import DiscretizationType
from mfgarchon.geometry.boundary.bc_utils import _describe_bc_value
from mfgarchon.geometry.boundary.conditions import BoundaryConditions, _equal_as_stored, wrapped_axes
from mfgarchon.geometry.boundary.tolerances import BOUNDARY_TOL
from mfgarchon.geometry.boundary.types import BCSegment, BCType, segment_robin_coefficients
from mfgarchon.geometry.grids.tensor_grid import geometry_grid_axes, points_are_grid_nodes
from mfgarchon.geometry.protocols.topology import SupportsPeriodic, periodic_axes
from mfgarchon.types.callable_protocols import CallableRefusedError, evaluate_solver_source
from mfgarchon.utils.mfg_logging import get_logger
from mfgarchon.utils.non_finite_read import refuse_a_non_finite_read
from mfgarchon.utils.numerical.linear_solve import name_of, real_array
from mfgarchon.utils.numerical.volatility import diffusion_from_volatility
from mfgarchon.utils.pde_coefficients import resolve_diffusion_source, resolve_volatility_override

from .base_hjb import (
    BaseHJBSolver,
    _with_the_walls_rows,
    checked_inner_tolerance,
    density_the_hjb_step_reads,
)
from .inner_solvers import checked_inner_solver, solve_a_step

logger = get_logger(__name__)

CVXPY_AVAILABLE = importlib.util.find_spec("cvxpy") is not None

if TYPE_CHECKING:
    from collections.abc import Callable

    from mfgarchon.core.hamiltonian import QuadraticControlCost
    from mfgarchon.core.mfg_problem import MFGProblem, SpatialMeasure

    from .inner_solvers import HJBStep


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
    """The boundary row HJB-GFDM writes for ``segment`` (`_conditions_at`): a value row for DIRICHLET and a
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


class _StepOnFans:
    """The equation of one time step on a stencil's fans. The control of a node goes along the rays of a sector of its fan,
    ``alpha = l0 z0 + l1 z1``, and ``alpha . grad u`` is ``l0 (u_j0 - u_i) + l1 (u_j1 - u_i)``. The residual at u is the
    largest over the controls of ``(u - after) / dt - alpha . grad u - L(alpha) + H(t, x, 0, m) - D Lap u``, and
    `cone_policy` has the control that reaches it."""

    def __init__(self, rows: StencilRows, cost: QuadraticControlCost, D: Any, without_p: np.ndarray, dt: float) -> None:
        n = len(without_p)
        self._sectors, self._cost, self._without_p, self._dt = sectors_of(rows.fans), cost, without_p, dt
        self._diffusion = diags(np.broadcast_to(D, n)) @ rows.laplacian
        self._of_time = eye(n, format="csr") / dt
        self._last: tuple[np.ndarray, ConePolicy] | None = None
        self._asked = np.zeros(n)

    def policy(self, u: np.ndarray) -> ConePolicy:
        """The minimising control at u, in its sectors."""
        last = self._last
        if last is None or not np.array_equal(last[0], u):
            last = self._last = (u.copy(), cone_policy(u, self._sectors, self._cost))
        return last[1]

    def control(self, u: np.ndarray) -> np.ndarray:
        """The velocities of `policy`, for a caller to keep or to write into."""
        self._asked = u.copy()
        return self.policy(u).control.copy()

    def policy_of(self, velocity: np.ndarray) -> ConePolicy:
        """Any control, in the sector of each node that holds it. Where sectors overlap, several do: it is the one that
        serves it best at the u last handed to `control`."""
        velocity = real_array(velocity, (len(self._without_p), 2), "step.equation(control) was handed")
        if not np.all(np.isfinite(velocity)):
            raise CallableRefusedError(
                f"step.equation(control) was handed {np.sum(~np.isfinite(velocity))} speed(s) that are not finite."
            )
        s, u = self._sectors, self._asked
        along = np.einsum("sij,sj->si", s["zinv"], velocity[s["node"]])
        inside = along.min(axis=1) / np.maximum(np.linalg.norm(along, axis=1), np.finfo(float).tiny)
        along = np.maximum(along, 0.0)
        cost = along[:, 0] * (u[s["j0"]] - u[s["node"]]) + along[:, 1] * (u[s["j1"]] - u[s["node"]])
        # Up to rounding a sector holds the velocity or not. The one that misses it by least is for the gap that
        # `checked_rows` allows between two sectors
        order = np.lexsort((cost, -np.minimum(inside, -1e-12), s["node"]))
        k = order[np.r_[True, np.diff(s["node"][order]) > 0]]
        return ConePolicy(velocity, s["node"][k], s["j0"][k], s["j1"][k], *along[k].T)

    def residual(self, u: np.ndarray, after: np.ndarray) -> np.ndarray:
        policy = self.policy(u)
        advection = policy.advection(len(u)) @ u
        running = self._without_p - self._cost.lagrangian(policy.control)
        return (u - after) / self._dt - advection + running - self._diffusion @ u

    def under(self, policy: ConePolicy) -> tuple[csr_matrix, np.ndarray]:
        """``(A, c)``: under this control the residual is ``A u - after / dt + c``."""
        A = self._of_time - policy.advection(len(self._without_p)) - self._diffusion
        return A, self._without_p - self._cost.lagrangian(policy.control)


class HJBGFDMSolver(BaseHJBSolver):
    """
    Generalized finite differences for the HJB equation on a cloud of collocation points.

    Experimental: docs/user/numerical_methods.md has its known limits.

    The derivatives at a point are those of a Taylor polynomial fitted to its neighbours by weighted least squares,
    or, with ``stencil``, of a monotone construction or of the caller's own. Each backward time step is a nonlinear system,
    which ``inner_solver`` solves. Do not move the points between the iterations of a
    coupled solve: the stencil is built at construction, and again only where a solve finds other boundary conditions.
    """

    from mfgarchon.alg.base_solver import SchemeFamily

    _scheme_family = SchemeFamily.GFDM

    _SUPPORTED_BC_TYPES: frozenset = frozenset(
        {
            BCType.DIRICHLET,
            BCType.NEUMANN,
            BCType.NO_FLUX,  # the Neumann row, the segment's value included (#3004)
            BCType.ROBIN,  # only alpha = 0, beta = 1, the row n.grad u = g: `_conditions_at` refuses any other
            # A periodic axis is the geometry's, not a BC type: `_detect_boundary_indices` finds no boundary point on
            # it, and the operator's periodic images make the wrap.
        }
    )

    @property
    def discretization_type(self) -> DiscretizationType:
        """GFDM, for the boundary layer."""
        return DiscretizationType.GFDM

    @property
    def neighborhoods(self) -> dict:
        """Each point's neighbours, by point index (`NeighborhoodBuilder`)."""
        return self._the_fit().neighborhoods

    @property
    def taylor_matrices(self) -> dict:
        """Each point's Taylor matrices, by point index; None where it has fewer neighbours than derivatives."""
        return self._the_fit().taylor_matrices

    @property
    def adaptive_stats(self) -> dict:
        """What ``adaptive_neighborhoods`` enlarged."""
        return self._the_fit().adaptive_stats

    def _the_fit(self) -> NeighborhoodBuilder:
        if self._neighborhood_builder is None:
            raise AttributeError(
                f"{self.hjb_method_name} fits no polynomial, so it has no neighborhoods and no Taylor matrices. solver.rows "
                "holds the stencil."
            )
        return self._neighborhood_builder

    @property
    def rows(self) -> StencilRows:
        """The stencil in use. ``rows.gradient[k] @ u`` is du/dx_k and ``rows.laplacian @ u`` is Delta u, at the nodes
        whose rows `StencilRows` says are read. A time step reads a stencil nowhere else."""
        return self._rows

    def __init__(
        self,
        problem: MFGProblem,
        collocation_points: np.ndarray,
        delta: float = 0.1,
        taylor_order: int = 2,
        weight_function: str = "wendland",
        weight_scale: float = 1.0,
        *,
        newton_tolerance: float | None = None,
        on_inner_failure: str = "raise",
        inner_solver: str | Callable[[HJBStep], np.ndarray] = "newton",
        boundary_indices: np.ndarray | None = None,
        boundary_conditions: BoundaryConditions | None = None,
        stencil: JointSOCP | PositiveQPFan | Callable[[Cloud], StencilRows] | None = None,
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
                derivative, which the diffusion term reads.
            weight_function: The kernel of the least-squares fit: "wendland" (default, C4), "wendland_c2",
                "wendland_c6", "cubic_spline", "gaussian", "uniform", or "phs3" and the like. Where this solver
                rebuilds a stencil (an enlarged or rotated one, or one with ghosts), the support of "wendland" and of
                "cubic_spline" is delta, and "wendland_c2", "wendland_c6" and the "phs" kernels are refused.
            weight_scale: The Gaussian kernel's width at the points whose stencil this solver rebuilds. At every other
                point the width is the length given under ``delta``.
            newton_tolerance: The inner stop's relative tolerance, rtol in `base_hjb.hjb_step_threshold`: a step is solved
                once its residual is within the bound given there and each Dirichlet wall has its value
                (`base_hjb.walls_hold`). Default 1e-6. With fans a step at rounding is solved too
                (`base_hjb.solved_to_rounding`), and without them it is reported, since it can have another root (#2610).
            on_inner_failure: What a time step that is not solved does: "raise" (the default) refuses it; "record" keeps the
                iterate, records the step in ``inner_solve_failures()`` and warns.
            inner_solver: What solves the nonlinear equation of each time step: a callable ``inner_solver(step) -> u``, which
                reads an `HJBStep` and returns its last iterate, or the name of one of the library's at its defaults, as for
                `HJBFDMSolver`. It decides how a step is solved and not what its answer is.
                - 'newton' (default): `InnerNewton`, in full steps where the stencil has fans, and elsewhere with a line
                  search once the Dirichlet nodes have their values
                - 'policy_iteration': `InnerPolicyIteration`, where the stencil has fans
                - 'fixed_point': `InnerFixedPoint`, where no wall has a slope
            boundary_indices: The indices of the boundary points. None finds the points on the faces of the
                collocation domain's box.
            boundary_conditions: A BoundaryConditions, or None to use the problem's, read again at each solve
            stencil: How the weights are built. They are in ``rows``, whatever builds them.
                - None, the default: weighted least squares on a Taylor expansion. **These stencils are not
                  monotone.** Off-centre Laplacian weights can be negative, so the discrete problem has no comparison
                  principle, and a row beside a boundary can give derivatives that oscillate.
                - ``JointSOCP(...)``: non-negative off-centre Laplacian weights and the per-edge cone $\\|D_{ij}\\|_2
                  \\leq (C / h_i) L_{ij}$, solved for each interior row. It runs in 1-D and 2-D. It holds row by row, which
                  does not make the assembled matrix $I/dt - D L + \\alpha D_{grad}$ an M-matrix: a large drift can turn an
                  off-diagonal positive. ``JointSOCP(check_dmp=True)`` warns when a solve's drift is large enough for that,
                  and ``monotonicity_enforcer.verify_assembled_m_matrix`` checks one matrix.
                - ``PositiveQPFan(...)``: the positive Laplacian rows and the guarded fans, whose control is the exact
                  minimiser over a fan's sectors. Every interior row of the matrix under a control is an M-matrix row, for
                  every control, so the scheme is monotone and a step has one solution. It needs two dimensions and a
                  ``SeparableHamiltonian`` with a ``QuadraticControlCost``. It closes Dirichlet faces and homogeneous
                  reflecting faces (no-flux, or Neumann with g = 0) of an axis-aligned box, whole faces in any combination.
                  An obstacle in a domain with a reflecting face, a door, a curved reflecting boundary, a no-flux or Neumann
                  datum not verifiably 0, a Robin face and a periodic face are refused by name; so is a row it cannot build.
                - a function ``stencil(cloud)`` of yours that returns the rows, a `gfdm_components.StencilRows`, for a
                  `gfdm_components.Cloud`, the points with their walls. It is called at construction, and again at a solve
                  that finds other boundary conditions. Rows with ``fans`` need what ``PositiveQPFan`` needs, two
                  dimensions and the quadratic cost. The parameters of the library's own fit, ``delta`` among them unless
                  ``llf_augmentation`` reads it, are refused beside it, and `neighborhoods` and `taylor_matrices` have
                  nothing to read.
                Every stencil is checked, the library's too, and refused where a row that a step reads belongs to another
                equation: it must be 0 on a constant, and exact on linear functions in the gradient and in a wall's slope
                and on quadratic ones in the Laplacian, but for the rows that ``StencilRows.folded`` names. So a point
                without enough neighbours for its fit is refused.
                The library's fit is not checked for its slopes at walls, and one of them can be wrong (#3352). Where the
                neighbours of a wall's node lie on two lines along the wall, a distance h apart, as on a grid with one
                spacing twice the other, the fit gives the slope times $1 / (1 + h^2 / 4)$ at second order, with h in the
                unit of length of the problem. So a condition whose value is not 0 is solved with another value: 1 % off
                at h = 0.2, and far off at h = 10. A ``delta`` that reaches a third line gives the slope, and at third
                order one that reaches a fourth.
                A boundary row is its boundary condition's, and a no-flux or Neumann one is not an M-matrix row, except
                with fans: ``PositiveQPFan`` writes a value-copy row there. Its parameters and ``JointSOCP``'s are
                documented on `gfdm_components.PositiveQPFan` and `gfdm_components.JointSOCP`, and both need cvxpy.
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
                the rebuilt stencil has another kernel (see ``weight_function``).
            use_ghost_nodes: At a Neumann or no-flux point, keep the equation's row, on a stencil with the neighbours
                mirrored across the wall, in place of the condition's own row. The condition's value is not read
                (#2516). **The matrices of a solve leave the mirrored neighbours' weights out, so the Laplacian of
                such a row is about half the true one, at every resolution (#3085).** It takes precedence over
                use_local_coordinate_rotation, and is refused with a ``stencil``.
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

        by_a_function = callable(stencil) and not isinstance(stencil, type)
        if not (stencil is None or by_a_function or isinstance(stencil, (JointSOCP, PositiveQPFan))):
            raise TypeError(
                f"HJBGFDMSolver: stencil is {stencil!r}; it takes None, JointSOCP(...), PositiveQPFan(...) or a function "
                "stencil(cloud) -> StencilRows, all from mfgarchon.alg.numerical.gfdm_components."
            )
        self.stencil = stencil
        self.hjb_method_name = "GFDM" if stencil is None else f"GFDM-{name_of(stencil)}"
        if by_a_function:
            given = {
                "taylor_order": taylor_order,
                "weight_function": weight_function,
                "weight_scale": weight_scale,
                "adaptive_neighborhoods": adaptive_neighborhoods,
                "k_min": k_min,
                "max_delta_multiplier": max_delta_multiplier,
                "k_neighbors": k_neighbors,
                "neighborhood_mode": neighborhood_mode,
                "use_local_coordinate_rotation": use_local_coordinate_rotation,
                "use_ghost_nodes": use_ghost_nodes,
                "use_wind_dependent_bc": use_wind_dependent_bc,
                "obstacle_sdf": obstacle_sdf,
                "visibility_samples": visibility_samples,
                "visibility_margin": visibility_margin,
            } | ({} if llf_augmentation else {"delta": delta})
            defaults = inspect.signature(HJBGFDMSolver.__init__).parameters
            unread = [name for name, value in given.items() if value != defaults[name].default]
            if unread:
                raise ValueError(
                    f"HJBGFDMSolver(stencil={name_of(stencil)}): the library's own constructions alone read "
                    f"{', '.join(unread)}. A function builds its rows itself, so leave them out."
                )

        self.collocation_points = collocation_points
        self.n_points = collocation_points.shape[0]
        self.dimension = collocation_points.shape[1]
        self.delta = delta
        self.taylor_order = taylor_order
        self.weight_function = weight_function
        self.weight_scale = weight_scale

        self.on_inner_failure = on_inner_failure
        self.newton_tolerance = checked_inner_tolerance(newton_tolerance, "newton_tolerance", "HJBGFDMSolver")

        self.inner_solver = checked_inner_solver(inner_solver, "HJBGFDMSolver")
        if isinstance(stencil, PositiveQPFan):
            self._refuse_outside_positive_qp_fan_scope()
        self._visibility: dict[str, Any] = {
            "obstacle_sdf": obstacle_sdf,
            "visibility_samples": visibility_samples,
            "visibility_margin": visibility_margin,
        }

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
        # A type GFDM writes no row for (REFLECTING, EXTRAPOLATION_*) is refused here. A Robin condition passes, and
        # `_conditions_at` refuses the coefficients that have no row.
        self._validate_bc_support(self.boundary_conditions)
        self.interior_indices = np.setdiff1d(np.arange(self.n_points), self.boundary_indices)

        # The drift above which an interior row stops being an M-matrix row, computed once, and whether the user has
        # been told
        self._dmp_alpha_crit: float | None = None
        self._dmp_warned = False

        # The volatility of the running solve, a number or one value per point, which every diffusion term reads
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

        self.adaptive_neighborhoods = adaptive_neighborhoods
        self.max_delta_multiplier = max_delta_multiplier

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

        self._gfdm_operator = (
            None
            if by_a_function
            else TaylorOperator(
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
        )

        self._boundary_handler = BoundaryHandler(
            collocation_points=collocation_points,
            dimension=self.dimension,
            domain_bounds=self.domain_bounds,
            geometry=self._collocation_geometry,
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

        self._images = points_with_images(collocation_points, self._collocation_geometry)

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
                cloud=self._images,
            )
            self._points_are_grid_nodes = points_are_grid_nodes(collocation_points, self._mapper.nodes)
        self._measure = self._collocation_measure()
        if self.llf_augmentation:
            self._llf_sigma_eff = self._compute_llf_sigma_eff()

        # With a function for a stencil nothing is fitted
        self._neighborhood_builder: NeighborhoodBuilder | None = None
        if not by_a_function:
            self.multi_indices = self._gfdm_operator.multi_indices
            self.n_derivatives = len(self.multi_indices)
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
                n_derivatives=self.n_derivatives,
                multi_indices=self.multi_indices,
                gfdm_operator=self._gfdm_operator,
                use_local_coordinate_rotation=self._use_local_coordinate_rotation,
                boundary_handler=self._boundary_handler,
                **self._visibility,
            )
            self._neighborhood_builder.build_neighborhood_structure()
            self._boundary_handler.neighborhoods = self.neighborhoods

            # Before the Taylor matrices are built, since this adds points to the neighbourhoods
            if self._use_ghost_nodes:
                # By each point's own type, so with mixed conditions a wall is mirrored and a Dirichlet exit is not.
                self._boundary_handler.apply_ghost_nodes_to_neighborhoods(
                    bc_type_for_point=self._get_bc_type_for_point,
                )
            elif self._use_local_coordinate_rotation:
                self._boundary_handler.apply_local_coordinate_rotation()

            # Which rows a point enters
            self._neighborhood_builder.build_reverse_neighborhoods()

            self._neighborhood_builder.build_taylor_matrices()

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
                cloud=self._images,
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

        self._positive_qp_fan: PositiveQPFanOperator | None = None
        self._install_rows()
        self._rows_are_for: BoundaryConditions | None = self.boundary_conditions

    @property
    def _said(self) -> str:
        """What a refusal calls this solver."""
        return "HJBGFDMSolver" if self.stencil is None else f"HJBGFDMSolver(stencil={name_of(self.stencil)})"

    def _install_rows(self) -> None:
        """Build the stencil's rows for the walls as they are now, check them, and give them to the steps."""
        head = self._said
        points, periods = np.array(self.collocation_points, dtype=float), np.zeros(self.dimension)
        for axis, period in periodic_axes(self._collocation_geometry).items():
            periods[axis] = period
        places, node = (a.copy() for a in self._images)
        walls = [
            BoundaryNode(i, segment, np.array(normal, dtype=float))
            for i, _, segment, normal in self._classified_boundary_points()
        ]
        # The check reads them after a caller's function has
        for handed in (points, periods, places, node, *(wall.normal for wall in walls)):
            handed.flags.writeable = False
        cloud = Cloud(
            points=points,
            boundary=tuple(walls),
            periods=periods,
            points_with_images=(places, node),
        )
        advice, fitted = None, self.stencil is None or isinstance(self.stencil, JointSOCP)
        if isinstance(self.stencil, PositiveQPFan):
            given = self._positive_qp_fan_rows(self.stencil)
        elif fitted:
            given, advice = self._fitted_rows(cloud), self._what_the_fit_lacks
        else:
            given = self.stencil(cloud)
        if getattr(given, "fans", None) is not None:
            self._refuse_outside_the_scope_of_fans(head)
        # The fit's slope at a wall whose neighbours lie on two lines is not exact (see ``stencil``)
        self._rows = checked_rows(given, cloud, np.flatnonzero(self._pde_rows()), head, advice, exact_slopes=not fitted)

    def _fitted_rows(self, cloud: Cloud) -> StencilRows:
        """The rows of the least-squares fit, and `JointSOCP`'s at the interior nodes where that is the stencil."""
        builder, placed = self._neighborhood_builder, self._joint_socp_stencils
        rotations = self._boundary_handler.boundary_rotations
        of_the_equation = self._pde_rows()
        stencils: dict[int, dict] = {}
        for i in range(self.n_points):
            weights = None
            if placed is not None and placed.has_stencil(i):
                weights = placed.get_weights_dict(i)
            elif i in rotations or of_the_equation[i]:
                # The solver's own neighbourhoods, which may be enlarged or turned or hold ghosts. None where they are the
                # operator's
                weights = builder.compute_derivative_weights_from_taylor(i, rotations)
            if weights is None:
                weights = self._gfdm_operator.get_derivative_weights(i)
            if weights is not None:
                stencils[i] = weights
        n = self.n_points
        half_a_turn = np.where(cloud.periods > 0, cloud.periods / 2 * (1 - 1e-9), np.inf)
        past_it = [i for i, w in stencils.items() if np.any(np.abs(w["displacements"]) >= half_a_turn)]
        return StencilRows(
            laplacian=closed_rows(stencils, n),
            gradient=[closed_rows(stencils, n, axis) for axis in range(self.dimension)],
            folded=np.array(sorted({*past_it, *self._boundary_handler.ghost_node_map}), dtype=int),
        )

    def _what_the_fit_lacks(self, nodes: np.ndarray) -> str:
        """What a refusal says of nodes where the rows are not exact."""
        if self._joint_socp_stencils is not None and self._joint_socp_stencils.has_stencil(nodes[0]):
            return "CLARABEL solved their programs no more closely. Another delta or k_neighbors gives them others."
        found = []
        for i in nodes[:10]:
            fit = self.taylor_matrices.get(i) or self._gfdm_operator.get_taylor_data(i)
            kernel = np.ones(self.neighborhoods[i]["size"]) if fit is None else np.diag(fit["sqrt_W"])
            count = int(np.count_nonzero(kernel)) - 1
            found.append((count, count if fit is None else int(fit["rank"])))
        return (
            f"In that order, they have {[n for n, _ in found]} neighbours with a weight, which determine at most "
            f"{[rank for _, rank in found]} of the {self.n_derivatives} derivatives that the fit of order "
            f"{self.taylor_order} needs. Use a larger delta or k_neighbors."
        )

    def _positive_qp_fan_rows(self, parameters: PositiveQPFan) -> StencilRows:
        faces, reflecting = self._positive_qp_fan_closure()
        self._positive_qp_fan = PositiveQPFanOperator(
            self.collocation_points,
            self.interior_indices,
            parameters,
            reflecting_faces=faces,
            reflecting_nodes=reflecting,
            **self._visibility,
        )
        logger.info(f"PositiveQPFan: {len(self.interior_indices)} interior rows, {self._positive_qp_fan.report}")
        return self._positive_qp_fan.rows()

    def _refuse_outside_positive_qp_fan_scope(self) -> None:
        """Refuse what ``PositiveQPFan`` cannot make monotone. A geometry with a periodic axis is refused here: its
        closure is built for the faces of a box, and a periodic axis has none, so the boundary loop of
        `_positive_qp_fan_closure` would find nothing to refuse."""
        head = "HJBGFDMSolver(stencil=PositiveQPFan(...))"
        self._refuse_outside_the_scope_of_fans(head)
        periodic = sorted(periodic_axes(self.problem.geometry))
        if periodic:
            raise ValueError(
                f"{head}: {type(self.problem.geometry).__name__} declares axes {periodic} periodic, and the scheme closes "
                "the faces of a box, not a periodic face (#2713)."
            )

    def _refuse_outside_the_scope_of_fans(self, head: str) -> None:
        from mfgarchon.core.hamiltonian import QuadraticControlCost, why_the_cost_is_not_the_hamiltonians

        if self.dimension != 2:
            raise ValueError(
                f"{head} is two-dimensional: a fan is angular, and this cloud has dimension {self.dimension} (#1689). "
                "Use stencil=JointSOCP()."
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
                f"which is not ({why}) (#1689, #2901). Use stencil=JointSOCP()."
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
        """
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
        return faces_reflecting, np.asarray(reflecting, dtype=int)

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
        if live_bc is None or live_bc is self._rows_are_for:
            return
        self._rows_are_for = None  # until the new walls have their rows: a solve after a refusal starts here again
        self.boundary_conditions = live_bc
        # create_bc_config reads the handler's own reference. The normals are the geometry's, and stay.
        self._boundary_handler.boundary_conditions = live_bc
        self._bc_config = self._boundary_handler.create_bc_config()
        self._preclassify_boundary_points()
        if len(self.boundary_indices):  # the walls' rows are the stencil's too
            self._install_rows()
        self._rows_are_for = live_bc

    def _preclassify_boundary_points(self) -> None:
        """Match every boundary point to its segment and its normal, under mixed conditions.

        - ``self._bc_segment_per_point[i]``: the BCSegment that applies to ``i``.
        - ``self._bc_normal_per_point[i]``: the outward unit normal the owner gives with the point's face: the face's
          own where the faces are read from a box, the SDF's normal at the point where they are read from
          ``domain_sdf`` (``BoundaryConditions.face_segments_at_point``).

        A point on no face, or that no segment holds, is an error here and not a zero Jacobian row found during the
        solve. A uniform condition needs no match.
        """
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
            normal = next(n for _, seg, n in readings if _same_bc_row(seg, segment))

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

    def _compute_derivatives_vectorized(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        The gradient and the Laplacian at every point, by the stencil's rows.

        Args:
            u: The values at the points, shape (N,)

        Returns:
            The gradient, shape (N, d), and the Laplacian, shape (N,)
        """
        return np.column_stack([D @ u for D in self.rows.gradient]), self.rows.laplacian @ u

    def assemble_hjb_iteration_matrix(self, grad_u: np.ndarray):
        """The interior matrix of a Newton step at a given gradient,
        ``I/dt + Σ_d diag(∂H/∂p_d) D_grad[d] - diag(σ²/2) D_lap``, in CSR, to check whether it is an M-matrix.

        ∂H/∂p is taken at m = 0 and t = 0, so this is a solve's matrix only where ∂H/∂p depends on neither, as for
        a separable quadratic H. No solve calls it.

        Args:
            grad_u: The gradient, shape (N, d)
        """
        if self.rows.gradient is None:
            raise ValueError(
                "assemble_hjb_iteration_matrix: this stencil has fans and no gradient, which the matrix reads."
            )
        return self._newton_matrix(grad_u, np.zeros(self.n_points), 0.0)

    def _newton_matrix(self, grad_u: np.ndarray, m: np.ndarray, time: float):
        """``I/dt + Σ_d diag(∂H/∂p_d) D_grad[d] - diag(σ²/2) D_lap`` in CSR, before the walls' rows, at the gradient
        ``grad_u``, (N, d), and the density ``m``, (N,)."""
        return assemble_hjb_jacobian_diag(
            H_class=self.problem.hamiltonian_class,
            x=self.collocation_points,
            m=m,
            p=grad_u,
            volatility=self._sigma_for_assembly(),
            t=time,
            dt=self.problem.T / self.problem.Nt,
            D_grad=self.rows.gradient,
            D_lap=self.rows.laplacian,
        )

    def _maybe_warn_dmp(self, u_current: np.ndarray) -> None:
        """Warn once where the drift is large enough that the assembled matrix may stop being an M-matrix, under
        ``JointSOCP(check_dmp=True)``. The solve is unchanged.

        A feasible joint SOCP row does not make ``I/dt - D L + α · D_grad`` an M-matrix: the drift term turns an
        off-diagonal positive once ``|α|`` exceeds ``D min_edge(L_ij / ‖D_grad_ij‖)``
        (:func:`critical_drift_for_dmp`). So the discrete maximum principle holds only where diffusion dominates.

        The drift is read where the step's own matrix is formed, as Newton's method does at each iterate, and from each
        level that a step returns, as ``|grad u| / lambda`` with the control cost's ``lambda``. That is the drift only where the Hamiltonian and its quadratic cost are as the library ships
        them (`why_the_drift_is_not_the_control_costs`); elsewhere the check is not run, and says so once (#2966).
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
        if self._dmp_alpha_crit is None:
            from mfgarchon.alg.numerical.gfdm_components.monotonicity_enforcer import critical_drift_for_dmp

            sigma = self._sigma_for_assembly()
            diffusion_coeff = (
                diffusion_from_volatility(sigma, kind="field")
                if isinstance(sigma, np.ndarray)
                else diffusion_from_volatility(sigma)
            )
            self._dmp_alpha_crit = critical_drift_for_dmp(
                self.rows.laplacian, self.rows.gradient, diffusion_coeff, interior_indices=self.interior_indices
            )
        lambda_val = self._control_cost_lambda()
        grad = self._compute_derivatives_vectorized(u_current)[0]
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
        """``(bc_enum, segment, normal)`` of boundary point ``i``.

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
        else:
            normal = self._boundary_handler.compute_outward_normal(i)
        segment = (
            self.boundary_conditions.uniform_segment
            if isinstance(self.boundary_conditions, BoundaryConditions)
            else None
        )
        return bc_enum, segment, normal

    def _keeps_pde_row(self, i: int, bc_enum: BCType) -> bool:
        """Whether boundary point ``i``, classified ``bc_enum``, keeps its PDE row rather than taking the BC's: a
        NEUMANN or NO_FLUX point under ghost nodes. `_conditions_at` and `_pde_rows` read it here."""
        return (
            bc_enum in (BCType.NEUMANN, BCType.NO_FLUX)
            and self._use_ghost_nodes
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

    def _compute_llf_sigma_eff(self) -> np.ndarray:
        """The volatility with the Lax-Friedrichs viscosity in it, at each point.

        ``nu_i = max(0, C l_H(i) delta - sigma^2/2)`` and ``sigma_eff_i = sqrt(sigma^2 + 2 nu_i)``, with C =
        ``llf_cone_constant`` and l_H = ``llf_l_H``. Where the bracket is negative, sigma_eff_i is sigma. delta
        stands for the stencil's size; under neighborhood_mode "knn" and "hybrid" a neighbour can lie beyond it.

        Computed once per solve, not per sweep or Newton iteration: a viscosity that followed the iterate would
        feed back on it.
        """
        sigma = self._sigma_without_llf()
        D_base = (
            diffusion_from_volatility(sigma, kind="field")
            if isinstance(sigma, np.ndarray)
            else diffusion_from_volatility(sigma)
        )

        nu_i = np.maximum(0.0, self._llf_cone_constant * self._llf_l_H * self.delta - D_base)

        return np.sqrt(sigma**2 + 2.0 * nu_i)

    def _sigma_for_assembly(self) -> float | np.ndarray:
        """The volatility that every assembly reads: a number, or one value per point."""
        if self.llf_augmentation and self._llf_sigma_eff is not None:
            return self._llf_sigma_eff
        return self._sigma_without_llf()

    def _sigma_without_llf(self) -> float | np.ndarray:
        """The running solve's volatility, or before a solve the problem's own. A problem's own field is indexed by the grid
        exactly when its domain is a grid."""
        if self._solve_sigma is not None:
            return self._solve_sigma
        return self._resolve_sigma_for_solve(
            None, is_meshfree_input=getattr(self.problem, "domain_type", None) != "grid"
        )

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
        self._solve_sigma = None
        # None stays None, so the problem's own volatility keeps its problem-geometry indexing in
        # _resolve_sigma_for_solve.
        if volatility is not None or volatility_kind is not None:
            volatility, volatility_kind = resolve_volatility_override(
                volatility, volatility_kind, problem=self.problem, consumer="HJBGFDMSolver.solve_hjb_system"
            )
            if volatility_kind == "tensor":
                raise NotImplementedError(_TENSOR_VOLATILITY_REFUSAL)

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
        is_meshfree_input = self._density_is_at_collocation_points(M_density)

        # S is the only term a caller adds. V and f(m) are the Hamiltonian's and enter through it.
        self._mms_source_fn: Callable[[int], np.ndarray] | None = None
        if source_term is not None:
            _dt = self.problem.T / self.problem.Nt
            _x = self.collocation_points
            from_nodes = None if is_meshfree_input else self._grid_mapper()

            def _source_at(n: int, _dt: float = _dt, _x: np.ndarray = _x) -> np.ndarray:
                # h_eval adds its source to the left-hand side, `-u_t + H + additive_source - D lap u = 0`, and S stands
                # on the right, so additive_source = -S.
                s_n = np.asarray(
                    evaluate_solver_source(
                        source_term,
                        t=n * _dt,
                        x=_x,
                        dimension=self.problem.dimension,
                        hjb_step=n,
                        from_nodes=from_nodes,
                    ),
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
        from mfgarchon.utils.progress import create_progress_bar, should_show_progress

        for n in create_progress_bar(
            range(n_time_points - 2, -1, -1), verbose=should_show_progress(show_progress), desc="HJB (backward)"
        ):
            U_solution_collocation[n, :] = self._solve_timestep(
                U_solution_collocation[n + 1, :],
                density_the_hjb_step_reads(M_collocation, n),
                n,
                additive_source=None if self._mms_source_fn is None else self._mms_source_fn(n),
            )
            self._maybe_warn_dmp(U_solution_collocation[n, :])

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

    def _solve_timestep(
        self, u_next: np.ndarray, m: np.ndarray, time_idx: int, additive_source: np.ndarray | None = None
    ) -> np.ndarray:
        """One time step, by ``inner_solver``: an `HJBStep` of the stencil's rows, in which the equation at a wall with a
        slope is ``n . grad u = g`` and at a Dirichlet one ``u = g``.

        Args:
            u_next: u at the next time level, (N,)
            m: The density that the step reads, (N,)
            time_idx: The level the step solves for
            additive_source: What is added to H, (N,), or None
        """
        time, sigma = time_idx * (self.problem.T / self.problem.Nt), self._sigma_for_assembly()
        walls, slope_rows, values = self._conditions_at(time)
        H, x, dt = self.problem.hamiltonian_class, self.collocation_points, float(self.problem.T / self.problem.Nt)

        def with_the_walls(matrix: Any) -> Any:
            return _with_the_walls_rows(matrix, walls, slope_rows, self.rows.normal_derivative)

        control: Any = None  # without fans `_refuse_a_step_without_controls` comes before either is called
        equation: Any = None
        if self.rows.fans is None:

            def pde(u: np.ndarray, after: np.ndarray) -> np.ndarray:
                grad_u, lap_u = self._compute_derivatives_vectorized(u)
                return assemble_hjb_residual(
                    H_class=H,
                    x=x,
                    m=m,
                    p=grad_u,
                    lap_u=lap_u,
                    volatility=sigma,
                    t=time,
                    u_t=(after - u) / dt,
                    additive_source=additive_source,
                )

            def matrix(u: np.ndarray, F: Callable[[np.ndarray], np.ndarray]) -> Any:
                self._maybe_warn_dmp(u)
                return with_the_walls(self._newton_matrix(self._compute_derivatives_vectorized(u)[0], m, time))

        else:
            without_p = eval_H_batch(H, x, m, np.zeros((self.n_points, self.dimension)), time)
            if additive_source is not None:
                without_p = without_p + additive_source
            by_fans = _StepOnFans(
                self.rows, H.control_cost, diffusion_from_volatility(sigma, kind="field"), without_p, dt
            )
            pde = by_fans.residual

            def matrix(u: np.ndarray, F: Callable[[np.ndarray], np.ndarray]) -> Any:
                return with_the_walls(by_fans.under(by_fans.policy(u))[0])

            def under(velocity: np.ndarray, after: np.ndarray) -> tuple[Any, np.ndarray]:
                A, c = by_fans.under(by_fans.policy_of(velocity))
                return with_the_walls(A), np.where(walls | slope_rows, values, after / dt - c)

            control, equation = lambda u, F: by_fans.control(u), under

        return solve_a_step(
            self,
            u_next=u_next,
            guess=u_next,
            density=m,
            time=time,
            t_idx=int(time_idx),
            measure=self._measure,
            pde=pde,
            matrix=matrix,
            control=control,
            equation=equation,
            walls=walls,
            wall_values=values,
            a_row_reads_u=walls,
            slope_rows=slope_rows,
            normal_derivative=self.rows.normal_derivative,
            convex=self.rows.fans is not None,
            line_search="once the walls hold",
            rounding_solves=self.rows.fans is not None,
            refuse_without_controls=self._refuse_a_step_without_controls,
        )

    def _refuse_a_step_without_controls(self) -> None:
        if self.rows.fans is None:
            raise NotImplementedError(
                f"{self._said}: this step has no controls to iterate on. They are a stencil's whose StencilRows has fans, as "
                "PositiveQPFan()'s has, since the equation under a control is then monotone. inner_solver='newton' solves the "
                "step, and so can an inner_solver(step) -> u of your own."
            )

    def _conditions_at(self, time: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(walls, slope_rows, values)``, (N,) each: the nodes whose row is ``u = g``, those whose row is ``n . grad u = g``, and
        g. A Robin condition is refused unless its alpha is 0 and its beta 1, which is the second of these."""
        walls, slope_rows = np.zeros(self.n_points, dtype=bool), np.zeros(self.n_points, dtype=bool)
        values = np.zeros(self.n_points)
        for i, bc_enum, segment, _ in self._classified_boundary_points():
            if self._keeps_pde_row(i, bc_enum):
                continue
            if bc_enum is BCType.ROBIN:
                alpha, beta = (1.0, 0.0)
                if segment is not None:
                    alpha, beta = segment_robin_coefficients(segment, where=f"HJB-GFDM's Robin row of {segment.name!r}")
                if (alpha, beta) != (0.0, 1.0):
                    raise NotImplementedError(
                        f"HJBGFDMSolver: the Robin condition at boundary point {i} has alpha={alpha!r} and beta={beta!r}. The "
                        "row of a wall is n . grad u = g, which is alpha=0 and beta=1, and no other is written (#1118)."
                    )
            elif bc_enum not in (BCType.DIRICHLET, BCType.NEUMANN, BCType.NO_FLUX):
                raise ValueError(
                    f"HJBGFDMSolver: the condition at boundary point {i} is {bc_enum!r}, which has no row."
                )
            (walls if bc_enum is BCType.DIRICHLET else slope_rows)[i] = True
            if segment is not None:
                values[i] = float(segment.get_value(self.collocation_points[i], t=time))
        return walls, slope_rows, values
