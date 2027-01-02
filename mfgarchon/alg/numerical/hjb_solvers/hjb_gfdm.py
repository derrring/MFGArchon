from __future__ import annotations

import importlib.util
import inspect
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.sparse import csr_matrix, diags, eye

from mfgarchon.alg.base_solver import refuse_another_number_of_levels
from mfgarchon.alg.numerical.gfdm_components import (
    GridCollocationMapper,
    JointSOCP,
    PositiveLaplacianWithAdvectionFans,
)
from mfgarchon.alg.numerical.gfdm_components.gfdm_strategies import points_with_images
from mfgarchon.alg.numerical.gfdm_components.positive_laplacian_with_advection_fans import ConePolicy, cone_policy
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
    discount_factors,
)
from .inner_solvers import checked_inner_solver, solve_a_step

logger = get_logger(__name__)

CVXPY_AVAILABLE = importlib.util.find_spec("cvxpy") is not None

if TYPE_CHECKING:
    from collections.abc import Callable

    from mfgarchon.core.hamiltonian import QuadraticControlCost
    from mfgarchon.core.mfg_problem import MFGProblem, SpatialMeasure

    from .inner_solvers import HJBStep


_TENSOR_VOLATILITY_REFUSAL = (
    "HJBGFDMSolver does not support a tensor volatility (volatility_kind='tensor'). "
    "The GFDM Laplacian target (e_lap in joint_socp.py) has zero weight on "
    "the cross-derivative column, so off-diagonal D_ij d^2u/dx_i dx_j "
    "terms would be dropped (Issue #1079). HJBSemiLagrangianSolver discretises that "
    "term, measured first order on an off-diagonal Sigma (Issue #2198), and reads a "
    "constant tensor volatility from the same problem. Otherwise pass a scalar volatility "
    "or a scalar-valued field (volatility_kind='field')."
)


def _checked_diffusion_min(value: Any, n: int) -> np.ndarray:
    """``diffusion_min`` as one value per point."""
    least = np.asarray(value)
    if least.dtype.kind not in "iuf" or least.shape not in ((), (n,)) or not np.all((least >= 0) & (least < np.inf)):
        given = f"an array of shape {least.shape} and type {least.dtype}" if least.ndim else repr(value)
        if least.size > 1 and least.dtype.kind in "iuf":
            given += f" with values from {np.min(least)} to {np.max(least)}"
        raise ValueError(
            f"HJBGFDMSolver: diffusion_min is {given}, and it takes a number or an array of shape ({n},), one value per "
            "point, each finite and at least 0."
        )
    return np.broadcast_to(least.astype(float), (n,))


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

    The derivatives at a point are weighted sums over its neighbours, and ``stencil`` gives the weights: a fitted Taylor
    polynomial, a monotone construction, or a function of the caller's own. Each backward time step is a nonlinear system,
    which ``inner_solver`` solves. Do not move the points between the iterations of a coupled solve: the stencil is built at
    construction, and again only where a solve finds other boundary conditions.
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
    def rows(self) -> StencilRows:
        """The stencil in use. ``rows.gradient[k] @ u`` is du/dx_k and ``rows.laplacian @ u`` is Delta u, at the nodes
        whose rows `StencilRows` says are read. A time step reads a stencil nowhere else."""
        return self._rows

    def __init__(
        self,
        problem: MFGProblem,
        collocation_points: np.ndarray,
        *,
        stencil: Callable[[Cloud], StencilRows],
        newton_tolerance: float | None = None,
        on_inner_failure: str = "raise",
        inner_solver: str | Callable[[HJBStep], np.ndarray] = "newton",
        boundary_indices: np.ndarray | None = None,
        boundary_conditions: BoundaryConditions | None = None,
        collocation_geometry: object | None = None,
        diffusion_min: float | np.ndarray | None = None,
    ):
        """
        Args:
            problem: The MFG problem. A tensor volatility is refused: the stencils have no cross derivative.
            collocation_points: The points, shape (N, d)
            stencil: What builds the weights of the gradient and the Laplacian, a function ``stencil(cloud)`` that returns
                a `gfdm_components.StencilRows` for a `gfdm_components.Cloud`, the points with their walls. The library has
                three, in ``mfgarchon.alg.numerical.gfdm_components``, and one of your own enters in the same way:
                - ``TaylorLeastSquares(delta=...)``: weighted least squares on a Taylor expansion. Not monotone.
                - ``JointSOCP(TaylorLeastSquares(...))``: non-negative off-centre Laplacian weights and the per-edge cone
                  $\\|D_{ij}\\|_2 \\leq (C / h_i) L_{ij}$ at each interior row, in 1-D and 2-D. The assembled matrix
                  $I/dt - D L + \\alpha D_{grad}$ is an M-matrix up to a drift, which its ``check_dmp=True`` watches, and
                  ``monotonicity_enforcer.verify_assembled_m_matrix`` checks one matrix.
                - ``PositiveLaplacianWithAdvectionFans(...)``: a monotone scheme in two dimensions, whose control is the
                  exact minimiser over the sectors of a fan.
                It is called at construction, and again at a solve that finds other boundary conditions. Rows with ``fans``
                need two dimensions and a ``SeparableHamiltonian`` with a ``QuadraticControlCost``.
                Every stencil is checked, the library's too, and refused where a row that a step reads belongs to another
                equation: it must be 0 on a constant, and exact on linear functions in the gradient and in a wall's slope
                and on quadratic ones in the Laplacian, but for the rows that ``StencilRows.folded`` names. So a point
                without enough neighbours for its fit is refused.
                A boundary row is its boundary condition's, and a no-flux or Neumann one is not an M-matrix row, except
                with fans.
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
            collocation_geometry: The geometry the points lie in, where it is not the problem's. It must declare the
                same periodic axes as the problem's; a geometry with periodic axes (e.g. Hyperrectangle(bounds,
                periodic_dims=(0, 1))) makes the neighbourhoods wrap.
            diffusion_min: The least diffusion coefficient at each point, a number or an array (N,): D = sigma^2/2 is raised
                to it where it is below. None, the default, leaves D as it is. The HJB equation that is solved has this
                diffusion, and the Fokker-Planck solver does not learn of it. The local Lax-Friedrichs viscosity is
                ``C * l_H * delta``, with ``l_H`` a bound on |dH/dp| at each point and ``delta`` the size of a
                neighbourhood: it keeps ``l_H delta / (2 D)`` at most 1 / (2 C).
        """
        super().__init__(problem)

        # The stencils' Laplacian has no cross-derivative column, so an off-diagonal D_ij d^2u/dx_i dx_j is never
        # discretized: a tensor volatility is refused rather than solved as if it were isotropic.
        if getattr(self.problem, "volatility_kind", None) == "tensor":
            raise NotImplementedError(_TENSOR_VOLATILITY_REFUSAL)

        if not callable(stencil) or isinstance(stencil, type):
            raise TypeError(
                f"HJBGFDMSolver: stencil is {stencil!r}, and it takes a function stencil(cloud) -> StencilRows: your own, or "
                "TaylorLeastSquares(delta=...), JointSOCP(TaylorLeastSquares(...)) or "
                "PositiveLaplacianWithAdvectionFans(...) from mfgarchon.alg.numerical.gfdm_components."
            )
        self.stencil = stencil
        self.hjb_method_name = f"GFDM-{name_of(stencil)}"

        self.collocation_points = collocation_points
        self.n_points = collocation_points.shape[0]
        self.dimension = collocation_points.shape[1]

        self.on_inner_failure = on_inner_failure
        self.newton_tolerance = checked_inner_tolerance(newton_tolerance, "newton_tolerance", "HJBGFDMSolver")

        self.inner_solver = checked_inner_solver(inner_solver, "HJBGFDMSolver")

        # Boundary detection and the operator's periodic wrap read the periodic axes of this one object. Read from two,
        # a periodic problem with a non-periodic collocation domain has neither a boundary row nor a wrap on that axis.
        self._collocation_geometry = collocation_geometry if collocation_geometry is not None else problem.geometry
        self._refuse_collocation_topology_disagreeing_with_problem()

        if boundary_indices is not None:
            given = np.asarray(boundary_indices)
            if given.size and given.dtype.kind not in "iu":
                raise TypeError(
                    f"HJBGFDMSolver: boundary_indices holds values of type {given.dtype}, and it takes the integer indices "
                    "of the boundary points, which np.flatnonzero(mask) gives for a mask."
                )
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
            self._boundary_conditions = boundary_conditions
        # A type GFDM writes no row for (REFLECTING, EXTRAPOLATION_*) is refused here. A Robin condition passes, and
        # `_conditions_at` refuses the coefficients that have no row.
        self.boundary_conditions = self.get_boundary_conditions()
        self.interior_indices = np.setdiff1d(np.arange(self.n_points), self.boundary_indices)

        # The drift above which an interior row stops being an M-matrix row, computed once, and whether the user has
        # been told
        self._dmp_alpha_crit: float | None = None
        self._dmp_warned = False

        # The volatility of the running solve, a number or one value per point, which every diffusion term reads
        self._solve_sigma: float | np.ndarray | None = None
        self._diffusion_min = None if diffusion_min is None else _checked_diffusion_min(diffusion_min, self.n_points)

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

        if isinstance(stencil, PositiveLaplacianWithAdvectionFans):  # before its rows, which take long
            self._refuse_outside_the_scope_of_fans(self._said)
        self._install_rows()
        self._rows_are_for: BoundaryConditions | None = self.boundary_conditions

    @property
    def _said(self) -> str:
        """What a refusal calls this solver."""
        return f"HJBGFDMSolver(stencil={name_of(self.stencil)})"

    def _install_rows(self) -> None:
        """Build the stencil's rows for the walls as they are now, check them, and give them to the steps."""
        head = self._said
        points, periods = np.array(self.collocation_points, dtype=float), np.zeros(self.dimension)
        for axis, period in periodic_axes(self._collocation_geometry).items():
            periods[axis] = period
        places, node = (a.copy() for a in self._images)
        box = self._box()
        walls = tuple(
            BoundaryNode(wall.index, wall.condition, np.array(wall.normal, dtype=float))
            for wall in self._walls_as_they_are()
        )
        # The check reads them after a caller's function has
        for handed in (points, periods, places, node, *(wall.normal for wall in walls)):
            handed.flags.writeable = False
        if box is not None:
            box.flags.writeable = False
        cloud = Cloud(points=points, boundary=walls, periods=periods, points_with_images=(places, node), box=box)
        given = self.stencil(cloud)
        if getattr(given, "fans", None) is not None:
            self._refuse_outside_the_scope_of_fans(head)
        self._rows, self._walls = checked_rows(given, cloud, head), walls

    def _refuse_outside_the_scope_of_fans(self, head: str) -> None:
        from mfgarchon.core.hamiltonian import QuadraticControlCost, why_the_cost_is_not_the_hamiltonians

        if self.dimension != 2:
            raise ValueError(
                f"{head} is two-dimensional: a fan is angular, and this cloud has dimension {self.dimension} (#1689). "
                "TaylorLeastSquares(...) takes any dimension, and JointSOCP(TaylorLeastSquares(...)) one or two."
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
                f"which is not ({why}) (#1689, #2901). Use stencil=JointSOCP(TaylorLeastSquares(...))."
            )

    def _refresh_boundary_conditions_if_changed(self) -> None:
        """Take up the problem's boundary conditions where they changed since the last solve.

        On a geometry that declares none, the components' ``boundary_conditions`` can be given after this solver is
        built. A condition passed to the constructor stays.
        """
        live_bc = self.get_boundary_conditions()
        if live_bc is None or live_bc is self._rows_are_for:
            return
        self._rows_are_for = None  # until the new walls have their rows: a solve after a refusal starts here again
        self.boundary_conditions = live_bc
        if len(self.boundary_indices):  # the walls' rows are the stencil's too
            self._install_rows()
        self._rows_are_for = live_bc

    def _box(self) -> np.ndarray | None:
        """`Cloud.box`: the bounds at whose faces, but for those of a periodic axis, `_detect_boundary_indices` finds walls."""
        if self.boundary_conditions is not None and self.boundary_conditions.domain_sdf is not None:
            return None
        try:
            box = np.array(self._get_domain_bounds_for_detection(), dtype=float)
        except (TypeError, ValueError):  # the ``bounds`` of a caller's own geometry, which may be of any form
            return None
        return box if box.shape == (self.dimension, 2) else None

    def _walls_as_they_are(self) -> tuple[BoundaryNode, ...]:
        """Every boundary point with its condition and its outward normal.

        A point on no face, or that no segment holds, is an error here and not a zero Jacobian row found during the
        solve. A uniform condition needs no match.
        """
        if len(self.boundary_indices) == 0:
            return ()
        if self.boundary_conditions is None:
            raise ValueError(
                f"HJBGFDMSolver: {len(self.boundary_indices)} points lie on the boundary, and no condition is given there. "
                "Give boundary_conditions to this solver or to the problem's geometry."
            )
        if self.boundary_conditions.is_mixed:
            return self._matched_to_their_segments(self.boundary_conditions)
        segment = self.boundary_conditions.uniform_segment
        return tuple(BoundaryNode(int(i), segment, self._outward_normal(int(i))) for i in self.boundary_indices)

    def _outward_normal(self, i: int) -> np.ndarray:
        """The outward normal at a boundary point: the wall's, at a corner the first wall's in axis order, and off every wall
        the one that ``BoundaryConditions.get_outward_normal`` reads from the SDF's gradient, zero where there is none. An
        axis that the geometry declares periodic has no wall.

        The wall comes first because on a difference domain ``domain_sdf`` can be the obstacle's, whose gradient at a
        point of the outer wall is not that wall's normal.
        """
        point, bc = self.collocation_points[i], self.boundary_conditions
        bounds = np.asarray(self._get_domain_bounds(), dtype=float)
        face = bc.identify_boundary_face(point, BOUNDARY_TOL, domain_bounds=bounds, geometry=self._collocation_geometry)
        if face is not None:
            return bc.outward_normal_for_face(face, dimension=self.dimension)
        normal = bc.get_outward_normal(point, geometry=self._collocation_geometry)
        return np.zeros(self.dimension) if normal is None else normal

    def _matched_to_their_segments(self, bc: BoundaryConditions) -> tuple[BoundaryNode, ...]:
        """Every boundary point under mixed conditions, with the segment that applies to it. The normal is the one the owner
        gives with the point's face: the face's own where the faces are read from a box, the SDF's at the point where they
        are read from ``domain_sdf`` (``BoundaryConditions.face_segments_at_point``)."""
        # The owner decides each point, on the problem's geometry and at GFDM's BOUNDARY_TOL: collocation generators may
        # place a boundary point within it of the wall rather than on it (SDF-clipped points), which the owner's default
        # SDF_BOUNDARY_TOL would read as interior. The equivalence is GFDM's own row.
        geometry = self.problem.geometry
        walls: list[BoundaryNode] = []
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
            walls.append(BoundaryNode(i, segment, normal))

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
            [(self.collocation_points[wall.index], None, wall.condition) for wall in walls],
            type(self).__name__,
            f"its {len(self.boundary_indices)} boundary collocation points",
            geometry=geometry,
            tolerance=BOUNDARY_TOL,
            equivalent=_same_bc_row,
        )
        return tuple(walls)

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

    def _collocation_measure(self) -> SpatialMeasure:
        """The measure the inner stop's norms read, over the collocation points. On the grid's nodes, in C order, the
        problem's weights; otherwise the point average, 1/N each, since no weight of the grid's can be applied to
        them by index."""
        from mfgarchon.core.mfg_problem import SpatialMeasure

        if self._points_are_grid_nodes:
            measure = self.problem.spatial_measure()
            return SpatialMeasure(np.asarray(measure.weights, dtype=float).ravel(), measure.name)
        return SpatialMeasure.point_average(self.n_points)

    def _sigma_for_assembly(self) -> float | np.ndarray:
        """The volatility that every assembly reads, a number or one value per point: the running solve's, or before a solve
        the problem's own, and ``sqrt(2 diffusion_min)`` where that is more. A problem's own field is indexed by the grid
        exactly when its domain is a grid."""
        sigma = self._solve_sigma
        if sigma is None:
            sigma = self._resolve_sigma_for_solve(
                None, is_meshfree_input=getattr(self.problem, "domain_type", None) != "grid"
            )
        if self._diffusion_min is None:
            return sigma
        below = diffusion_from_volatility(sigma, kind="field") < self._diffusion_min
        return np.where(below, np.sqrt(2.0 * self._diffusion_min), sigma)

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
                [
                    resolve_diffusion_source(source, index=i, points=self.collocation_points)
                    for i in range(self.n_points)
                ],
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

    def solve_hjb_system(
        self,
        M_density: np.ndarray | None = None,
        U_terminal: np.ndarray | None = None,
        U_coupling_prev: np.ndarray | None = None,
        show_progress: bool | None = None,
        volatility: float | np.ndarray | Callable | None = None,
        source_term: Callable | None = None,
        volatility_kind: str | None = None,
        discount_rate: float | Callable | None = None,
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
            U_coupling_prev: Not read: each step starts from the next time level's u, discounted.
            show_progress: Whether to show a progress bar over the time steps
            source_term: S(t, x), one value per point, ``x`` a coordinate tuple. The equation solved is
                ``-u_t + rho u + H - (sigma^2/2) lap u = S``, rho the discount rate. The potential ``V(t, x)``
                and the coupling ``f(m)`` belong to the Hamiltonian, not here.
            volatility: Overrides the problem's volatility: a number, a callable ``sigma(x)`` of one argument,
                evaluated at each collocation point, or an array with ``volatility_kind="field"``. An array on the
                grid, in the grid's shape or flat, is mapped to the points; with M at the points it has shape
                ``(N,)``. A callable of time or density, an array over time and a tensor are refused.
            volatility_kind: "field" or "tensor" for an array override
            discount_rate: The rate ρ, a number or a function of t and x; 0 is no discount, and None uses the problem's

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

        # A missing density is refused: any value put in its place is a value of the coupling, not the absence of one.
        if M_density is None:
            raise ValueError("M_density is required")
        refuse_another_number_of_levels(self, "M_density", M_density, self.problem.Nt)
        n_time_points = self.problem.Nt + 1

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
        discount = discount_factors(self.problem, discount_rate, self.collocation_points, type(self).__name__)
        from mfgarchon.utils.progress import create_progress_bar, should_show_progress

        for n in create_progress_bar(
            range(n_time_points - 2, -1, -1), verbose=should_show_progress(show_progress), desc="HJB (backward)"
        ):
            u_next = U_solution_collocation[n + 1, :]
            U_solution_collocation[n, :] = self._solve_timestep(
                u_next if discount is None else discount[n] * u_next,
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
            u_next: u at the next time level, times 1 - dt rho, (N,)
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
                "PositiveLaplacianWithAdvectionFans()'s has, since the equation under a control is then monotone. "
                "inner_solver='newton' solves the step, and so can an inner_solver(step) -> u of your own."
            )

    def _conditions_at(self, time: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(walls, slope_rows, values)``, (N,) each: the nodes whose row is ``u = g``, those whose row is ``n . grad u = g``, and
        g. A Robin condition is refused unless its alpha is 0 and its beta 1, which is the second of these."""
        walls, slope_rows = np.zeros(self.n_points, dtype=bool), np.zeros(self.n_points, dtype=bool)
        values = np.zeros(self.n_points)
        for wall in self._walls:
            i, segment, bc_enum = wall.index, wall.condition, wall.condition.bc_type
            if bc_enum is BCType.ROBIN:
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
            values[i] = float(segment.get_value(self.collocation_points[i], t=time))
        return walls, slope_rows, values
