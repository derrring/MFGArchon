"""
Backend-agnostic weak-form HJB solver.

Solves the HJB equation backward in time on the assembled weak-form operators of
a ``WeakFormDiscretization`` (stiffness ``K``, mass ``M``, gradient-projection
``R_d``), so one solver serves finite elements (mesh + Lagrange) and meshless
Galerkin (point cloud + MLS). A concrete subclass supplies only the
discretization and the boundary-condition strategy (the BC hooks).

Time discretization: implicit Euler (backward), its time derivative on the discretization's ``time_mass``, as the FP
solver's. Two nonlinearity modes:
- Newton (``use_newton=True``): full/semismooth Newton per timestep with the
  Hamiltonian Jacobian ``H.dp()`` (Clarke element for nondifferentiable ``H``).
- Picard (``use_newton=False``): ``H`` evaluated at the previous iterate's gradient.
"""

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from mfgarchon.alg.base_solver import refuse_another_number_of_levels
from mfgarchon.alg.numerical.hjb_solvers.base_hjb import (
    BaseHJBSolver,
    InnerSolveFailure,
    checked_inner_budget,
    checked_inner_tolerance,
    density_the_hjb_step_reads,
    discount_factors,
    hjb_residual_norm,
    hjb_step_threshold,
    refuse_a_non_finite_dp,
)
from mfgarchon.alg.numerical.hjb_solvers.h_eval import eval_H_batch
from mfgarchon.alg.numerical.weak_form_discretization import time_mass
from mfgarchon.core.hamiltonian import HEvalState, checked_control
from mfgarchon.types.callable_protocols import evaluate_solver_source
from mfgarchon.utils.mfg_logging import get_logger
from mfgarchon.utils.non_finite_read import refuse_a_non_finite_read
from mfgarchon.utils.numerical.volatility import diffusion_from_volatility
from mfgarchon.utils.pde_coefficients import resolve_volatility_override, scalar_volatility

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from mfgarchon.alg.numerical.weak_form_discretization import WeakFormDiscretization
    from mfgarchon.core.mfg_problem import CouplingBinding, MFGProblem, SpatialMeasure
    from mfgarchon.operators.interaction.point_measure import PointMeasure

logger = get_logger(__name__)


class WeakFormHJBSolver(BaseHJBSolver):
    """HJB solver on assembled weak-form operators; BC strategy is subclass-supplied.

    Subclasses must implement the three boundary-condition hooks
    (``_is_pure_neumann``, ``_dirichlet_dofs_and_values``, ``_apply_bc_to_system``)
    for their discretization (e.g. scikit-fem condensation for meshes, collocation
    boundary nodes for point clouds).
    """

    def __init__(self, problem: MFGProblem, discretization: WeakFormDiscretization, *, use_newton: bool) -> None:
        super().__init__(problem)
        # The inner solver when solve_hjb_system is not told.
        self._use_newton_default = use_newton
        # A weak-form solver binds a coupling cost against its own discretization or refuses it. On a grid problem the
        # energies are the problem's, bound on its grid nodes and measure, and the coupled route would read them at the
        # dofs by index, a coefficient as a point value. Off a grid the problem binds no coupling cost, and this solver
        # binds it on its own discretization below.
        bound = [name for name in ("coupling_energy", "terminal_energy") if getattr(problem, name, None) is not None]
        if bound:
            raise NotImplementedError(
                f"{type(self).__name__} solves on its own discretization, and this problem declares "
                f"{' and '.join(bound)}, bound on the problem's grid nodes and measure. It would read that energy at "
                "its dofs by index, a coefficient as a point value (#2672). Solve with a solver that evaluates on the "
                "grid's measure -- HJB-FDM, HJB-SL, or HJB-GFDM at its collocation points -- or, for a linear "
                "F = integral V m, give V to the Hamiltonian as its potential, and for a linear G = integral V m(T), "
                "add V to u_terminal."
            )
        self._disc = discretization
        self._n_dof = discretization.n_dof
        self._K = discretization.stiffness()
        self._M = discretization.mass()
        # The time derivative's mass, lumped for P1 FEM; the source, H and the mass a solve measures keep M.
        self._M_time = time_mass(discretization, self._M)
        self._R_grad = discretization.gradient_projection()
        self._G_grad: list[sparse.csr_matrix] | None = None
        self._M_lumped_inv: NDArray | None = None
        self._bc = self.get_boundary_conditions()
        self._coupling_binding, self._terminal_binding = self._bind_coupling_costs(
            getattr(problem, "declared_coupling_cost", None), getattr(problem, "declared_terminal_coupling", None)
        )

    @property
    def n_dof(self) -> int:
        return self._n_dof

    @property
    def dof_points(self) -> NDArray:
        """The points of this solver's DOFs, in their order, ``(N, d)``. A coupling loop compares them with the points of
        the problem it solves (`assert_paired_solver_geometry`)."""
        return self._disc.dof_coordinates

    # --- The coupling cost, bound on this solver's own discretization -------------------------------------------
    def _coupling_point_measure(self) -> PointMeasure | None:
        """The point measure this solver binds ``Model.coupling_cost`` on: its dofs, in their order, which is the order
        of the density it reads, each with its quadrature weight. None, the default, binds none, and a declared cost is
        then refused at construction. HJB-FEM P1 overrides it.

        It runs inside ``WeakFormHJBSolver.__init__``, once the discretization's operators are assembled, so a subclass
        sets whatever else it reads before calling ``super().__init__``."""
        return None

    def _bind_coupling_costs(self, cost: Any, terminal: Any) -> tuple[CouplingBinding | None, CouplingBinding | None]:
        """``Model.coupling_cost`` and ``Model.terminal_coupling`` bound on one `_coupling_point_measure` through
        ``bind_on_measure``, the one place a point measure is put to use, so the two share one quadrature; None for
        each one absent, and each refused by name where this solver has no measure to bind it on."""
        if cost is None and terminal is None:
            return None, None
        measure = self._coupling_point_measure()
        if measure is None:
            fields = " and ".join(
                f"Model({name}=...)" for name, c in (("coupling_cost", cost), ("terminal_coupling", terminal)) if c
            )
            raise NotImplementedError(
                f"{type(self).__name__} solves on its own discretization and binds no {fields} there (#1642 stage "
                "1b). HJB-FEM P1 binds it on a mesh, HJBFEMSolver(problem, order=1); for a linear F = integral V m, V "
                "can also go to the Hamiltonian as its potential, and for a linear G = integral V m(T), to u_terminal."
            )
        points = np.asarray(measure.points, dtype=float)
        if not np.array_equal(points, self._disc.dof_coordinates):
            raise ValueError(
                f"{type(self).__name__}._coupling_point_measure returned {type(measure).__name__}, whose points are "
                "not this solver's dofs in their order, compared bitwise: the density the coupling part reads is one "
                "value per dof, in the dofs' order, so the measure's points are the dofs themselves (#1642)."
            )
        from mfgarchon.core.mfg_problem import CouplingBinding
        from mfgarchon.operators.interaction.point_measure import bind_on_measure

        def bound(c: Any) -> CouplingBinding | None:
            return None if c is None else CouplingBinding(bind_on_measure(c, measure), points, c)

        return bound(cost), bound(terminal)

    def coupling_binding(self) -> CouplingBinding | None:
        """``Model.coupling_cost`` bound on this solver's own discretization at construction, or None with no cost:
        never the problem's grid binding, which this solver refuses."""
        return self._coupling_binding

    def terminal_binding(self) -> CouplingBinding | None:
        """``Model.terminal_coupling`` bound on the measure `coupling_binding` is bound on, at construction, or None
        with no G: never the problem's grid binding, which this solver refuses."""
        return self._terminal_binding

    # --- Boundary-condition strategy (subclass-supplied) ----------------------
    def _is_pure_neumann(self) -> bool:
        raise NotImplementedError

    def _dirichlet_dofs_and_values(self, t: float | None = None) -> tuple[NDArray, NDArray]:
        """The Dirichlet dofs and their values, read at ``t``, the time of the level solved for."""
        raise NotImplementedError

    def _apply_bc_to_system(
        self, matrix: sparse.csr_matrix, rhs: NDArray, homogeneous: bool = False, t: float | None = None
    ) -> tuple[sparse.csr_matrix, NDArray]:
        """Condense the linear system onto interior dofs for Dirichlet BC, its values read at ``t``.

        ``homogeneous=True`` zeroes the boundary lift — used for the Newton CORRECTION, whose boundary increment is 0
        (``U_current`` already carries ``u=g``). A lift by ``g`` there would add a spurious ``-A[int,dofs]@g`` to the
        interior update."""
        raise NotImplementedError

    def _weak_bc_terms(self, D: float, t: float | None = None) -> tuple[sparse.csr_matrix | None, NDArray | None]:
        """Optional weak (Nitsche) boundary terms for non-interpolatory bases, the data read at ``t``.

        Returns ``(A_extra, rhs_extra)`` to ADD to the full-size implicit operator
        and RHS, then solved on ALL dofs (no condensation), or ``(None, None)`` for
        no weak BC. Default no-op: FEM uses nodal condensation, so it never enters
        the weak path. Meshless Galerkin overrides this with the symmetric Nitsche
        terms (its MLS basis is non-interpolatory, so condensation is invalid)."""
        return None, None

    def _robin_operator_terms(self, D: float):
        """Optional Robin boundary operator augmentation ``alpha*u + beta*du/dn = g``.

        Returns ``(A_robin, rhs_robin)`` to ADD to the spatial operator ``M_t/dt + D*K`` (M_t the time mass) and each
        timestep RHS, or ``(None, None)`` for no Robin BC. Unlike ``_weak_bc_terms`` (Nitsche, which SKIPS
        condensation), this term COEXISTS with Dirichlet condensation: the Robin dofs stay free (the operator term
        carries the BC) while any Dirichlet dofs still condense. Default no-op: only the FEM solver overrides this
        (with the D-scaled boundary mass + load)."""
        return None, None

    def _stabilization_terms(self, u: NDArray, D: float):
        """Optional symmetric stabilization operator added to BOTH the Newton residual
        (as ``S @ u``) and the Newton Jacobian (as ``S``), recomputed each Newton iterate.

        Returns a symmetric sparse matrix ``S`` or ``None``. Default ``None``. Meshless Galerkin overrides this to
        return the streamline-diffusion block, the symmetric ``S`` its FP solver adds to the advection."""
        return None

    # --- Gradient recovery: mass-lumped L2 projection grad_d(u) = G_d @ u -----
    def _build_gradient_operators(self) -> None:
        # Row-sum mass lumping (M_lumped = M.sum(axis=1)) keeps gradient recovery cheap and diagonal, and is exact-order
        # for P1 (every row sum is a positive fraction of the element measure). It is INVALID for P2+ Lagrange: the
        # vertex shape function integrates to ~0 over a triangle (int lambda(2 lambda - 1) = 0) and to a NEGATIVE value
        # over a tetrahedron, so the consistent-mass row sum at every vertex DOF is ~0 or < 0. A vanishing row sum is
        # refused here; P2 takes the consistent-mass L2 projection (grad = M^{-1} R).
        if self._G_grad is not None:
            return
        M_lumped = np.array(self._M.sum(axis=1)).ravel()
        m_min, m_max = float(M_lumped.min()), float(M_lumped.max())
        if m_min < 1e-12 * m_max:
            raise NotImplementedError(
                "Row-sum mass lumping for nodal gradient recovery requires strictly positive lumped "
                f"masses, but the minimum row sum is {m_min:.3e} (max {m_max:.3e}). This is the P2+ "
                "Lagrange case (vertex shape functions integrate to ~0 / negative), where lumping "
                "yields garbage gradients in H(grad u). Use P1 elements, or implement a "
                "consistent-mass L2 projection grad = M^{-1} R for higher-order elements (#1252)."
            )
        self._M_lumped_inv = 1.0 / M_lumped
        self._G_grad = [(sparse.diags(self._M_lumped_inv) @ R_d).tocsr() for R_d in self._R_grad]

    def _nodal_gradient(self, u: NDArray) -> NDArray:
        self._build_gradient_operators()
        return np.column_stack([self._apply_gradient_operator(d, u) for d in range(len(self._R_grad))])

    def _apply_gradient_operator(self, d: int, u: NDArray) -> NDArray:
        """Apply the d-th gradient operator to u (i.e. compute G_d @ u = grad_d u).

        Default: lumped-mass L2 projection stored in ``self._G_grad[d]``. Subclasses override this for non-lumped
        recovery (e.g. P2 FEM's consistent-mass path).
        """
        return self._G_grad[d] @ u

    def _hamiltonian_jacobian_term(self, dH_dp_d: NDArray, d: int) -> sparse.csr_matrix:
        """Build the d-th Jacobian term for the Hamiltonian coupling: M @ diag(dH/dp_d) @ G_d.

        Default: exact term using the lumped-mass gradient operator stored in ``self._G_grad[d]``. Subclasses may
        return an inexact but sparse approximation, as long as the residual F(U) = 0 fixed point is correct.
        """
        return self._M @ sparse.diags(dH_dp_d) @ self._G_grad[d]

    @cached_property
    def _stop_measure(self) -> SpatialMeasure:
        """The measure the Newton stop reads, one weight per dof. The point average here: these dofs are not the
        problem's nodes, and P2's basis integrates to 0 at a triangle's vertices. HJB-FEM P1 overrides it."""
        from mfgarchon.core.mfg_problem import SpatialMeasure

        return SpatialMeasure.point_average(self._n_dof)

    def _solve_timestep_newton(
        self,
        U_next: NDArray,
        m_n: NDArray,
        D: float,
        dt: float,
        t: float,
        rhs_coupling: NDArray,
        tolerance: float,
        max_iterations: int,
        t_idx: int = -1,
    ) -> NDArray:
        """One HJB timestep via Newton iteration (supports semismooth H). A step that exhausts ``max_iterations`` goes
        to the owner of inner failures.

        Residual: F(U) = (M_t/dt)(U - U_next) + D*K*U + M*H(grad U) - rhs_coupling, with M_t the time mass
        (``_M_time``: lumped for P1 FEM) and M the consistent mass.
        Jacobian: J = M_t/dt + D*K + sum_d M @ diag(dH/dp_d) @ G_d. U_next is the next level, times 1 - dt ρ under a
        discount.

        Start: the first correction linearizes H at p = 0, not at grad U_next. The Galerkin step is not monotone and
        can have a second solution, whose layer at a wall is one or two cells wide on any mesh. U_next with a wall's
        value put in jumps over one cell where the two differ, and Newton from that slope can end at the second
        solution. For H convex in p the iteration is Howard's, started from the control of a flat u. Howard's theorem
        needs a monotone step, so nothing proves that Newton ends at the right solution. That the start at p = 0 does
        is an observation, made against exact solutions.

        Stop: ``||delta / dt||`` within `hjb_step_threshold`'s bound at rtol ``tolerance``, with ``delta`` the last
        correction. That bound estimates an iterate's error by ``dt`` times its nodal residual F_n. ``-delta`` is that
        error less the error the correction leaves, so ``delta / dt`` takes the residual's place, with no inverse of
        the mass matrix. What it leaves is of second order where J is exact. It is a share of the error where J is not
        (order 2 above 1-D, whose gradient term J approximates, and streamline diffusion, whose operator J holds fixed).
        In the bound, the first correction over ``dt`` stands for F_n(U_next). It ends no step, since H has not been
        read at its own gradient. A condensed Dirichlet dof takes its value before that correction, which is 0 there,
        and is not among the rows of ``osc_P``: at the step where the wall data jump, the jump enters the bound only
        through what it moves inside.
        """
        self._build_gradient_operators()

        H_class = self.problem.hamiltonian_class
        N = self._n_dof
        dim = len(self._G_grad)
        x_grid = self._disc.dof_coordinates  # (N, dim)

        A_extra, rhs_extra = self._weak_bc_terms(D, t)
        weak_bc = A_extra is not None
        # Robin operator augmentation: the boundary mass enters the Jacobian (and the residual via A_robin @ U); the
        # boundary load enters the residual as -rhs_robin.
        A_robin, rhs_robin = self._robin_operator_terms(D)
        J_fixed = self._M_time / dt + D * self._K
        if weak_bc:
            J_fixed = J_fixed + A_extra
        if A_robin is not None:
            J_fixed = J_fixed + A_robin

        pure_neumann = self._is_pure_neumann()
        condense = not pure_neumann and not weak_bc
        if condense:
            d_dofs, d_vals = self._dirichlet_dofs_and_values(t)
            interior = np.setdiff1d(np.arange(N), d_dofs)
        else:
            d_dofs = np.array([], dtype=int)
            d_vals = np.array([])
            interior = np.arange(N)

        U_current = U_next.copy()
        if condense:
            U_current[d_dofs] = d_vals

        pde_rows = np.zeros(N, dtype=bool)
        pde_rows[interior] = True
        for k in range(max_iterations):
            gradient = np.column_stack([self._apply_gradient_operator(d, U_current) for d in range(dim)])  # (N, dim)
            p_nodal = gradient if k > 0 else np.zeros_like(gradient)

            state = HEvalState(x=x_grid, m=m_n, p=p_nodal, t=t)
            H_vals = eval_H_batch(H_class, x_grid, m_n, p_nodal, t)
            dH_dp = checked_control(
                H_class.evaluate_dp(state),
                p_nodal,
                reader="WeakFormHJBSolver._solve_timestep_newton",
                source=H_class,
                m=m_n,
                method="dp",
            )
            if k == 0:
                # Later on, a step that diverges can reach a p where dp overflows: it fails as a step.
                refuse_a_non_finite_dp(
                    dH_dp, p_nodal, m_n, np.zeros(N, dtype=bool), t, reader=f"{type(self).__name__}'s Newton step"
                )
                H_vals = H_vals + (dH_dp * gradient).sum(axis=1)

            # K takes a constant to 0, so one is taken out of U first: the rounding of K @ U, which grows as the mesh is
            # refined, then has the size of U's variation and not of U.
            residual = (
                (self._M_time / dt) @ (U_current - U_next)
                + D * (self._K @ (U_current - U_current.mean()))
                + self._M @ H_vals
                - rhs_coupling
            )
            if weak_bc:
                residual = residual + A_extra @ U_current
                if rhs_extra is not None:
                    residual = residual - rhs_extra
            if A_robin is not None:
                residual = residual + A_robin @ U_current
                if rhs_robin is not None:
                    residual = residual - rhs_robin

            # Optional symmetric stabilization (e.g. streamline diffusion) for the canonical HJB residual -u_t + H -
            # (sigma^2/2) Delta u = 0; recomputed each iterate (depends on the current gradient). The FP adds the same S
            # to its advection block. None by default.
            S_stab = self._stabilization_terms(U_current, D)
            if S_stab is not None:
                residual = residual + S_stab @ U_current

            J = J_fixed.copy()
            if S_stab is not None:
                J = J + S_stab
            for d in range(dim):
                J = J + self._hamiltonian_jacobian_term(dH_dp[:, d], d)

            if condense:
                residual[d_dofs] = 0.0
                # The Newton correction has a homogeneous boundary increment (delta[d_dofs]=0, since U_current already
                # carries u=g), so condense with a zero boundary lift.
                J_bc, res_bc = self._apply_bc_to_system(J, -residual, homogeneous=True, t=t)
                delta = np.zeros(N)
                delta[interior] = spsolve(J_bc, res_bc)
            else:
                delta = spsolve(J.tocsc(), -residual)

            U_current += delta

            rate = delta / dt
            if k == 0:
                threshold = hjb_step_threshold(tolerance, self._stop_measure, U_next, rate, pde_rows, self.problem)
            rate_norm = hjb_residual_norm(rate, self._stop_measure)
            if k > 0 and rate_norm <= threshold:
                logger.debug(f"Newton converged in {k + 1} iterations (norm={rate_norm:.2e})")
                break
        else:
            self._inner_solve_failed(
                InnerSolveFailure(
                    t_idx=t_idx,
                    residual=rate_norm,
                    tolerance=threshold,
                    steps=max_iterations,
                    reason="Newton iteration budget exhausted",
                    measure="||delta / dt|| of the last Newton correction delta",
                )
            )

        return U_current

    def solve(self) -> NDArray:
        """The standalone solve (`BaseHJBSolver.solve`), on the Newton branch only.

        `BaseHJBSolver.solve` passes the terminal condition, tiled over time, as the coupling iterate. The Picard
        branch evaluates H at that iterate's gradient, so its answer would be the HJB frozen at the terminal
        condition's gradient, a choice the caller never made. It is refused there; the Newton branch does not read
        the iterate. It is refused too where ``dof_points`` is not, to the bit, the problem's points in their order.
        """
        if not self._use_newton_default:
            raise ValueError(
                f"{type(self).__name__}.solve() runs the Picard branch, which evaluates H at the gradient of a "
                "coupling iterate, and a standalone solve has none: it would linearize at the terminal condition, "
                "which nobody chose (#2642). Call solve_hjb_system(M_density, U_terminal, U_coupling_prev) with the "
                "iterate you mean, or solve_hjb_system(..., use_newton=True) -- or build the solver with "
                "use_newton=True -- since the Newton inner solver does not read it."
            )
        points = np.asarray(self.problem.geometry.get_spatial_grid())
        if not np.array_equal(points, self.dof_points):
            raise ValueError(
                f"{type(self).__name__}.solve() takes the problem's data at the problem's {len(points)} points, and this "
                f"solver holds its {self._n_dof} values at dof_points, which are not those points in that order, to the "
                "bit. Call solve_hjb_system(M_density, U_terminal) with both given at its dof_points."
            )
        return super().solve()

    def solve_hjb_system(
        self,
        M_density: NDArray | None = None,
        U_terminal: NDArray | None = None,
        U_coupling_prev: NDArray | None = None,
        volatility: float | NDArray | None = None,
        source_term: Callable | None = None,
        use_newton: bool | None = None,
        max_newton_iterations: int = 100,
        newton_tolerance: float | None = None,
        # Deprecated names
        M_density_evolution_from_FP: NDArray | None = None,
        U_final_condition_at_T: NDArray | None = None,
        U_from_prev_picard: NDArray | None = None,
        cross_density=None,
        volatility_kind: str | None = None,
        discount_rate: float | Callable | None = None,
    ) -> NDArray:
        """Solve the HJB system backward in time on the weak-form operators.

        ``source_term(t, x) -> (N,)`` is the MMS forcing S of ``-u_t + ρ u + H - D*Lap(u) = S``, with x the solver's own
        ``(N, d)`` dof coordinates -- the same convention BaseHJBSolver documents and HJBFDMSolver uses, evaluated at
        the time level being solved. It is SUBTRACTED, per that contract: ``F(u) = (u - u_next)/dt + ρ u_next + H - S``.

        A keyword this signature does not name raises.

        ``use_newton=None`` takes the constructor's ``use_newton``.

        ``newton_tolerance`` is the Newton stop's relative tolerance, the rtol of `base_hjb.hjb_step_threshold`, as on
        FDM and GFDM; None takes its default. ``max_newton_iterations`` is a step's budget of corrections. With
        streamline diffusion Newton converges linearly, and one step can take several tens. The Picard branch has no inner
        stop and reads neither.

        ``discount_rate`` is ρ, a number or a function of t and x read at the dofs' coordinates; 0 is no discount, and
        None uses the problem's.

        ``M_density`` and ``U_terminal`` are required: both branches read them. ``U_coupling_prev`` is required on
        the Picard branch, which evaluates H at its gradient, and unused by the Newton inner solver.
        """
        # The solution's row handed at the door, its terminal value, is read before any work and refused here if it is
        # not finite; every other array is judged by the step that reads it. The deprecated alias is the row only where
        # U_terminal is None, the solver's own precedence below; beside U_terminal it is discarded, and not judged.
        refuse_a_non_finite_read(
            f"{type(self).__name__}.solve_hjb_system",
            "its door",
            {
                "U_terminal": U_terminal,
                "U_final_condition_at_T": None if U_terminal is not None else U_final_condition_at_T,
            },
        )
        if use_newton is None:
            use_newton = self._use_newton_default
        # Only the Newton branch iterates within a step, so only it keeps a record of inner failures.
        if use_newton:
            max_newton_iterations = checked_inner_budget(
                max_newton_iterations, "max_newton_iterations", type(self).__name__
            )
            newton_tolerance = checked_inner_tolerance(newton_tolerance, "newton_tolerance", type(self).__name__)
            self._begin_inner_solve_record()
        else:
            self._inner_solve_failures = None
        # Named explicitly so that a multi-population cross-density trajectory is refused.
        if cross_density is not None:
            raise NotImplementedError(
                "WeakFormHJBSolver does not support multi-population cross-density coupling "
                "(Issue #1071). Use HJBFDMSolver for multi-population MFG."
            )
        if M_density is None and M_density_evolution_from_FP is not None:
            M_density = M_density_evolution_from_FP
        if U_terminal is None and U_final_condition_at_T is not None:
            U_terminal = U_final_condition_at_T
        if U_coupling_prev is None and U_from_prev_picard is not None:
            U_coupling_prev = U_from_prev_picard

        Nt = self.problem.Nt
        dt = self.problem.dt
        N = self._n_dof

        def _source_at(n: int) -> NDArray:
            """M @ S(t_n, dofs), read in HJB step n. Zero vector when no source, so both branches stay one code path."""
            if source_term is None:
                return np.zeros(N)
            s_vals = np.asarray(
                evaluate_solver_source(
                    source_term,
                    t=n * dt,
                    x=self._disc.dof_coordinates,
                    dimension=self._disc.dof_coordinates.shape[1],
                    hjb_step=n,
                ),
                dtype=float,
            ).ravel()
            if s_vals.shape != (N,):
                raise ValueError(
                    f"source_term returned shape {s_vals.shape}; this solver needs ({N},), one value "
                    f"per dof, evaluated on self._disc.dof_coordinates (shape "
                    f"{self._disc.dof_coordinates.shape}). Returning a grid-shaped array is the "
                    f"FPFVMSolver convention, not this one (#2019)."
                )
            return self._M @ s_vals

        if M_density is None:
            raise ValueError("M_density is required")
        if U_terminal is None:
            raise ValueError("U_terminal is required")
        if U_coupling_prev is None and not use_newton:
            raise ValueError(
                "U_coupling_prev is required on the Picard branch (use_newton=False): each step evaluates H at the "
                "gradient of this iterate, so without it the solve has no point to linearize at -- defaulted to zeros, "
                "H was frozen at p = 0, the backward heat equation with source -H(x, m, 0) (#2642). Pass the previous "
                "coupling iterate, or use_newton=True, which does not read it."
            )
        if M_density.ndim == 1:
            M_density = np.tile(M_density, (Nt + 1, 1))
        refuse_another_number_of_levels(self, "M_density", M_density, Nt)
        if not use_newton:
            refuse_another_number_of_levels(self, "U_coupling_prev", U_coupling_prev, Nt)

        # One scalar D = sigma^2 / 2, as the FP solver's: an array or callable volatility is refused.
        volatility, _ = resolve_volatility_override(
            volatility, volatility_kind, problem=self.problem, consumer=f"{type(self).__name__}.solve_hjb_system"
        )
        D = diffusion_from_volatility(scalar_volatility(volatility, consumer=type(self).__name__))

        U = np.zeros((Nt + 1, N))
        U[Nt] = U_terminal

        A_system = self._M_time / dt + D * self._K
        # The Nitsche block is the same at every level; its data load is read at each level's time, below.
        A_extra, rhs_extra = self._weak_bc_terms(D, (Nt - 1) * dt)
        weak_bc = A_extra is not None
        if weak_bc:
            A_system = A_system + A_extra
        # Robin operator augmentation: D-scaled boundary mass folded into the implicit operator; rhs_robin (boundary
        # load) added to each timestep RHS below. No-op for non-Robin problems.
        A_robin, rhs_robin = self._robin_operator_terms(D)
        if A_robin is not None:
            A_system = A_system + A_robin
        H_class = self.problem.hamiltonian_class
        discount = discount_factors(self.problem, discount_rate, self._disc.dof_coordinates, type(self).__name__)

        for n in range(Nt - 1, -1, -1):
            U_next = U[n + 1] if discount is None else discount[n] * U[n + 1]
            if use_newton and H_class is not None:
                # f(m) is absorbed into H(x, m, p), so the coupling RHS is zero.
                U[n] = self._solve_timestep_newton(
                    U_next=U_next,
                    m_n=density_the_hjb_step_reads(M_density, n),
                    D=D,
                    dt=dt,
                    t=n * dt,
                    # The residual SUBTRACTS rhs_coupling, and the contract subtracts S, so this is the source slot.
                    rhs_coupling=_source_at(n),
                    t_idx=n,
                    max_iterations=max_newton_iterations,
                    tolerance=newton_tolerance,
                )
            else:
                rhs = (self._M_time / dt) @ U_next
                if H_class is not None:
                    p_prev = self._nodal_gradient(U_coupling_prev[n])
                    H_values = eval_H_batch(
                        H_class, self._disc.dof_coordinates, density_the_hjb_step_reads(M_density, n), p_prev, n * dt
                    )
                    # MINUS. The equation is -u_t + H - (sigma^2/2) Lap(u) = S, so backward Euler gives
                    # (M_t/dt + D*K) U[n] = (M_t/dt) U[n+1] - M @ H: H moves to the RHS with a sign flip. A discount is
                    # in U_next.
                    rhs -= self._M @ H_values
                rhs = rhs + _source_at(n)
                if rhs_robin is not None:
                    rhs = rhs + rhs_robin

                if weak_bc:
                    _, rhs_extra = self._weak_bc_terms(D, n * dt)
                    if rhs_extra is not None:
                        rhs = rhs + rhs_extra
                    U[n] = spsolve(A_system, rhs)
                elif self._is_pure_neumann():
                    U[n] = spsolve(A_system, rhs)
                else:
                    A_bc, rhs_bc = self._apply_bc_to_system(A_system, rhs, t=n * dt)
                    d_dofs, d_vals = self._dirichlet_dofs_and_values(n * dt)
                    interior = np.setdiff1d(np.arange(N), d_dofs)
                    U[n, interior] = spsolve(A_bc, rhs_bc)
                    U[n, d_dofs] = d_vals

        return U
