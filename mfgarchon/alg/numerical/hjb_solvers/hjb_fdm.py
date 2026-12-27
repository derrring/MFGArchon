"""
Finite-difference solver for the HJB equation, in any dimension: Newton's method in 1-D (`base_hjb`), and Newton's
method or a fixed point in nD.

References:
    - Evans (2010): Partial Differential Equations, Ch. 10
    - Achdou & Capuzzo-Dolcetta (2010): Mean field games: numerical methods
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np

from mfgarchon.alg.numerical.hjb_solvers.h_eval import eval_dH_dp_batch, eval_H_batch
from mfgarchon.geometry.boundary.applicator_fdm import a_row_reads_u_itself, dirichlet_wall_rows
from mfgarchon.geometry.boundary.conditions import wrapped_axes
from mfgarchon.geometry.boundary.types import BCType
from mfgarchon.geometry.grids.tensor_grid import VALUE_ROUNDING, refuse_two_values_at_a_repeated_node
from mfgarchon.geometry.protocols.topology import periodic_axes
from mfgarchon.operators.differential.constructors import gradient_operator, laplacian_operator, require_uniform_grid
from mfgarchon.operators.stencils.finite_difference import (
    DEFAULT_NUMERICAL_HAMILTONIAN,
    NumericalHamiltonian,
    upwind_momentum,
    upwind_momentum_derivatives,
)
from mfgarchon.types.callable_protocols import (
    JACOBIAN_SLOTS,
    BoundCallable,
    bind_user_callable,
    evaluate_solver_source,
)
from mfgarchon.utils.exceptions import ConvergenceError  # exported from hjb_solvers too
from mfgarchon.utils.mfg_logging import get_logger
from mfgarchon.utils.non_finite_read import NonFiniteReadError, refuse_a_non_finite_read, run_a_naming_read
from mfgarchon.utils.numerical import FixedPointSolver, NewtonSolver
from mfgarchon.utils.numerical.volatility import diffusion_from_volatility, is_diagonal_tensor
from mfgarchon.utils.pde_coefficients import fp_drift_coefficient, resolve_volatility_override

from . import base_hjb
from .base_hjb import BaseHJBSolver, InnerSolveFailure, _volatility_at_n, density_the_hjb_step_reads

logger = get_logger(__name__)

# HJB-FDM's tensor path is a constant-coefficient weighted Laplacian with axis weights sigma_ii^2/2: exact for a
# constant diagonal Sigma and for nothing else. Any other tensor is refused by name.
_UNASSEMBLED_TENSOR_REFUSAL = (
    "HJBFDMSolver reads a tensor volatility only as a constant diagonal (d, d) Sigma: it assembles a "
    "constant-coefficient Laplacian with axis weights sigma_ii^2/2 and no cross term. The "
    "volatility_kind='tensor' volatility is {what}, where that would solve a different diffusion than "
    "A = 1/2 Sigma Sigma^T -- a non-diagonal Sigma loses the cross term and gets A_ii wrong, a "
    "per-point or callable one would be averaged over the grid. For a constant tensor, "
    "HJBSemiLagrangianSolver assembles the full A (#2198); pair it with FPFDMSolver: "
    "problem.solve(hjb_solver=HJBSemiLagrangianSolver(problem), fp_solver=FPFDMSolver(problem)). "
    "FPFDMSolver's explicit cross-derivative stencil does not preserve positivity: on a density with "
    "near-zero regions it can refuse a step that goes negative, and a finer Nt shrinks the undershoot "
    "without removing it. One converter for every assembled operator is #2378 part 3."
)

# The differences of the gradient. There is no divergence form, since the HJB equation is not a conservation law.
HJBAdvectionScheme = Literal["gradient_centered", "gradient_upwind"]


if TYPE_CHECKING:
    from collections.abc import Callable

    import scipy.sparse as sparse
    from numpy.typing import NDArray

    from mfgarchon.core.mfg_problem import MFGProblem, SpatialMeasure
    from mfgarchon.geometry.boundary import ConstraintProtocol
    from mfgarchon.operators.differential.gradient import PartialDerivOperator


#: Momentum magnitudes the upwind-hypothesis probe evaluates H at, per axis, with both signs.
_UPWIND_PROBE_MAGNITUDES = (0.0, 0.25, 1.0, 4.0)
#: Densities it evaluates H at. Positive, because a coupling such as ``-1/m`` is singular at vacuum.
_UPWIND_PROBE_DENSITIES = (0.5, 1.0)


def _refuse_a_hamiltonian_the_upwind_momentum_cannot_serve(
    problem: MFGProblem, dimension: int, numerical_hamiltonian: NumericalHamiltonian = DEFAULT_NUMERICAL_HAMILTONIAN
) -> None:
    """Refuse an ``H`` for which the upwind momentum does not give a monotone numerical Hamiltonian.

    Both presets of `upwind_momentum` evaluate ``H`` at a magnitude built from the one-sided differences, with a
    sign. That is consistent for any ``H``, and monotone only where ``H`` is even in each momentum component and
    nondecreasing in its magnitude. Outside that the solve completes to a finite, wrong answer with no warning: a
    ``DualHamiltonian`` whose Lagrangian is minimised away from 0 or bounded asymmetrically, a
    ``CongestionHamiltonian`` with ``c(m) < 0``.

    A probe, not a proof: ``H`` is evaluated at two grid points, the densities in ``_UPWIND_PROBE_DENSITIES`` and
    the momenta in ``_UPWIND_PROBE_MAGNITUDES`` along each axis with the other components at 0 and 1, and a
    violation at any of those raises. An ``H`` that violates the hypothesis only elsewhere is not caught. The
    tolerance scales with the variation of ``H`` along the probed line plus 64 ulps of ``H(0)``, not with ``|H|``:
    an additive constant hides only a violation smaller than that rounding allowance.
    """
    H = problem.hamiltonian_class
    if H is None:
        return
    rounding = 64.0 * np.finfo(float).eps
    points = np.asarray(problem.geometry.get_spatial_grid(), dtype=float).reshape(-1, dimension)
    for x in (points[0], points[len(points) // 2]):
        for m in _UPWIND_PROBE_DENSITIES:
            for axis in range(dimension):
                for other in (0.0,) if dimension == 1 else (0.0, 1.0):
                    previous = None
                    h_zero = None
                    for magnitude in _UPWIND_PROBE_MAGNITUDES:
                        p_pos = np.full(dimension, other)
                        p_pos[axis] = magnitude
                        p_neg = p_pos.copy()
                        p_neg[axis] = -magnitude
                        h_pos = float(eval_H_batch(H, x, m, p_pos, 0.0).ravel()[0])
                        h_neg = float(eval_H_batch(H, x, m, p_neg, 0.0).ravel()[0])
                        if h_zero is None:
                            h_zero = h_pos
                        spread = abs(h_pos - h_zero) + abs(h_neg - h_zero)
                        tolerance = 1e-6 * (1.0 + spread) + rounding * abs(h_zero)
                        if abs(h_pos - h_neg) > tolerance:
                            violation = (
                                f"not even: H(p={p_pos.tolist()}) - H(p={p_neg.tolist()}) = {h_pos - h_neg:.6g} "
                                f"against a tolerance of {tolerance:.3g}"
                            )
                        elif previous is not None and h_pos < previous[1] - tolerance:
                            violation = (
                                f"decreasing in |p_{axis}|: H(p={p_pos.tolist()}) - H(p={previous[0]}) = "
                                f"{h_pos - previous[1]:.6g} against a tolerance of {tolerance:.3g}"
                            )
                        else:
                            previous = (p_pos.tolist(), h_pos)
                            continue
                        raise NotImplementedError(
                            f"HJBFDMSolver(advection_scheme='gradient_upwind', "
                            f"numerical_hamiltonian={numerical_hamiltonian!r}) evaluates H at an upwind momentum "
                            f"that is MONOTONE only for an H even in each momentum component and nondecreasing in "
                            f"its magnitude (consistency needs no hypothesis) (#2311, #2313). "
                            f"{type(H).__name__} is not, at x={x.tolist()}, m={m}: {violation}. "
                            f"advection_scheme='gradient_centered' selects no upwind momentum and is not monotone; "
                            f"it cannot solve a DualHamiltonian in d >= 2 either (#2315). A monotone upwind momentum "
                            f"for this H is #2316."
                        )


class HJBFDMSolver(BaseHJBSolver):
    """
    Finite-difference solver for the HJB equation, implicit in time.

    In 1-D each step is solved by the Newton method of `base_hjb`; in nD by Newton's method or by a fixed point
    (``solver_type``). A grid of more than three dimensions is warned about, since its number of nodes grows as N^d.

    Geometry:
        A `CartesianGrid` with uniform spacing (`TensorProductGrid`); any other is refused at construction.

    Boundary conditions:
        Dirichlet, Neumann and no-flux walls, and the periodic axes that the grid declares. Any other type is refused.

    Example:
        >>> solver = HJBFDMSolver(problem, advection_scheme="gradient_upwind")
        >>> U = solver.solve_hjb_system(M, U_terminal, U_guess)
    """

    from mfgarchon.alg.base_solver import SchemeFamily

    _scheme_family = SchemeFamily.FDM

    # This solver reads the other populations' densities (cross_density). MultiPopulationIterator refuses, for more than
    # one population, a solver that does not declare it.
    _honors_multipop_cross_density = True

    # The wall conditions this solver assembles; any other type is refused. A periodic axis is the geometry's
    # declaration, not a condition type.
    _SUPPORTED_BC_TYPES: frozenset = frozenset({BCType.DIRICHLET, BCType.NEUMANN, BCType.NO_FLUX})
    # The nD Newton can retry a step with value iteration.
    _inner_failure_policies = ("raise", "record", "fallback")

    def __init__(
        self,
        problem: MFGProblem,
        solver_type: Literal["fixed_point", "newton"] = "newton",
        advection_scheme: HJBAdvectionScheme = "gradient_upwind",
        numerical_hamiltonian: NumericalHamiltonian = DEFAULT_NUMERICAL_HAMILTONIAN,
        relaxation: float = 1.0,
        max_newton_iterations: int | None = None,
        newton_tolerance: float | None = None,
        constraint: ConstraintProtocol | None = None,
        on_inner_failure: str | None = None,
        *,
        jacobian: Callable[..., NDArray | sparse.spmatrix] | None = None,
        backend: str | None = None,
    ):
        """
        Args:
            problem: The MFG problem, on a uniform grid
            solver_type: 'newton' or 'fixed_point', in nD; 1-D always uses Newton
            advection_scheme: How the gradient in H is differenced:
                - 'gradient_upwind' (default): a monotone upwind numerical Hamiltonian, first order. In a coupled
                  solve its pair is FP-FDM's 'divergence_upwind'.
                - 'gradient_centered': central differences, second order. Not monotone in general, so the solution may
                  oscillate.
            numerical_hamiltonian: Which monotone numerical Hamiltonian 'gradient_upwind' evaluates:
                - 'engquist_osher' (default): H at sqrt(a+^2 + b-^2) per axis. On the interior its linearisation is
                  the transpose of the FDM FP 'divergence_upwind' operator, local maxima included; the wall rows are
                  not, because `build_linearized_operator` zeroes them. C^1 wherever H is.
                - 'rouy_tourin': H at max(a+, -b-) per axis, the min/max form. Not C^1 where the branches tie, so its
                  Jacobian there is a Clarke element.
                The two differ only at a discrete local maximum along an axis.
            relaxation: The fixed point's under-relaxation factor, in (0, 1]
            max_newton_iterations: Each step's budget of iterations, the fixed point's too. Default 30.
            newton_tolerance: The inner stop's relative tolerance, rtol in `base_hjb.hjb_step_threshold`: a step stops
                once its residual's L2 norm under the problem's measure is at most the bound given there. Default 1e-6.
            constraint: The set K of a variational inequality:
                - ObstacleConstraint: u ≥ ψ or u ≤ ψ
                - BilateralConstraint: ψ_lower ≤ u ≤ ψ_upper
                - None: no constraint (default)
                Each step's solution is projected onto K before the next, earlier step reads it. The terminal
                condition is the caller's data and must already lie in K: one that does not is refused, not projected.
                A NaN or infinite projection of a finite value is refused by name.
            on_inner_failure: What a time step whose nonlinear solve stops without a root does.
                - 'raise': Raise ConvergenceError (default).
                - 'record': Keep the iterate, record the step in `inner_solve_failures()`, and warn. A coupled solve
                  sets this for its sweeps and does not report convergence over a recorded step.
                - 'fallback': Retry a failed nD Newton step with value iteration, and record if that fails too. On the
                  1-D Newton and the nD fixed point, which have no fallback, it records as 'record' does.
            jacobian: The matrix of the Newton step, ``jacobian(t, u, m)`` read by the names it declares, in place of
                the one the solver assembles from the Hamiltonian's ``dp``. None (default) assembles it.
                - It returns the derivative in u of the step's equations,
                  ``F(u) = (u - u_next) / dt - D Lap u + H(t, x, grad u, m) - S`` as the solver discretizes them, the
                  time term's ``I / dt`` included: a real (N, N) matrix, scipy.sparse or ndarray, one row per equation
                  and one column per node, in C order.
                - ``u`` is Newton's iterate and ``m`` the density the step reads, copies on the grid's shape. ``t`` is
                  the time of the level the step solves for.
                - The row of a Dirichlet node is the solver's own, and what the callable puts there is not read.
                - It steers the iteration and does not enter the stop, which reads F: a wrong matrix costs steps, or
                  the step fails. Where F has one root, as for a monotone scheme, the answer is the default's to the
                  tolerance; 'gradient_centered' is not monotone in general.
                - The time steps of this solver read it, and nothing else does: `build_linearized_operator`, which the
                  strict-adjoint Fokker-Planck reads, and `NewtonMFGSolver`, whose own Jacobian differentiates whole
                  sweeps, do not.
                - It is called with ``(t, u, m)`` and nothing else. The ``volatility=`` and ``cross_density=`` of
                  `solve_hjb_system` do not reach it, and ``m`` is this population's density alone: under either, the
                  terms they change are the caller's to write into the matrix.
                - With solver_type='fixed_point' it is refused in every dimension: in nD that iteration solves no
                  linear system, and 1D takes Newton whatever solver_type says.
            backend: 'numpy' or None, which are the same. The solver computes on NumPy and refuses any other.
        """
        import warnings

        super().__init__(problem)
        grid = require_uniform_grid(problem.geometry, "HJBFDMSolver")

        # "torch" and "jax" are refused before a backend is made, so neither package has to be installed;
        # `create_backend` owns the other names.
        from mfgarchon.backends import NumPyBackend, create_backend

        if backend in ("torch", "jax") or not isinstance(create_backend(backend or "numpy"), NumPyBackend):
            raise NotImplementedError(
                f"HJBFDMSolver computes on NumPy and cannot use backend={backend!r}. Leave `backend` out, or pass "
                "backend='numpy' (#2844)."
            )

        valid_schemes = {"gradient_centered", "gradient_upwind"}
        if advection_scheme not in valid_schemes:
            raise ValueError(f"Invalid advection_scheme: '{advection_scheme}'. Valid options: {sorted(valid_schemes)}")
        self.advection_scheme = advection_scheme
        self.use_upwind = advection_scheme == "gradient_upwind"
        # The names come from the owner's Literal, not a second list of them.
        if numerical_hamiltonian not in get_args(NumericalHamiltonian):
            raise ValueError(
                f"Invalid numerical_hamiltonian: {numerical_hamiltonian!r}. Valid options: "
                f"{sorted(get_args(NumericalHamiltonian))} (#2313)."
            )
        self.numerical_hamiltonian: NumericalHamiltonian = numerical_hamiltonian

        self.max_newton_iterations = base_hjb.checked_inner_budget(
            max_newton_iterations if max_newton_iterations is not None else base_hjb.DEFAULT_NEWTON_MAX_ITERATIONS,
            "max_newton_iterations",
            "HJBFDMSolver",
        )
        self.newton_tolerance = base_hjb.checked_inner_tolerance(newton_tolerance, "newton_tolerance", "HJBFDMSolver")
        self.solver_type = solver_type
        self.relaxation = relaxation
        self.constraint = constraint
        self.on_inner_failure = "raise" if on_inner_failure is None else on_inner_failure

        if not 0 < relaxation <= 1.0:
            raise ValueError(f"relaxation must be in (0,1], got {relaxation}")
        if solver_type not in ("fixed_point", "newton"):
            raise ValueError(f"HJBFDMSolver: solver_type must be 'fixed_point' or 'newton', got {solver_type!r}")
        if jacobian is not None and solver_type == "fixed_point":
            raise ValueError(
                "HJBFDMSolver: jacobian is the matrix of a Newton step, and solver_type='fixed_point' asks for the "
                "iteration without one. Leave one of the two out."
            )
        self._jacobian: BoundCallable | None = (
            None if jacobian is None else bind_user_callable(jacobian, JACOBIAN_SLOTS, role="HJBFDMSolver jacobian")
        )

        self._newton_config = {
            "max_iterations": self.max_newton_iterations,
            "tolerance": self.newton_tolerance,
        }

        self.dimension = self._detect_dimension()
        if self.dimension == 1:
            self.hjb_method_name = "FDM"
        else:
            self.hjb_method_name = f"FDM-{self.dimension}D-{solver_type}"

        if self.use_upwind:
            _refuse_a_hamiltonian_the_upwind_momentum_cannot_serve(problem, self.dimension, self.numerical_hamiltonian)

        if self.dimension > 1:
            self.grid = grid
            self.shape = tuple(self.grid.get_grid_shape())
            self.spacing = self.grid.get_grid_spacing()
            self.N_total = int(np.prod(self.shape))
            self.dt = problem.dt
            # What every norm of the inner solve reads, and its bound
            self.measure: SpatialMeasure = problem.spatial_measure()

            if self.dimension > 3:
                warnings.warn(
                    f"FDM solver in {self.dimension}D requires {self.N_total:,} grid points. "
                    f"Consider GFDM or sparse methods for d>3.",
                    UserWarning,
                    stacklevel=2,
                )

            # Each solve is handed its step's bound. The fixed point is built per step, by `_fixed_point_solver`, since
            # its norm reads that step's Dirichlet rows.
            self.nonlinear_solver: NewtonSolver | None = None
            if solver_type == "newton":
                self.nonlinear_solver = NewtonSolver(
                    max_iterations=self.max_newton_iterations,
                    tolerance=None,
                    sparse=True,
                    norm=lambda F: base_hjb.hjb_residual_norm(F, self.measure),
                )

        # The BC and the matrices `_one_sided_matrices` built under it
        self._one_sided_matrices_of: tuple[Any, list] | None = None

        self._bc_warning_emitted: bool = False

        self._laplacian_op: object | None = None

        # A condition this solver cannot honour is refused here; each solve reads the conditions again.
        self._validate_bc_support(self.get_boundary_conditions())

    def _get_laplacian_op(self):
        """The Laplacian of the diffusion term, built once."""
        if self._laplacian_op is None:
            bc = self.get_boundary_conditions()
            self._laplacian_op = laplacian_operator(self.problem.geometry, bc=bc)
        return self._laplacian_op

    def _log_cfl_diagnostic(self, volatility: Any = None) -> None:
        """Log the diffusive CFL number D dt / dx² where it is above 0.5: the first time at INFO, then at DEBUG, since
        a coupled solve calls this every sweep. The implicit scheme is stable at any step, and its error in time
        grows with dt. With ``solver_type="fixed_point"`` at its default relaxation, a step's iteration can diverge
        once this number is above about 1 / (4 d).
        """
        try:
            dt = self.problem.dt
            dx = self.problem.geometry.get_grid_spacing()[0]
            volatility = volatility if volatility is not None else self.problem.volatility
            if not isinstance(volatility, (int, float)):
                return  # a per-point or callable volatility has no single diffusive CFL number
            sigma = float(volatility)
            # D = sigma^2/2, the coefficient of the diffusion term
            cfl_diffusive = 0.5 * sigma**2 * dt / dx**2
            if cfl_diffusive > 0.5:
                log_fn = logger.debug if getattr(self, "_cfl_logged", False) else logger.info
                log_fn(
                    "CFL diagnostic (HJB FDM): diffusive=%.2f (sigma=%.3g, dt=%.3g, dx=%.3g). "
                    "Implicit scheme is stable but accuracy may degrade for CFL >> 1.",
                    cfl_diffusive,
                    sigma,
                    dt,
                    dx,
                )
                self._cfl_logged = True
        except (AttributeError, IndexError, TypeError):
            pass  # no spacing or no scalar volatility: nothing to log

    def solve_hjb_system(
        self,
        M_density: NDArray | None = None,
        U_terminal: NDArray | None = None,
        U_coupling_prev: NDArray | None = None,
        volatility: float | NDArray | None = None,
        progress_callback: Callable[[int], None] | None = None,
        show_progress: bool | None = None,
        source_term: Callable | None = None,
        volatility_kind: str | None = None,
        *,
        cross_density=None,  # (Nt+1, K*Nx), the populations' densities stacked
    ) -> NDArray:
        """
        Solve the HJB equation backward in time (`BaseHJBSolver.solve_hjb_system`).

        Args:
            M_density: The density at the Nt + 1 time levels, on the grid's shape
            U_terminal: The terminal value u(T, x)
            U_coupling_prev: The value function of the previous sweep, or a guess. In nD each step's iteration starts
                from it; in 1-D it is not read.
            volatility: Overrides the problem's volatility; None uses it, with its kind
            volatility_kind: 'field' or 'tensor' for an array override
            source_term: S(t, x), one value per point
            cross_density: The populations' densities stacked, in 1-D only

        Raises:
            ValueError: On a periodic axis whose last node repeats node 0, the value function has two values there, so
                the density or an input read at x does.
        """
        # The terminal value is refused here if it is not finite, before any work. Every other array is judged by the
        # step that reads it.
        refuse_a_non_finite_read(
            f"{type(self).__name__}.solve_hjb_system",
            "its door",
            {"U_terminal": U_terminal},
        )
        if M_density is None:
            raise ValueError("M_density is required")
        if U_terminal is None:
            raise ValueError("U_terminal is required")
        if U_coupling_prev is None:
            raise ValueError("U_coupling_prev is required")
        self._begin_inner_solve_record()
        # Refuses a boundary condition this solver cannot honour, before any work.
        self.get_boundary_conditions()
        # Every computed step is projected onto the constraint's set, but the terminal value is returned as it was
        # given, so it must already lie in the set.
        if self.constraint is not None:
            # U_terminal is finite here, so whether it lies in the set can be checked.
            u_terminal = np.asarray(U_terminal, dtype=float)
            projected = base_hjb.projected_onto(self.constraint, u_terminal, "its door, for U_terminal")
            violation = float(np.max(np.abs(projected - u_terminal)))
            if violation > 1e-12 * max(1.0, float(np.max(np.abs(u_terminal)))):
                raise ValueError(
                    f"U_terminal lies outside the constraint set of {type(self.constraint).__name__}: projecting it "
                    f"moves it by up to {violation:.3e}. The terminal condition is returned as given, so it must "
                    f"satisfy the constraint; pass constraint.project(U_terminal) if that is the terminal condition "
                    f"you mean (Issue #2036)."
                )
        # Only the 1-D residual reads the other populations' densities.
        if cross_density is not None and self.dimension != 1:
            raise NotImplementedError(
                "Multi-population cross-density coupling (Issue #1071) is currently validated "
                f"only for the 1D FDM path; got dimension={self.dimension}. Run multi-population "
                "MFG in 1D, or extend and validate the nD batch Hamiltonian path first."
            )
        self._log_cfl_diagnostic(volatility)

        if self.dimension == 1:
            bc = self.get_boundary_conditions()

            domain_bounds = None
            try:
                bounds = self.problem.geometry.get_bounds()
                # shape (1, 2)
                domain_bounds = np.array([[bounds[0][0], bounds[1][0]]])
            except AttributeError:
                pass

            from contextlib import suppress

            logger.debug(f"[DEBUG Issue #542] BC passed to solve_hjb_system_backward: {bc}")
            if bc is not None:
                with suppress(AttributeError):
                    logger.debug(f"[DEBUG Issue #542] BC has {len(bc.segments)} segments")

            U_solution = base_hjb.solve_hjb_system_backward(
                M_density_from_prev_picard=M_density,
                U_final_condition_at_T=U_terminal,
                U_from_prev_picard=U_coupling_prev,
                problem=self.problem,
                max_newton_iterations=self.max_newton_iterations,
                newton_tolerance=self.newton_tolerance,
                volatility=volatility,
                volatility_kind=volatility_kind,
                use_upwind=self.use_upwind,
                numerical_hamiltonian=self.numerical_hamiltonian,
                bc=bc,
                domain_bounds=domain_bounds,
                source_term=source_term,
                cross_density=cross_density,
                failures=self._inner_solve_failures,
                on_failure="record"
                if self.on_inner_failure == "fallback"
                else self.on_inner_failure,  # 1-D has no fallback
                constraint=self.constraint,
                jacobian=self._jacobian,
            )
        else:
            U_solution = self._solve_hjb_nd(
                M_density,
                U_terminal,
                U_coupling_prev,
                volatility,
                volatility_kind=volatility_kind,
                progress_callback=progress_callback,
                source_term=source_term,
                show_progress=show_progress,
            )
        # The equation at the two copies of a periodic axis's repeated node differs only by what is read at x.
        where, times = f"{type(self).__name__}.solve_hjb_system", self.problem.tSpace
        try:
            refuse_two_values_at_a_repeated_node(
                U_solution,
                self.problem.geometry,
                name=f"{where}: the value function",
                times=times,
                rounding=VALUE_ROUNDING,
                remedy="U_terminal, or an input the equation reads at x, takes two values there: the Hamiltonian, its "
                "potential, the state_penalty, the coupling cost, source_term_hjb, the volatility, the constraint or, "
                "in nD, the starting guess. Write it as a function of x modulo the period.",
            )
        except ValueError:
            # The density is no input of the caller's: where it is the one that differs, it is the cause to name.
            refuse_two_values_at_a_repeated_node(
                M_density,
                self.problem.geometry,
                name=f"{where}: M_density",
                times=times,
                remedy="The FP solver returned it so: FPParticleSolver's does not close on a periodic axis (#2804), and "
                "another's need not where source_term_fp takes two values there.",
            )
            raise
        return U_solution

    def _solve_hjb_nd(
        self,
        M_density: NDArray,
        U_final: NDArray,
        U_prev: NDArray,
        volatility: float | NDArray | Callable | None = None,
        volatility_kind: str | None = None,
        progress_callback: Callable[[int], None] | None = None,
        source_term: Callable | None = None,  # S(t, x)
        show_progress: bool | None = None,
    ) -> NDArray:
        """The nD solve: one nonlinear solve per time step, backward from ``U_final``.

        The volatility is read by its declared kind: a scalar, a field or a per-point callable goes through
        CoefficientField; a tensor is admitted only as a constant diagonal (d, d) Sigma, the one case the
        axis-weighted Laplacian is exact for.
        """
        # Nt intervals
        n_time_points = self.problem.Nt + 1
        expected_shape = (n_time_points, *self.shape)
        if M_density.shape != expected_shape:
            raise ValueError(f"M_density shape {M_density.shape} != {expected_shape}")
        if U_final.shape != self.shape:
            raise ValueError(f"U_final shape {U_final.shape} != {self.shape}")

        # By the declared kind and never by the shape, since a (d, d) field on a d x d grid and a (d, d) tensor have the
        # same one.
        volatility, volatility_kind = resolve_volatility_override(
            volatility, volatility_kind, problem=self.problem, consumer="HJBFDMSolver.solve_hjb_system"
        )
        is_tensor = volatility_kind == "tensor"
        if is_tensor:
            if callable(volatility):
                raise NotImplementedError(_UNASSEMBLED_TENSOR_REFUSAL.format(what="a callable"))
            if np.ndim(volatility) != 2:
                raise NotImplementedError(
                    _UNASSEMBLED_TENSOR_REFUSAL.format(what=f"per point, shape {np.shape(volatility)}")
                )
            if not is_diagonal_tensor(np.asarray(volatility)):
                raise NotImplementedError(_UNASSEMBLED_TENSOR_REFUSAL.format(what="non-diagonal"))

        U_solution = np.zeros(expected_shape, dtype=np.float64)
        U_solution[n_time_points - 1] = U_final.copy()

        # The caller's progress_callback replaces the solver's own bar
        use_external_progress = progress_callback is not None

        from mfgarchon.utils.progress import create_progress_bar, should_show_progress

        timestep_iter = create_progress_bar(
            range(n_time_points - 2, -1, -1),
            verbose=should_show_progress(show_progress) and not use_external_progress,
            desc=f"HJB {self.dimension}D-FDM ({self.solver_type})",
        )

        for n in timestep_iter:
            U_next = U_solution[n + 1]
            M_n = density_the_hjb_step_reads(M_density, n)
            U_guess = U_prev[n]

            d = self.dimension
            volatility_tensor_at_n = None
            volatility_at_n = None

            if is_tensor:
                volatility_tensor_at_n = np.asarray(volatility)  # a constant diagonal (d, d) Sigma, checked above
            else:
                # A scalar, a field, or a callable read per point
                diffusion = self.problem.get_diffusion_coefficient_field(
                    override=volatility, field_name="volatility", dimension=d
                )
                volatility_at_n = diffusion.evaluate_at(
                    timestep_idx=n, grid=self.grid.coordinates, density=M_n, dt=self.problem.dt
                )

            t_current = n * self.dt

            if source_term is not None:
                x_grid = self.problem.geometry.get_spatial_grid()  # (N, d)
                source_at_n = evaluate_solver_source(
                    source_term, t=t_current, x=x_grid, dimension=self.problem.dimension, hjb_step=n
                ).reshape(self.shape)
            else:
                source_at_n = None

            U_solution[n] = self._solve_single_timestep(
                U_next,
                M_n,
                U_guess,
                volatility_at_n,
                volatility_tensor_at_n,
                time=t_current,
                constraint=self.constraint,
                source_term=source_at_n,
                source_callable=source_term,
                t_idx=n,
            )

            if progress_callback is not None:
                progress_callback(1)

        return U_solution

    def _solve_single_timestep(
        self,
        U_next: NDArray,
        M_next: NDArray,
        U_guess: NDArray,
        volatility_at_n: float | NDArray | None = None,
        volatility_tensor_at_n: NDArray | None = None,
        *,
        time: float,
        constraint: ConstraintProtocol | None = None,
        source_term: NDArray | None = None,
        source_callable: Callable | None = None,  # what source_term was evaluated from, to name a part
        t_idx: int = -1,
    ) -> NDArray:
        """
        Solve one time step of -∂u/∂t + H(x, ∇u, m, t) - (σ²/2) Δu = S.

        Newton solves ``F(u) = (u - u_next)/dt + H - (σ²/2) Δu - S = 0``, and the fixed point
        ``u = G(u) = u_next - dt (H - (σ²/2) Δu - S)``.

        A Dirichlet node's equation is u - g = 0 in both, so the solve's root holds the condition and nothing is
        written afterwards. A Neumann wall keeps its PDE row, whose ghost, mirrored about the wall node, imposes du/dn
        = g.

        Args:
            U_next: The value function at the next time level
            M_next: The density the step reads
            U_guess: The iterate the solve starts from
            volatility_at_n: The volatility sigma at the step's time, a number or one value per node; None is the
                problem's
            volatility_tensor_at_n: A constant diagonal (d, d) Sigma, whose diffusion is Sigma_ii^2/2 on axis i, or
                None
            time: The step's time
            constraint: The set K the solution is projected onto, or None
            source_term: S at the step's time, on the grid's shape
            t_idx: The step's index, for a failure's report
        """
        bc = self.get_boundary_conditions()
        # The rows read the same owner as the ghosts, with the same geometry, so they are the ghosts' faces, and a
        # placement the owner refuses is refused before the solve.
        wall, g_wall = dirichlet_wall_rows(bc, self.shape, time, self.problem.geometry)

        def name_a_non_finite_read_at_the_start() -> None:
            # A value the step read at its start state that is non-finite makes the step fail: the iterate it starts
            # from, U at t_{n+1}, the data or the density. It is named here, by the 1-D residual's naming, each term
            # read again as it is assembled. A residual that is non-finite only at a later iterate is not named, and the
            # failure goes to the owner's policy (#2993).
            solver = f"HJBFDMSolver's {'Newton' if self.solver_type == 'newton' else 'fixed-point'} step"
            refuse_a_non_finite_read(solver, f"the iterate it starts from, at t={time:g}", {"U_coupling_prev": U_guess})
            name_the_terms_at_the_start(solver)

        def name_the_terms_at_the_start(solver: str) -> None:
            from mfgarchon.alg.numerical.hjb_solvers.base_hjb import _refuse_a_non_finite_hjb_term

            def start_state() -> tuple[dict[int, NDArray], NDArray]:
                gradients = self._compute_gradients_nd(U_guess, time=time)
                return gradients, self._evaluate_hamiltonian_nd(
                    U_guess, M_next, gradients, volatility_at_n, volatility_tensor_at_n, time=time
                )

            # The step's own evaluation at its start state, run again. Newton's handler below takes a ValueError or
            # RuntimeError from it as a failed step, so the same error here decides nothing, and the step's own failure
            # stands. A refusal of a callable is neither, and leaves the step.
            evaluated = run_a_naming_read(start_state)
            if evaluated is None:
                return
            gradients, H_values = evaluated
            rhs = H_values if source_term is None else H_values - source_term
            momenta = np.stack(
                [np.ravel(gradients[d]) if d in gradients else np.zeros(U_guess.size) for d in range(self.dimension)],
                axis=-1,
            )
            _refuse_a_non_finite_hjb_term(
                np.where(wall, 0.0, rhs).ravel(),
                self.problem,
                time,
                self.problem.geometry.get_spatial_grid(),
                momenta,
                np.asarray(M_next, dtype=float).ravel(),
                np.asarray(H_values, dtype=float).ravel(),
                None if source_term is None else np.asarray(source_term, dtype=float).ravel(),
                source_callable,
                solver=solver,
                volatility=None if volatility_at_n is None else np.asarray(volatility_at_n, dtype=float).ravel(),
                hjb_step=t_idx if t_idx >= 0 else None,
            )

        used_fallback = False
        level = 0.0
        threshold: float | None = None
        if self.solver_type == "fixed_point":

            def G(U: NDArray) -> NDArray:
                gradients = self._compute_gradients_nd(U, time=time)
                H_values = self._evaluate_hamiltonian_nd(
                    U, M_next, gradients, volatility_at_n, volatility_tensor_at_n, time=time
                )
                rhs = H_values
                if source_term is not None:
                    rhs = rhs - source_term
                return np.where(wall, g_wall, U_next - self.dt * rhs)

            threshold = self._step_threshold(U_next, self._fixed_point_residual(G(U_next) - U_next, wall), wall)
            fixed_point = self._fixed_point_solver(self.max_newton_iterations, wall)
            U_solution, info = fixed_point.solve(G, U_guess, tolerance=threshold)
            if not info.converged:
                name_a_non_finite_read_at_the_start()

        else:

            def F(U: NDArray) -> NDArray:
                gradients = self._compute_gradients_nd(U, time=time)
                H_values = self._evaluate_hamiltonian_nd(
                    U, M_next, gradients, volatility_at_n, volatility_tensor_at_n, time=time
                )
                residual = (U - U_next) / self.dt + H_values
                if source_term is not None:
                    residual = residual - source_term
                return np.where(wall, U - g_wall, residual)

            def jacobian(U: NDArray) -> sparse.csr_matrix:
                if self._jacobian is not None:
                    return base_hjb.matrix_of_a_callable(
                        self._jacobian, U + level, M_next, wall, lambda u: F(u - level), time
                    )
                return self._step_jacobian(U, M_next, volatility_at_n, volatility_tensor_at_n, wall, F, time=time)

            newton_failed = False
            newton_error: Exception | None = None
            # Evaluated inside the handlers below, so an error F raises at U^{n+1} is taken as Newton's
            try:
                residual_at_U_next = F(U_next)
                level = base_hjb.level_of_a_step(F, U_next, a_row_reads_u_itself(bc, wall), self.dt)
                U_next, U_guess = U_next - level, U_guess - level
                threshold = self._step_threshold(U_next, residual_at_U_next, wall)
                U_solution, info = self.nonlinear_solver.solve(F, U_guess, jacobian=jacobian, tolerance=threshold)
                newton_failed = not info.converged
            except NotImplementedError:
                # An operation the residual does not support is a refusal, not a Newton solve that failed, and is not
                # retried.
                raise
            except ConvergenceError:
                # An inner solve that already went through the owner: its answer stands. A ConvergenceError is a
                # RuntimeError, so the clause below would turn it into a fallback, or into a second error.
                raise
            except NonFiniteReadError:
                # A value read inside the residual is non-finite, refused by name where it is read (a boundary value, a
                # coefficient field): an input's fault, not a failed Newton solve, so neither a fallback nor a
                # ConvergenceError.
                raise
            except (np.linalg.LinAlgError, ValueError, RuntimeError) as e:
                newton_failed = True
                newton_error = e
                from mfgarchon.utils.numerical import SolverInfo

                info = SolverInfo(converged=False, iterations=0, residual=float("inf"), residual_history=[])

            if newton_failed:
                name_a_non_finite_read_at_the_start()
                if self.on_inner_failure == "fallback":
                    # The fixed point's G
                    def G_fallback(U: NDArray) -> NDArray:
                        gradients = self._compute_gradients_nd(U, time=time)
                        H_values = self._evaluate_hamiltonian_nd(
                            U, M_next, gradients, volatility_at_n, volatility_tensor_at_n, time=time
                        )
                        rhs = H_values
                        if source_term is not None:
                            rhs = rhs - source_term
                        return np.where(wall, g_wall, U_next - self.dt * rhs)

                    fallback_solver = self._fixed_point_solver(self.max_newton_iterations * 10, wall)
                    if threshold is None:
                        step_at_U_next = G_fallback(U_next) - U_next
                        threshold = self._step_threshold(U_next, self._fixed_point_residual(step_at_U_next, wall), wall)

                    error_detail = f": {newton_error}" if newton_error else f" (residual: {info.residual:.2e})"
                    import warnings

                    warnings.warn(
                        f"Newton solver failed{error_detail}. "
                        f"Falling back to Value Iteration as explicitly requested "
                        f"(on_inner_failure='fallback').",
                        UserWarning,
                        stacklevel=2,
                    )

                    U_solution, info = fallback_solver.solve(G_fallback, U_guess, tolerance=threshold)
                    used_fallback = True
                elif newton_error is not None:
                    # Newton raised, so there is no iterate to keep under "record"
                    raise ConvergenceError(
                        "newton", info.iterations, info.residual, f"Newton solver failed: {newton_error}"
                    ) from newton_error

        if not info.converged:
            # The fixed point measures the step before it moves: the residual at the iterate the last step started from,
            # not at the one returned.
            fixed_point_residual = (
                "the measure's L2 norm of F_n, read from G(x) - x, at the iterate the last step started from"
            )
            if used_fallback:
                reason, measure = (
                    "value-iteration fallback after a failed Newton did not converge",
                    fixed_point_residual,
                )
            elif self.solver_type == "newton":
                reason, measure = "newton solver failed to converge", "the measure's L2 norm of the Newton residual"
            else:
                reason, measure = f"{self.solver_type} did not converge", fixed_point_residual
            self._inner_solve_failed(
                InnerSolveFailure(
                    t_idx=t_idx,
                    residual=float(info.residual),
                    tolerance=threshold,
                    steps=int(info.iterations),
                    reason=reason,
                    measure=measure,
                )
            )

        U_solution = U_solution + level

        if constraint is not None:
            U_solution = base_hjb.projected_onto(constraint, U_solution, f"t={time:g}")

        return U_solution

    def _step_jacobian(
        self,
        U: NDArray,
        M: NDArray,
        volatility_at_n: float | NDArray | None,
        volatility_tensor_at_n: NDArray | None,
        wall: NDArray,
        residual: Callable[[NDArray], NDArray],
        *,
        time: float,
    ) -> sparse.csr_matrix:
        """The derivative at ``U`` of ``residual``, the Newton residual of `_solve_single_timestep`, by the chain rule.

        On each axis that residual reads U through the backward and forward differences b = B U and f = F U, whose ghosts
        carry the BC: the momentum is p(b, f), with (b + f) / 2 for the central one, and the second difference is
        (f - b) / h. So the derivative is ``I / dt + sum_axes diag(H_p dp/db + D / h) B + diag(H_p dp/df - D / h) F``,
        with D the diffusion coefficient, and a Dirichlet row is the identity's.

        A ``dp`` that is NaN or infinite at a finite p is refused by name, if the residual is finite: if it is not, the
        step's own failure stands, and names what the residual read.
        """
        import scipy.sparse as sparse

        from mfgarchon.core.hamiltonian import checked_control

        gradients = self._compute_gradients_nd(U, time=time)
        p = np.column_stack([gradients[d].ravel() for d in range(self.dimension)])
        H_class = self.problem.hamiltonian_class
        m = np.asarray(M, dtype=float).ravel()
        H_p = checked_control(
            eval_dH_dp_batch(H_class, np.asarray(self.problem.geometry.get_spatial_grid()), m, p, time),
            p,
            reader="HJBFDMSolver._step_jacobian",
            source=H_class,
            m=m,
            method="evaluate_dp",
        )
        if not np.all(np.isfinite(H_p)) and np.all(np.isfinite(residual(U))):
            base_hjb.refuse_a_non_finite_dp(H_p, p, m, wall, time)
        weights: list[tuple[Any, Any]] = [(0.5, 0.5)] * self.dimension
        if self.use_upwind:
            one_sided = self._one_sided_differences_nd(U, time=time)
            weights = [upwind_momentum_derivatives(*one_sided[d], self.numerical_hamiltonian) for d in one_sided]
        if volatility_tensor_at_n is not None:
            D = np.asarray(diffusion_from_volatility(np.diag(volatility_tensor_at_n), kind="field"))
        else:
            sigma = _volatility_at_n(self.problem, volatility_at_n)
            D = np.tile(np.ravel(diffusion_from_volatility(sigma, kind="field")), (self.dimension, 1))

        J = sparse.identity(U.size, format="csr") / self.dt
        for d, (backward, forward) in enumerate(self._one_sided_matrices(time)):
            of_backward, of_forward = (H_p[:, d] * np.ravel(weight) for weight in weights[d])
            J += sparse.diags(of_backward + D[d] / self.spacing[d]) @ backward
            J += sparse.diags(of_forward - D[d] / self.spacing[d]) @ forward
        return base_hjb._with_the_walls_rows(J, wall)

    def _one_sided_matrices(self, time: float) -> list[tuple[sparse.csr_matrix, sparse.csr_matrix]]:
        """The matrices of `_one_sided_operators`, kept while the BC is the same object."""
        bc = self.get_boundary_conditions()
        if self._one_sided_matrices_of is None or self._one_sided_matrices_of[0] is not bc:
            matrices = [
                (
                    backward.as_scipy_sparse(max_grid_size=self.N_total),
                    forward.as_scipy_sparse(max_grid_size=self.N_total),
                )
                for backward, forward in self._one_sided_operators(time)
            ]
            self._one_sided_matrices_of = (bc, matrices)
        return self._one_sided_matrices_of[1]

    def _step_threshold(self, U_next: NDArray, residual_at_U_next: NDArray, wall: NDArray) -> float:
        """The step's bound, from F_n at U^{n+1} and the rows its Dirichlet walls do not replace."""
        return base_hjb.hjb_step_threshold(
            self.newton_tolerance, self.measure, U_next, residual_at_U_next, ~wall, self.problem
        )

    def _fixed_point_residual(self, step: NDArray, wall: NDArray) -> NDArray:
        """F_n(u) from the fixed point's step ``G(u) - u``. G returns U^{n+1} - dt (H - S) on the PDE rows and g on
        the Dirichlet rows, so the step is -dt F_n(u) on the first and -(u - g) = -F_n(u) on the second."""
        return np.where(wall, -step, -step / self.dt)

    def _fixed_point_solver(self, max_iterations: int, wall: NDArray) -> FixedPointSolver:
        """A fixed-point solver for one step, whose norm is the measure's L2 of F_n read from ``G(u) - u``, the
        quantity Newton's stop reads, so both compare it with the step's bound."""
        return FixedPointSolver(
            relaxation=self.relaxation,
            max_iterations=max_iterations,
            tolerance=None,
            norm_type="absolute",
            norm=lambda step: base_hjb.hjb_residual_norm(self._fixed_point_residual(step, wall), self.measure),
        )

    def _compute_gradients_nd(self, U: NDArray, *, time: float) -> dict[int, NDArray]:
        """The momentum on each axis, under the solver's BC and advection scheme.

        Args:
            U: The value function at one time level
            time: The time a time-dependent boundary value is read at

        Returns:
            ``{d: p_d}``, and U itself under the key -1. With 'gradient_upwind' p_d is the momentum of
            ``numerical_hamiltonian``, and otherwise the central ∂u/∂x_d.
        """
        gradients: dict[int, NDArray] = {-1: U}

        # The operators are built at the step's time, so a time-dependent boundary value is read at it.
        if self.use_upwind:
            for d, (backward, forward) in self._one_sided_differences_nd(U, time=time).items():
                gradients[d] = upwind_momentum(backward, forward, self.numerical_hamiltonian)
            return gradients

        grad_ops = gradient_operator(self.problem.geometry, bc=self.get_boundary_conditions(), time=time)

        for d in range(self.dimension):
            gradients[d] = grad_ops[d](U)

        return gradients

    def _one_sided_differences_nd(self, U: NDArray, *, time: float) -> dict[int, tuple[NDArray, NDArray]]:
        """``{d: (backward, forward)}`` differences along each axis, with the solver's BC ghost padding."""
        return {d: (backward(U), forward(U)) for d, (backward, forward) in enumerate(self._one_sided_operators(time))}

    def _one_sided_operators(self, time: float) -> list[tuple[PartialDerivOperator, PartialDerivOperator]]:
        """The backward and forward difference along each axis, under the solver's BC."""
        bc = self.get_boundary_conditions()
        backward = gradient_operator(self.problem.geometry, bc=bc, time=time, scheme="backward")
        forward = gradient_operator(self.problem.geometry, bc=bc, time=time, scheme="forward")
        return list(zip(backward, forward, strict=True))

    def _evaluate_hamiltonian_nd(
        self,
        U: NDArray,
        M: NDArray,
        gradients: dict[int, NDArray],
        volatility_at_n: float | NDArray | None = None,
        volatility_tensor_at_n: NDArray | None = None,
        *,
        time: float,
    ) -> NDArray:
        """``H(x, p, m, t) - (σ²/2) ΔU`` at every node (`_evaluate_hamiltonian_vectorized`)."""
        return self._evaluate_hamiltonian_vectorized(
            U, M, gradients, volatility_at_n, volatility_tensor_at_n, time=time
        )

    def _evaluate_hamiltonian_vectorized(
        self,
        U: NDArray,
        M: NDArray,
        gradients: dict[int, NDArray],
        volatility_at_n=None,
        volatility_tensor_at_n=None,
        *,
        time: float,
    ) -> NDArray:
        """
        ``H(x, p, m, t) - (σ²/2) ΔU`` at every node, in one call of the Hamiltonian.

        Args:
            U: The value function at one time level
            M: The density at the step's level
            gradients: ``{d: p_d}``, from `_compute_gradients_nd`
            volatility_at_n: The volatility sigma, a number or one value per node; None is the problem's
            volatility_tensor_at_n: A constant diagonal (d, d) Sigma, whose diffusion is Sigma_ii^2/2 on axis i, or
                None
            time: The time H and the boundary values are read at

        Returns:
            The values on the grid's shape
        """
        coord_grids = np.meshgrid(*self.grid.coordinates, indexing="ij")
        x_grid = np.stack([g.ravel() for g in coord_grids], axis=-1)  # (N_total, d)

        p_components = []
        for d in range(self.dimension):
            if d in gradients:
                p_components.append(gradients[d].ravel())
            else:
                p_components.append(np.zeros(x_grid.shape[0]))
        p_grid = np.stack(p_components, axis=-1)  # (N_total, d)

        m_grid = M.ravel()  # (N_total,)

        if volatility_tensor_at_n is not None:
            # Only a constant diagonal (d, d) Sigma reaches here, since `_solve_hjb_nd` refuses the rest, so the axis
            # weights are its diagonal's.
            sigma_diag = np.diag(volatility_tensor_at_n)  # (d,)

            H_class = self.problem.hamiltonian_class
            H_convective = eval_H_batch(H_class, x_grid, m_grid, p_grid, time)

            from mfgarchon.operators.stencils.finite_difference import weighted_laplacian_with_bc

            bc = self.get_boundary_conditions()
            spacings = list(self.problem.geometry.get_grid_spacing())
            # The axis weights multiply d^2u/dx_d^2 as they are, so they are the diffusions sigma_d^2/2 and not the
            # volatilities sigma_d.
            aniso_lap = weighted_laplacian_with_bc(
                U.reshape(self.shape),
                spacings,
                axis_weights=diffusion_from_volatility(sigma_diag, kind="field"),
                bc=bc,
                time=time,
                periods=wrapped_axes(bc, self.problem.geometry),
            ).ravel()

            H_values_flat = H_convective - aniso_lap

        else:
            H_class = self.problem.hamiltonian_class
            H_convective = eval_H_batch(H_class, x_grid, m_grid, p_grid, time)

            sigma = _volatility_at_n(self.problem, volatility_at_n)
            # The kept operator reads its BC at its own `time`: it is set to this step's, or a time-dependent value
            # would be read at the time the operator was built, while the gradient reads the step's.
            laplacian = self._get_laplacian_op()
            laplacian.time = time
            lap_u = laplacian(U).ravel()
            # A per-point D comes on the grid's shape; the Laplacian is flat.
            D = np.ravel(diffusion_from_volatility(sigma, kind="field"))
            H_values_flat = H_convective - (D if D.size > 1 else D.item()) * lap_u

        return H_values_flat.reshape(self.shape)

    def build_advection_matrix(
        self,
        U: NDArray,
        *,
        time: float | None = None,
    ) -> sparse.csr_matrix:
        """
        The upwind matrix of v · ∇ for the drift v = -c ∇U, with c the Hamiltonian's (`fp_drift_coefficient`),
        upwinded on the sign of v.

        Its transpose is not the FP solver's operator. The strict-adjoint coupling uses `build_linearized_operator`.

        Args:
            U: The value function at one time level, on the grid's shape
            time: The time a time-dependent boundary value is read at

        Returns:
            A CSR matrix of shape (N, N), its nodes in C order. An entry whose neighbour is outside the grid is left
            out.

        Note:
            The velocity is ``-c p`` with ``p`` the momentum of the solver's ``numerical_hamiltonian``, or, in more than
            one dimension, the central difference under ``gradient_centered``. The upwind one is the optimal control
            only where the momentum is a single one-sided difference. At a discrete local maximum ``engquist_osher``
            takes ``sqrt((a+)^2 + (b-)^2)``, up to ``sqrt(2)`` times either difference, so this matrix depends on the
            preset and its velocity is not the optimal control there.

        Raises:
            NotImplementedError: The geometry has a periodic axis; no entry crosses the seam.
        """
        periodic = periodic_axes(self.problem.geometry)
        if periodic:
            raise NotImplementedError(
                f"build_advection_matrix: {type(self.problem.geometry).__name__} declares axes {sorted(periodic)} "
                f"periodic, and this matrix has no entry across the seam, so it would treat them as walls (#2911)."
            )
        if self.dimension == 1:
            return self._build_advection_matrix_1d(U, time=time)
        else:
            return self._build_advection_matrix_nd(U, time=time)

    def _build_advection_matrix_1d(
        self,
        U: NDArray,
        *,
        time: float,
    ) -> sparse.csr_matrix:
        """The 1-D matrix of `build_advection_matrix`. At a node with velocity v:

        - v > 0 takes the backward difference: A[i,i] += v/dx, A[i,i-1] -= v/dx
        - v < 0 takes the forward difference: A[i,i] -= v/dx, A[i,i+1] += v/dx
        """
        import scipy.sparse as sparse

        Nx = self.problem.geometry.get_grid_shape()[0]
        dx = self.problem.geometry.get_grid_spacing()[0]

        coupling_coefficient = fp_drift_coefficient(self.problem, context="HJBFDMSolver.build_advection_matrix")

        bc = self.get_boundary_conditions()
        grad_U = base_hjb._compute_gradient_array_1d(
            U,
            dx,
            bc=bc,
            upwind=True,
            time=time,
            numerical_hamiltonian=self.numerical_hamiltonian,
            periods=wrapped_axes(bc, self.problem.geometry),
        )

        velocity = -coupling_coefficient * grad_U

        row_indices = []
        col_indices = []
        data_values = []

        for i in range(Nx):
            v_i = velocity[i]

            if abs(v_i) < 1e-14:
                continue

            if v_i > 0:
                row_indices.append(i)
                col_indices.append(i)
                data_values.append(v_i / dx)

                if i > 0:
                    row_indices.append(i)
                    col_indices.append(i - 1)
                    data_values.append(-v_i / dx)
                # At i = 0 there is no left neighbour
            else:
                row_indices.append(i)
                col_indices.append(i)
                data_values.append(-v_i / dx)

                if i < Nx - 1:
                    row_indices.append(i)
                    col_indices.append(i + 1)
                    data_values.append(v_i / dx)
                # At i = Nx-1 there is no right neighbour

        A = sparse.coo_matrix(
            (data_values, (row_indices, col_indices)),
            shape=(Nx, Nx),
        ).tocsr()

        return A

    def _build_advection_matrix_nd(
        self,
        U: NDArray,
        *,
        time: float,
    ) -> sparse.csr_matrix:
        """The nD matrix of `build_advection_matrix`: the 1-D rule on each axis, summed over the axes."""
        import scipy.sparse as sparse

        coupling_coefficient = fp_drift_coefficient(self.problem, context="HJBFDMSolver.build_advection_matrix")

        gradients = self._compute_gradients_nd(U, time=time)

        velocities = {}
        for d in range(self.dimension):
            velocities[d] = -coupling_coefficient * gradients[d]

        row_indices = []
        col_indices = []
        data_values = []

        N_total = int(np.prod(self.shape))

        for flat_idx in range(N_total):
            multi_idx = self.grid.get_multi_index(flat_idx)

            for d in range(self.dimension):
                dx_d = self.spacing[d]
                v_d = velocities[d][multi_idx]

                if abs(v_d) < 1e-14:
                    continue

                if v_d > 0:
                    row_indices.append(flat_idx)
                    col_indices.append(flat_idx)
                    data_values.append(v_d / dx_d)

                    if multi_idx[d] > 0:
                        neighbor_idx = list(multi_idx)
                        neighbor_idx[d] -= 1
                        neighbor_flat = np.ravel_multi_index(tuple(neighbor_idx), self.shape)
                        row_indices.append(flat_idx)
                        col_indices.append(neighbor_flat)
                        data_values.append(-v_d / dx_d)
                else:
                    row_indices.append(flat_idx)
                    col_indices.append(flat_idx)
                    data_values.append(-v_d / dx_d)

                    if multi_idx[d] < self.shape[d] - 1:
                        neighbor_idx = list(multi_idx)
                        neighbor_idx[d] += 1
                        neighbor_flat = np.ravel_multi_index(tuple(neighbor_idx), self.shape)
                        row_indices.append(flat_idx)
                        col_indices.append(neighbor_flat)
                        data_values.append(v_d / dx_d)

        A = sparse.coo_matrix(
            (data_values, (row_indices, col_indices)),
            shape=(N_total, N_total),
        ).tocsr()

        return A

    def build_linearized_operator(
        self,
        U: NDArray,
        M: NDArray,
        time: float = 0.0,
    ) -> sparse.csr_matrix:
        """
        The advection part of the HJB equation's Jacobian with the upwind momentum:
        ``A[i, j] = Σ_d (∂H/∂p_d)_i (∂p_d,i/∂U_j)``.

        ∂H/∂p is the Hamiltonian's, for any H, and ∂p/∂U comes from the derivatives of ``numerical_hamiltonian``,
        which weigh both one-sided differences. It reads the upwind momentum under ``gradient_centered`` too, and is not
        that solver's Jacobian there. The transpose is the advection operator that a strict-adjoint FP step
        uses (`BlockIterator`'s ``jacobian_transpose``). `build_advection_matrix` is another matrix, built from the
        velocity.

        Under ``engquist_osher`` the transpose is, on the interior, the operator of an FP-FDM with
        ``divergence_upwind``. At a wall it is not: the rows of the boundary nodes are zero, a no-flux wall's. Under
        ``rouy_tourin`` the interior rows and columns that a local maximum touches differ too.

        Args:
            U: The value function at one time level, on the grid's shape
            M: The density H's gradient reads, on the grid's shape
            time: The time H and the boundary values are read at

        Returns:
            A CSR matrix of shape (N, N), its nodes in C order

        Raises:
            NotImplementedError: The geometry has a periodic axis, or the boundary conditions hold a type other than
                Neumann or no-flux.
        """
        # The boundary rows are zero, which is a no-flux wall. A Dirichlet wall, which the solver honours in its own
        # steps, would then keep the mass that should leave, so any type but Neumann and no-flux is refused. A periodic
        # axis has no segment, so it is refused from the geometry.
        periodic = periodic_axes(self.problem.geometry)
        if periodic:
            raise NotImplementedError(
                f"build_linearized_operator (strict-adjoint FP operator, Issue #707) hardcodes no-flux at every "
                f"boundary, and {type(self.problem.geometry).__name__} declares axes {sorted(periodic)} periodic, "
                f"which it would treat as walls. Use the standard coupling path (FixedPointIterator) on a periodic "
                f"geometry (#3125)."
            )
        bc = self.get_boundary_conditions()
        if bc is not None:
            honored = {BCType.NEUMANN, BCType.NO_FLUX}
            requested = {seg.bc_type for seg in getattr(bc, "segments", [])}
            default_bc = getattr(bc, "default_bc", None)
            if default_bc is not None:
                requested.add(default_bc)
            unsupported = requested - honored
            if unsupported:
                names = ", ".join(sorted(str(getattr(t, "value", t)) for t in unsupported))
                raise NotImplementedError(
                    f"build_linearized_operator (strict-adjoint FP operator, Issue #707) hardcodes "
                    f"no-flux at every boundary and does not honor {{{names}}}. The declared BC would "
                    f"be silently treated as no-flux, leaking no mass where a Dirichlet outflow should. "
                    f"Use the standard coupling path (FixedPointIterator) for non-Neumann boundaries, "
                    f"or a Neumann/no-flux BC on the strict-adjoint path (Issue #1564 / RFC #1574)."
                )
        if self.dimension == 1:
            return self._build_linearized_operator_1d(U, M, time=time)
        else:
            return self._build_linearized_operator_nd(U, M, time=time)

    def _build_linearized_operator_1d(
        self,
        U: NDArray,
        M: NDArray,
        *,
        time: float,
    ) -> sparse.csr_matrix:
        """The 1-D matrix of `build_linearized_operator`: ``(∂H/∂p)_i`` times ``∂p_i/∂U_i`` on the diagonal,
        ``∂p_i/∂U_{i-1}`` below it and ``∂p_i/∂U_{i+1}`` above it. Under ``engquist_osher`` both one-sided
        differences carry a weight at a discrete local maximum.
        """
        import scipy.sparse as sparse

        Nx = self.problem.geometry.get_grid_shape()[0]
        dx = self.problem.geometry.get_grid_spacing()[0]
        bc = self.get_boundary_conditions()
        H_class = self.problem.hamiltonian_class

        U_flat = np.asarray(U).ravel()
        M_flat = np.asarray(M).ravel()

        J_D = np.zeros(Nx)
        J_L = np.zeros(Nx)
        J_U = np.zeros(Nx)

        if H_class is None:
            raise ValueError(
                "build_linearized_operator requires a Hamiltonian class with dp() method. "
                "Give the problem a Hamiltonian: Model(hamiltonian=...) or MFGComponents(hamiltonian=...)."
            )

        # The momentum and its derivatives come from the same two one-sided differences.
        backward, forward = base_hjb._one_sided_differences_1d(U_flat, dx, bc=bc, time=time)
        precomputed_grad = upwind_momentum(backward, forward, self.numerical_hamiltonian)

        x_grid = self.problem.geometry.get_spatial_grid()  # (Nx, 1)
        p_grid = precomputed_grad.reshape(-1, 1)  # (Nx, 1)
        from mfgarchon.core.hamiltonian import checked_control

        dH_dp = checked_control(
            eval_dH_dp_batch(H_class, x_grid, M_flat, p_grid, time),
            p_grid,
            reader="HJBFDMSolver._build_linearized_operator_1d",
            source=H_class,
            m=M_flat,
            method="evaluate_dp",
        )  # (Nx, 1)
        boundary = np.isin(np.arange(Nx), (0, Nx - 1))
        base_hjb.refuse_a_non_finite_dp(dH_dp, p_grid, M_flat, boundary, time, matrix="linearised operator")
        dH_dp = dH_dp.ravel()

        # p_i depends on (U_i - U_{i-1})/dx with weight dp/da and on (U_{i+1} - U_i)/dx with weight dp/db
        inv_dx = 1.0 / dx
        d_backward, d_forward = upwind_momentum_derivatives(backward, forward, self.numerical_hamiltonian)

        J_D = dH_dp * (d_backward - d_forward) * inv_dx
        J_L = dH_dp * (-d_backward) * inv_dx
        J_U = dH_dp * d_forward * inv_dx

        # The boundary rows are zero
        J_D[0] = J_D[-1] = 0.0
        J_L[0] = J_L[-1] = 0.0
        J_U[0] = J_U[-1] = 0.0

        J_L_shifted = np.roll(J_L, -1) if Nx > 1 else J_L
        J_U_shifted = np.roll(J_U, 1) if Nx > 1 else J_U

        diags = [J_L_shifted, J_D, J_U_shifted] if Nx > 1 else [J_D]
        offsets = [-1, 0, 1] if Nx > 1 else [0]

        return sparse.spdiags(diags, offsets, Nx, Nx, format="csr")

    def _build_linearized_operator_nd(
        self,
        U: NDArray,
        M: NDArray,
        *,
        time: float,
    ) -> sparse.csr_matrix:
        """The nD matrix of `build_linearized_operator`: the 1-D entries on each axis, summed over the axes."""
        import scipy.sparse as sparse

        H_class = self.problem.hamiltonian_class
        if H_class is None:
            raise ValueError("build_linearized_operator requires a Hamiltonian class with dp() method.")

        N_total = int(np.prod(self.shape))
        M_flat = np.asarray(M).ravel()

        # The momentum and its derivatives come from the same two one-sided differences.
        one_sided = self._one_sided_differences_nd(U, time=time)
        gradients = {d: upwind_momentum(b, f, self.numerical_hamiltonian) for d, (b, f) in one_sided.items()}
        derivatives = {
            d: upwind_momentum_derivatives(b, f, self.numerical_hamiltonian) for d, (b, f) in one_sided.items()
        }

        x_grid = self.problem.geometry.get_spatial_grid()  # (N_total, dim)
        p_grid = np.column_stack([gradients[d].ravel() for d in range(self.dimension)])

        from mfgarchon.core.hamiltonian import checked_control

        dH_dp_all = checked_control(
            eval_dH_dp_batch(H_class, x_grid, M_flat, p_grid, time),
            p_grid,
            reader="HJBFDMSolver._build_linearized_operator_nd",
            source=H_class,
            m=M_flat,
            method="evaluate_dp",
        )
        boundary = np.ones(self.shape, dtype=bool)
        boundary[(slice(1, -1),) * self.dimension] = False
        base_hjb.refuse_a_non_finite_dp(dH_dp_all, p_grid, M_flat, boundary, time, matrix="linearised operator")

        row_indices = []
        col_indices = []
        data_values = []

        for flat_idx in range(N_total):
            multi_idx = self.grid.get_multi_index(flat_idx)

            # The boundary rows are zero
            is_boundary = any(multi_idx[d] == 0 or multi_idx[d] == self.shape[d] - 1 for d in range(self.dimension))
            if is_boundary:
                continue

            for d in range(self.dimension):
                dx_d = self.spacing[d]
                inv_dx_d = 1.0 / dx_d
                dH_dp_d = dH_dp_all[flat_idx, d] if dH_dp_all.shape[1] > 1 else dH_dp_all[flat_idx, 0]

                if abs(dH_dp_d) < 1e-14:
                    continue

                d_backward = float(derivatives[d][0][multi_idx])
                d_forward = float(derivatives[d][1][multi_idx])
                # p_d = w_b * (U_i - U_{i-1})/dx_d + ... : diagonal (w_b - w_f)/dx_d, lower -w_b/dx_d, upper w_f/dx_d
                row_indices.append(flat_idx)
                col_indices.append(flat_idx)
                data_values.append(dH_dp_d * (d_backward - d_forward) * inv_dx_d)
                for offset, weight in ((-1, -d_backward), (+1, d_forward)):
                    if weight == 0.0:
                        continue
                    neighbor_idx = list(multi_idx)
                    neighbor_idx[d] += offset
                    neighbor_flat = np.ravel_multi_index(tuple(neighbor_idx), self.shape)
                    row_indices.append(flat_idx)
                    col_indices.append(neighbor_flat)
                    data_values.append(dH_dp_d * weight * inv_dx_d)

        A = sparse.coo_matrix(
            (data_values, (row_indices, col_indices)),
            shape=(N_total, N_total),
        ).tocsr()

        return A
