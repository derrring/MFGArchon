"""
Finite Difference Method (FDM) for HJB Equation - All Dimensions.

Supports:
    - 1D: Optimized Newton solver from base_hjb
    - 2D/3D/nD: Uses centralized nonlinear solvers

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
    point_tuple,
)
from mfgarchon.utils.exceptions import ConvergenceError  # the one class; exported from hjb_solvers too (#2673)
from mfgarchon.utils.mfg_logging import get_logger
from mfgarchon.utils.non_finite_read import NonFiniteReadError, refuse_a_non_finite_read, run_a_naming_read
from mfgarchon.utils.numerical import FixedPointSolver, NewtonSolver
from mfgarchon.utils.numerical.volatility import diffusion_from_volatility
from mfgarchon.utils.pde_coefficients import fp_drift_coefficient, resolve_volatility_override

from . import base_hjb
from .base_hjb import BaseHJBSolver, InnerSolveFailure, _volatility_at_n

logger = get_logger(__name__)

# HJB-FDM's tensor path is a constant-coefficient weighted Laplacian with axis weights sigma_ii^2/2:
# exact for a constant diagonal Sigma and for nothing else. A problem that declares a tensor is
# refused otherwise, by name, rather than solved at the wrong diffusion (#2378 phase 4).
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

# Type alias for HJB advection schemes (gradient form only - HJB is not a conservation law)
HJBAdvectionScheme = Literal["gradient_centered", "gradient_upwind"]


def is_diagonal_tensor(Sigma: NDArray, rtol: float = 1e-10) -> bool:
    """
    Check if tensor is diagonal (off-diagonal elements near zero).

    Args:
        Sigma: Tensor array, either (d, d) or (*shape, d, d)
        rtol: Relative tolerance for off-diagonal elements

    Returns:
        True if diagonal, False otherwise
    """
    # Handle both single tensor and spatially-varying tensors
    if Sigma.ndim == 2:
        # Single (d, d) tensor
        d = Sigma.shape[0]
        off_diag_sum = np.sum(np.abs(Sigma)) - np.sum(np.abs(np.diag(Sigma)))
        diag_sum = np.sum(np.abs(np.diag(Sigma)))
        return off_diag_sum < rtol * diag_sum if diag_sum > 0 else off_diag_sum < rtol
    else:
        # Spatially-varying (*shape, d, d)
        d = Sigma.shape[-1]
        diag_mask = np.eye(d, dtype=bool)
        off_diag_elements = Sigma[..., ~diag_mask]
        diag_elements = Sigma[..., diag_mask]
        off_diag_norm = np.linalg.norm(off_diag_elements)
        diag_norm = np.linalg.norm(diag_elements)
        return off_diag_norm < rtol * diag_norm if diag_norm > 0 else off_diag_norm < rtol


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
    """Refuse an ``H`` for which the upwind momentum is not a monotone, consistent numerical Hamiltonian (#2311).

    Both presets of `upwind_momentum` (#2313) evaluate ``H`` at a magnitude built from the one-sided differences, which
    is consistent and monotone exactly when ``H`` is even in each momentum component and nondecreasing in its
    magnitude. Outside that -- a ``DualHamiltonian`` whose Lagrangian is minimised away from 0 or bounded
    asymmetrically, a ``CongestionHamiltonian`` with ``c(m) < 0`` -- the solve completes to a finite, wrong answer with
    no warning.

    A probe, not a proof: ``H`` is evaluated at two grid points, the densities in
    ``_UPWIND_PROBE_DENSITIES`` and the momenta in ``_UPWIND_PROBE_MAGNITUDES`` along each axis with the
    other components at 0 and 1, and a violation at any of those raises. An ``H`` that violates the
    hypothesis only elsewhere is not caught. The tolerance scales with the variation of ``H`` along
    the probed line plus 64 ulps of ``H(0)``, not with ``|H|``: an additive constant hides only a
    violation smaller than that rounding allowance. A problem with no class-based Hamiltonian
    (``hamiltonian_class is None``) has nothing to probe.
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
                        h_pos = float(np.asarray(H(x=point_tuple(x), m=m, p=p_pos, t=0.0)).ravel()[0])
                        h_neg = float(np.asarray(H(x=point_tuple(x), m=m, p=p_neg, t=0.0)).ravel()[0])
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
    Finite Difference Method solver for HJB equation (all dimensions).

    Automatically handles 1D, 2D, 3D, and higher-dimensional problems:
        - 1D: Uses optimized Newton solver from base_hjb
        - nD: Uses centralized FixedPointSolver or NewtonSolver

    Recommended: d ≤ 3 due to O(N^d) complexity

    Geometry:
        A `CartesianGrid` with uniform spacing (`TensorProductGrid`); any other is refused at construction.

    Example:
        >>> from mfgarchon import MFGProblem
        >>> from mfgarchon.geometry import TensorProductGrid
        >>>
        >>> grid = TensorProductGrid(bounds=[(0,1), (0,1)], Nx=[50, 50])
        >>> problem = MFGProblem(geometry=grid, ...)
        >>> solver = HJBFDMSolver(problem, advection_scheme="gradient_upwind")
        >>> U_solution = solver.solve_hjb_system(M_density, U_final)

    """

    # Scheme family trait for duality validation (Issue #580)
    from mfgarchon.alg.base_solver import SchemeFamily

    _scheme_family = SchemeFamily.FDM

    # Issue #1071: this backend threads the multi-population cross-density trajectory
    # (cross_density) into the HJB solve. MultiPopulationIterator checks this flag and
    # fails loud for K>1 on backends that lack it rather than silently decoupling the HJB.
    _honors_multipop_cross_density = True

    # BoundaryCapable protocol (Issue #1456): FDM assembles Dirichlet / Neumann / no-flux
    # boundary rows; Robin / Reflecting / Extrapolation are not handled and fail loud. A periodic axis is the geometry's, not a BC type (#3125).
    _SUPPORTED_BC_TYPES: frozenset = frozenset({BCType.DIRICHLET, BCType.NEUMANN, BCType.NO_FLUX})
    # The nD Newton can retry a step with value iteration, so it also takes "fallback" (#2644).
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
        Initialize FDM solver.

        Args:
            problem: MFG problem (1D or MFGProblem with spatial_bounds for nD)
            solver_type: 'fixed_point' or 'newton' (nD only, 1D always uses Newton); any other value is refused
            advection_scheme: Discretization scheme for advection term:
                - 'gradient_upwind': monotone upwind numerical Hamiltonian (default, first-order)
                - 'gradient_centered': Central differences (second-order, may oscillate)
                For MFG coupling, use 'gradient_upwind' with FP 'divergence_upwind'.
            numerical_hamiltonian: Which monotone numerical Hamiltonian 'gradient_upwind' evaluates (#2313):
                - 'engquist_osher' (default): H at sqrt(a+^2 + b-^2) per axis. On the interior its linearisation is
                  the transpose of the FDM FP 'divergence_upwind' operator, local maxima included; the wall rows are
                  not, because `build_linearized_operator` zeroes them. C^1 wherever H is.
                - 'rouy_tourin': H at max(a+, -b-) per axis, the min/max form. Not C^1 where the branches tie, so
                  its Jacobian there is a Clarke element.
                The two differ only at a discrete local maximum along an axis.
            relaxation: Under-relaxation factor ω ∈ (0,1] for fixed-point iteration.
            max_newton_iterations: Max iterations per timestep
            newton_tolerance: The inner stop's relative tolerance, rtol in `base_hjb.hjb_step_threshold` (#1885):
                a step stops once its residual's L2 under the problem's measure is at most rtol times U's
                oscillation, over T, plus the arithmetic's floor. Default 1e-6.
            constraint: Variational inequality constraint (Issue #591):
                - ObstacleConstraint: u ≥ ψ or u ≤ ψ (capacity limits, running cost floor)
                - BilateralConstraint: ψ_lower ≤ u ≤ ψ_upper (bounded controls)
                - None: No constraints (default)
                Applied after each timestep solve via projection P_K(u), in 1-D and in nD alike, so
                the constraint propagates backward through the sweep (Issue #2036). The terminal
                condition is the caller's data and must already lie in K: one that does not is
                refused, not projected.
            on_inner_failure: What a time step whose nonlinear solve stops without a root does (#2644).
                - 'raise': Raise ConvergenceError (default, fail-fast).
                - 'record': Keep the iterate, record the step in `inner_solve_failures()`, and warn. A coupled
                  solve sets this for its sweeps and does not report convergence over a recorded step (#1878).
                - 'fallback': retry a failed nD Newton step with value iteration, and record if that fails too. On
                  the 1-D Newton and the nD fixed point, which have no fallback, it records as 'record' does.
            jacobian: The matrix of the Newton step, ``jacobian(t, u, m)`` read by the names it declares, in place of the
                one the solver assembles from the Hamiltonian's ``dp``. None (default) assembles it.
                - It returns the derivative in u of the step's equations,
                  ``F(u) = (u - u_next) / dt - D Lap u + H(t, x, grad u, m) - S`` as the solver discretizes them, the time
                  term's ``I / dt`` included: a real (N, N) matrix, scipy.sparse or ndarray, one row per equation and one
                  column per node, in C order.
                - ``u`` is Newton's iterate and ``m`` the density the step reads, copies on the grid's shape. ``t`` is the
                  time of the level the step solves for.
                - The row of a Dirichlet node is the solver's own, and what the callable puts there is not read.
                - It steers the iteration and does not enter the stop, which reads F: a wrong matrix costs steps, or
                  the step fails. Where F has one root, as for a monotone scheme, the answer is the default's to the
                  tolerance; 'gradient_centered' is not monotone in general.
                - The time steps of this solver read it, and nothing else does: `build_linearized_operator`, which the
                  strict-adjoint Fokker-Planck reads, and `NewtonMFGSolver`, whose own Jacobian differentiates whole
                  sweeps, do not.
                - It is called with ``(t, u, m)`` and nothing else. The ``volatility=`` and ``cross_density=`` of
                  `solve_hjb_system` do not reach it, and ``m`` is this population's density alone: under either,
                  the terms they change are the caller's to write into the matrix.
                - With solver_type='fixed_point' it is refused in every dimension: in nD that iteration solves no
                  linear system, and 1D takes Newton whatever solver_type says.
            backend: 'numpy' or None, which are the same. The solver computes on NumPy and refuses any other (#2844).
        """
        import warnings

        super().__init__(problem)
        grid = require_uniform_grid(problem.geometry, "HJBFDMSolver")

        # The solver computes on NumPy (#2844). "torch" and "jax" are refused before a backend is made, so neither package
        # has to be installed; `create_backend` owns the other names.
        from mfgarchon.backends import NumPyBackend, create_backend

        if backend in ("torch", "jax") or not isinstance(create_backend(backend or "numpy"), NumPyBackend):
            raise NotImplementedError(
                f"HJBFDMSolver computes on NumPy and cannot use backend={backend!r}. Leave `backend` out, or pass "
                "backend='numpy' (#2844)."
            )

        # Validate and store advection scheme
        valid_schemes = {"gradient_centered", "gradient_upwind"}
        if advection_scheme not in valid_schemes:
            raise ValueError(f"Invalid advection_scheme: '{advection_scheme}'. Valid options: {sorted(valid_schemes)}")
        self.advection_scheme = advection_scheme
        self.use_upwind = advection_scheme == "gradient_upwind"
        # The names come from the owner's Literal, not a second list of them (#2313).
        if numerical_hamiltonian not in get_args(NumericalHamiltonian):
            raise ValueError(
                f"Invalid numerical_hamiltonian: {numerical_hamiltonian!r}. Valid options: "
                f"{sorted(get_args(NumericalHamiltonian))} (#2313)."
            )
        self.numerical_hamiltonian: NumericalHamiltonian = numerical_hamiltonian

        # Set defaults (use None check to avoid treating 0 as falsy)
        self.max_newton_iterations = base_hjb.checked_inner_budget(
            max_newton_iterations if max_newton_iterations is not None else base_hjb.DEFAULT_NEWTON_MAX_ITERATIONS,
            "max_newton_iterations",
            "HJBFDMSolver",
        )
        self.newton_tolerance = base_hjb.checked_inner_tolerance(newton_tolerance, "newton_tolerance", "HJBFDMSolver")
        self.solver_type = solver_type
        self.relaxation = relaxation
        self.constraint = constraint  # Variational inequality constraint (Issue #591)
        # Issue #669, #2644: what an inner solve that stops without a root does.
        self.on_inner_failure = "raise" if on_inner_failure is None else on_inner_failure

        # Validate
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

        # Backward compatibility: Store Newton config
        self._newton_config = {
            "max_iterations": self.max_newton_iterations,
            "tolerance": self.newton_tolerance,
        }

        # Detect dimension (inherited from BaseNumericalSolver, Issue #633)
        self.dimension = self._detect_dimension()
        # Backward compatibility: 1D uses "FDM", nD uses "FDM-{d}D-{solver_type}"
        if self.dimension == 1:
            self.hjb_method_name = "FDM"
        else:
            self.hjb_method_name = f"FDM-{self.dimension}D-{solver_type}"

        if self.use_upwind:
            _refuse_a_hamiltonian_the_upwind_momentum_cannot_serve(problem, self.dimension, self.numerical_hamiltonian)

        # For nD, extract grid info and create nonlinear solver
        if self.dimension > 1:
            self.grid = grid  # Geometry IS the grid
            self.shape = tuple(self.grid.get_grid_shape())
            self.spacing = self.grid.get_grid_spacing()
            self.N_total = int(np.prod(self.shape))
            self.dt = problem.dt
            # The measure every norm of the inner solve reads, and its bound (#1885)
            self.measure: SpatialMeasure = problem.spatial_measure()

            if self.dimension > 3:
                warnings.warn(
                    f"FDM solver in {self.dimension}D requires {self.N_total:,} grid points. "
                    f"Consider GFDM or sparse methods for d>3.",
                    UserWarning,
                    stacklevel=2,
                )

            # Create nonlinear solver. Each solve is handed its step's bound (#1885). The fixed point is built per step,
            # by `_fixed_point_solver`, since its norm reads that step's Dirichlet rows.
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

        # Initialize warning flags (Issue #545 - NO hasattr pattern)
        self._bc_warning_emitted: bool = False

        # Cached Laplacian operator for nD diffusion (Issue #787)
        self._laplacian_op: object | None = None

        # Issue #1456: fail loud now if the (geometry/problem) BC requests a type FDM cannot honor
        # (Robin / Reflecting / Extrapolation), instead of silently assembling a default wall. None
        # (BC resolved later) is a no-op; HJB-FDM re-reads get_boundary_conditions() per solve.
        self._validate_bc_support(self.get_boundary_conditions())

    # _detect_dimension() inherited from BaseNumericalSolver (Issue #633)

    def _get_laplacian_op(self):
        """Get (or create) cached Laplacian operator for diffusion term."""
        if self._laplacian_op is None:
            bc = self.get_boundary_conditions()
            self._laplacian_op = laplacian_operator(self.problem.geometry, bc=bc)
        return self._laplacian_op

    def _log_cfl_diagnostic(self, volatility: Any = None) -> None:
        """Log CFL diagnostic for accuracy/convergence guidance (Issue #882, #1052).

        Issue #1052: log once at INFO per solver instance, subsequent calls at
        DEBUG. The CFL parameters don't change between Picard iterations, so
        emitting INFO every iter spammed user output and caused researchers to
        blanket-suppress warnings — masking unrelated DeprecationWarnings.
        """
        try:
            dt = self.problem.dt
            dx = self.problem.geometry.get_grid_spacing()[0]
            volatility = volatility if volatility is not None else self.problem.volatility
            if not isinstance(volatility, (int, float)):
                return  # a per-point or callable volatility has no single diffusive CFL number
            sigma = float(volatility)
            # Issue #1426/S0-14: diffusive CFL uses the PDE coefficient D = sigma^2/2 (not sigma^2),
            # matching the actual diffusion term -(sigma^2/2) Delta u. Diagnostic log only.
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
            pass  # Not enough info to compute CFL — skip silently

    def solve_hjb_system(
        self,
        M_density: NDArray | None = None,
        U_terminal: NDArray | None = None,
        U_coupling_prev: NDArray | None = None,
        volatility: float | NDArray | None = None,
        progress_callback: Callable[[int], None] | None = None,  # Issue #640
        show_progress: bool | None = None,  # Issue #934
        # MMS verification support
        source_term: Callable | None = None,
        volatility_kind: str | None = None,
        *,
        cross_density=None,  # Issue #1071: stacked (Nt+1, K*Nx) cross-density trajectory (lock-faithful)
    ) -> NDArray:
        """
        Solve HJB system backward in time.

        Automatically routes to 1D or nD solver based on dimension.

        Args:
            M_density: Density field from FP solver
            U_terminal: Terminal condition u(T,x)
            U_coupling_prev: Previous coupling iteration estimate
            volatility: Volatility override (None uses problem.volatility, with its kind)
            volatility_kind: 'field' or 'tensor' for an array override (#2378 part 2a)
        """
        # The solution's row handed at the door, its terminal value or its initial density, is read before any work and
        # refused here if it is not finite; every other array is judged by the step that reads it (#2975).
        refuse_a_non_finite_read(
            f"{type(self).__name__}.solve_hjb_system",
            "its door",
            {"U_terminal": U_terminal},
        )
        # Validate required parameters
        if M_density is None:
            raise ValueError("M_density is required")
        if U_terminal is None:
            raise ValueError("U_terminal is required")
        if U_coupling_prev is None:
            raise ValueError("U_coupling_prev is required")
        self._begin_inner_solve_record()
        # The accessor refuses a BC this solver cannot honour (#1699). Read it here, before any work;
        # the nD Newton handler also preserves this NotImplementedError rather than treating it as a
        # convergence failure (#2477).
        self.get_boundary_conditions()
        # Issue #2036: every computed step is projected onto the constraint set, but the terminal slice is the
        # caller's data and is returned as given, so it must already lie in the set. One that does not is refused,
        # rather than returned infeasible (the nD path before #2036) or silently projected (the 1-D path).
        if self.constraint is not None:
            # A non-finite U_terminal is refused at the door above (#2975), so whether it lies in the set can be checked.
            u_terminal = np.asarray(U_terminal, dtype=float)
            violation = float(np.max(np.abs(np.asarray(self.constraint.project(u_terminal), dtype=float) - u_terminal)))
            if violation > 1e-12 * max(1.0, float(np.max(np.abs(u_terminal)))):
                raise ValueError(
                    f"U_terminal lies outside the constraint set of {type(self.constraint).__name__}: projecting it "
                    f"moves it by up to {violation:.3e}. The terminal condition is returned as given, so it must "
                    f"satisfy the constraint; pass constraint.project(U_terminal) if that is the terminal condition "
                    f"you mean (Issue #2036)."
                )
        # Issue #1071: the multi-population cross-density trajectory is consumed only by the batch
        # Hamiltonian path (compute_hjb_residual); the nD path's per-timestep
        # evaluation is not yet validated for it, so restrict to 1D.
        if cross_density is not None and self.dimension != 1:
            raise NotImplementedError(
                "Multi-population cross-density coupling (Issue #1071) is currently validated "
                f"only for the 1D FDM path; got dimension={self.dimension}. Run multi-population "
                "MFG in 1D, or extend and validate the nD batch Hamiltonian path first."
            )
        # CFL diagnostic (Issue #882): implicit scheme is unconditionally stable,
        # but large CFL numbers indicate potential accuracy/convergence issues
        self._log_cfl_diagnostic(volatility)

        if self.dimension == 1:
            # Extract BC from geometry for Issue #542 fix
            # Issue #527: Use centralized get_boundary_conditions() from BaseMFGSolver
            bc = self.get_boundary_conditions()

            # Extract domain bounds from geometry
            domain_bounds = None
            try:
                bounds = self.problem.geometry.get_bounds()
                # Convert to (1, 2) array for 1D
                domain_bounds = np.array([[bounds[0][0], bounds[1][0]]])
            except AttributeError:
                pass

            # Debug: Log BC being passed (Issue #542 investigation)
            # Changed from logger.info to logger.debug to reduce verbosity (Issue #623)
            from contextlib import suppress

            logger.debug(f"[DEBUG Issue #542] BC passed to solve_hjb_system_backward: {bc}")
            # Log segment count if BC has segments attribute (Issue #545: use contextlib.suppress)
            if bc is not None:
                with suppress(AttributeError):
                    logger.debug(f"[DEBUG Issue #542] BC has {len(bc.segments)} segments")

            # Use optimized 1D solver with BC-aware computation (Issue #542 fix)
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
                cross_density=cross_density,  # Issue #1071
                failures=self._inner_solve_failures,
                on_failure="record"
                if self.on_inner_failure == "fallback"
                else self.on_inner_failure,  # 1-D has no fallback
                constraint=self.constraint,
                jacobian=self._jacobian,
            )

            return U_solution
        else:
            # Use nD solver with centralized nonlinear solver
            return self._solve_hjb_nd(
                M_density,
                U_terminal,
                U_coupling_prev,
                volatility,
                volatility_kind=volatility_kind,
                progress_callback=progress_callback,
                source_term=source_term,
                show_progress=show_progress,
            )

    def _solve_hjb_nd(
        self,
        M_density: NDArray,
        U_final: NDArray,
        U_prev: NDArray,
        volatility: float | NDArray | Callable | None = None,
        volatility_kind: str | None = None,
        progress_callback: Callable[[int], None] | None = None,  # Issue #640
        source_term: Callable | None = None,  # MMS verification
        show_progress: bool | None = None,  # Issue #934
    ) -> NDArray:
        """Solve nD HJB using centralized nonlinear solvers with variable diffusion.

        The volatility is read by its declared kind (#2378 part 2a): a scalar, a field or a per-point
        callable goes through CoefficientField; a tensor is admitted only as a constant diagonal
        (d, d) Sigma, the one case the axis-weighted Laplacian is exact for.
        """
        # Validate shapes
        # n_time_points = problem.Nt + 1 (number of time knots including t=0 and t=T)
        # problem.Nt = number of time intervals
        n_time_points = self.problem.Nt + 1
        expected_shape = (n_time_points, *self.shape)
        if M_density.shape != expected_shape:
            raise ValueError(f"M_density shape {M_density.shape} != {expected_shape}")
        if U_final.shape != self.shape:
            raise ValueError(f"U_final shape {U_final.shape} != {self.shape}")

        # One dispatch for an override and for the problem's own volatility, on the declared kind
        # (#2378 part 2a) -- never on the shape, since a (d, d) field on a d x d grid and a (d, d)
        # tensor have the same one.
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

        # Allocate solution array with shape (n_time_points, *spatial)
        U_solution = np.zeros(expected_shape, dtype=np.float64)
        # Set terminal condition at t=T (last time index)
        U_solution[n_time_points - 1] = U_final.copy()

        if n_time_points <= 1:
            return U_solution

        # Issue #640: Use progress_callback if provided, else show own progress bar
        use_external_progress = progress_callback is not None

        from mfgarchon.utils.progress import create_progress_bar, should_show_progress

        timestep_iter = create_progress_bar(
            range(n_time_points - 2, -1, -1),
            verbose=should_show_progress(show_progress) and not use_external_progress,
            desc=f"HJB {self.dimension}D-FDM ({self.solver_type})",
        )

        # Backward time loop
        for n in timestep_iter:
            U_next = U_solution[n + 1]
            # Issue #1423: couple U^n to the density at the SAME time level, M[n] — the HJB and FP
            # are coupled at the same physical time t_n (H(x, ∇u, m(t_n))). The 1D path was fixed
            # to M[n] ("BUG #7 FIX" in base_hjb.solve_hjb_system_backward); this propagates that to
            # the nD path, which previously used M[n+1] (a silent O(dt) cross-path off-by-one).
            M_n = M_density[n]
            U_guess = U_prev[n]

            d = self.dimension
            volatility_tensor_at_n = None
            volatility_at_n = None

            if is_tensor:
                volatility_tensor_at_n = np.asarray(volatility)  # a constant diagonal (d, d) Sigma, checked above
            else:
                # A scalar, a field, or a callable read per point (CoefficientField handles all three)
                diffusion = self.problem.get_diffusion_coefficient_field(
                    override=volatility, field_name="volatility", dimension=d
                )
                volatility_at_n = diffusion.evaluate_at(
                    timestep_idx=n, grid=self.grid.coordinates, density=M_n, dt=self.problem.dt
                )

            # Compute current time for time-dependent BCs
            t_current = n * self.dt

            # Evaluate source term at current timestep (if provided)
            if source_term is not None:
                x_grid = self.problem.geometry.get_spatial_grid()  # (N, d)
                source_at_n = evaluate_solver_source(
                    source_term, t=t_current, x=x_grid, dimension=self.problem.dimension
                ).reshape(self.shape)
            else:
                source_at_n = None

            # Solve nonlinear system using centralized solver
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

            # Issue #640: Update external progress if callback provided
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
        source_callable: Callable | None = None,  # #2975: what source_term was evaluated from, to name a part
        t_idx: int = -1,
    ) -> NDArray:
        """
        Solve single HJB timestep using centralized nonlinear solver.

        HJB equation: -∂u/∂t + H(∇u, m) - (σ²/2) Δu = 0

        For fixed-point: Solves u = G(u) where G(u) = u_next - dt·(H - (σ²/2)Δu)
        For Newton: Solves F(u) = 0 where F(u) = (u - u_next)/dt + H - (σ²/2)Δu

        Args:
            U_next: Value function at next timestep
            M_next: Density at next timestep
            U_guess: Initial guess for current timestep
            volatility_at_n: Scalar volatility coefficient (sigma) at current timestep (None, float, or array)
            volatility_tensor_at_n: The volatility tensor Sigma at the current timestep, a constant diagonal
                (d, d) (None when the volatility is not a tensor); D = Sigma_ii^2/2 per axis.
            time: Current time for time-dependent BC values
            constraint: Variational inequality constraint (Issue #591)
                - ObstacleConstraint: u ≥ ψ or u ≤ ψ
                - BilateralConstraint: ψ_lower ≤ u ≤ ψ_upper
                - None: No constraints
        """
        # A Dirichlet node's equation is u - g = 0 in every map below, so the solve's root holds the condition
        # and nothing is written afterwards (#2537, #2474; 1-D: #2515). A Neumann wall keeps its PDE row, whose
        # node-centred ghost already imposes du/dn = g.
        bc = self.get_boundary_conditions()
        # The rows read the same owner as the ghosts, with the same geometry, so a placement the owner
        # refuses is refused here before the solve, and one it accepts gives the ghosts' faces (#2512 row B1).
        wall, g_wall = dirichlet_wall_rows(bc, self.shape, time, self.problem.geometry)

        def name_a_non_finite_read_at_the_start() -> None:
            # A value the step read at its start state -- the iterate it starts from (the previous Picard pass's U at
            # t_n), with U at t_{n+1}, the data and the density -- that is non-finite makes the step fail; it is named
            # here, at the decision it enters, by the 1-D residual's naming, each term re-read as it is assembled. A
            # non-finite value only at a state the solver's own iterates or trials reach is not named: the failure goes
            # to the owner's policy, as before (#2975).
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

            # The step's own evaluation at its start state, run again: Newton's handler below takes a ValueError or
            # RuntimeError from it as a failed step, so the same error here decides nothing, and the step's own failure
            # stands, to the owner's policy (#2644). A refusal of a callable is neither, and leaves the step (#3052).
            # Each read only the naming makes runs through the same owner, in `_refuse_a_non_finite_hjb_term` (#2981's
            # reviews 3 and 4).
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
            )

        used_fallback = False
        level = 0.0
        threshold: float | None = None
        if self.solver_type == "fixed_point":
            # Define fixed-point map G: u → u
            # HJB uses H which includes viscosity term (σ²/2)|∇u|²
            # Fixed-point iteration: u_n = u_{n+1} - dt·(H(∇u_n, m) - S)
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

        else:  # newton
            # Define residual F: u → residual
            # F(u) = (u - u_next)/dt + H(∇u, m) - S = 0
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

            # Issue #669: Newton-to-Value-Iteration adaptive fallback
            newton_failed = False
            newton_error: Exception | None = None
            # Evaluated inside the handlers below, so an error F raises at U^{n+1} is taken as Newton's (#1885)
            try:
                residual_at_U_next = F(U_next)
                level = base_hjb.level_of_a_step(F, U_next, a_row_reads_u_itself(bc, wall), self.dt)
                U_next, U_guess = U_next - level, U_guess - level
                threshold = self._step_threshold(U_next, residual_at_U_next, wall)
                U_solution, info = self.nonlinear_solver.solve(F, U_guess, jacobian=jacobian, tolerance=threshold)
                newton_failed = not info.converged
            except NotImplementedError:
                # Unsupported residual operations are a capability refusal, not a
                # Newton convergence failure eligible for fallback (Issue #2477).
                raise
            except ConvergenceError:
                # An inner solve that already went through the owner: its answer stands. A ConvergenceError is a
                # RuntimeError, so the clause below would turn it into a fallback, or into a second error (#2644).
                raise
            except NonFiniteReadError:
                # A value read inside the residual is non-finite, refused by name where it is read (a boundary value,
                # a coefficient field): an input's fault, not a failed Newton solve, so neither a fallback nor a
                # ConvergenceError (#2975).
                raise
            except (np.linalg.LinAlgError, ValueError, RuntimeError) as e:
                newton_failed = True
                newton_error = e
                from mfgarchon.utils.numerical import SolverInfo

                info = SolverInfo(converged=False, iterations=0, residual=float("inf"), residual_history=[])

            if newton_failed:
                name_a_non_finite_read_at_the_start()
                if self.on_inner_failure == "fallback":
                    # Define fixed-point map G for fallback (same computation as FP path)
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
                    # Newton raised, so there is no iterate to keep under "record": the solve is refused (#2644).
                    raise ConvergenceError(
                        "newton", info.iterations, info.residual, f"Newton solver failed: {newton_error}"
                    ) from newton_error

        # A step that is not a root goes to the owner: Newton's own, value iteration's, or the fallback's (#2644).
        if not info.converged:
            # The fixed point measures the step before it moves: the residual at the iterate the last step started
            # from, not at the one returned (#2644 review 1, S3).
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

        # Apply variational inequality constraint via projection (Issue #591)
        if constraint is not None:
            U_solution = constraint.project(U_solution)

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
        bad = np.flatnonzero(~np.isfinite(H_p).all(axis=1) & np.isfinite(p).all(axis=1) & ~np.ravel(wall))
        if bad.size and np.all(np.isfinite(residual(U))):
            refuse_a_non_finite_read(
                "HJBFDMSolver's Newton step",
                f"t={time:g}, p={p[bad[0]].tolist()}, the first of {bad.size} node(s). Return its value at that p, "
                f"or, where dp is a HamiltonianBase subclass's own, leave it out and the library differences H",
                {"the Hamiltonian's dp": H_p[bad[0]]},
            )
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
        """The step's bound, from F_n at U^{n+1} and the rows its Dirichlet walls do not replace (#1885)."""
        return base_hjb.hjb_step_threshold(
            self.newton_tolerance, self.measure, U_next, residual_at_U_next, ~wall, self.problem
        )

    def _fixed_point_residual(self, step: NDArray, wall: NDArray) -> NDArray:
        """F_n(u) from the fixed point's step ``G(u) - u`` (#1885). G returns U^{n+1} - dt (H - S) on the PDE rows and g
        on the Dirichlet rows, so the step is -dt F_n(u) on the first and -(u - g) = -F_n(u) on the second."""
        return np.where(wall, -step, -step / self.dt)

    def _fixed_point_solver(self, max_iterations: int, wall: NDArray) -> FixedPointSolver:
        """A fixed-point solver for one step, whose norm is the measure's L2 of F_n read from ``G(u) - u``, the quantity
        Newton's stop reads, so both compare it with the step's bound (#1885)."""
        return FixedPointSolver(
            relaxation=self.relaxation,
            max_iterations=max_iterations,
            tolerance=None,
            norm_type="absolute",
            norm=lambda step: base_hjb.hjb_residual_norm(self._fixed_point_residual(step, wall), self.measure),
        )

    def _compute_gradients_nd(self, U: NDArray, *, time: float) -> dict[int, NDArray]:
        """Compute gradients on the grid.

        Uses `gradient_operator`, which handles:
        - Boundary conditions via ghost cells
        - Scheme selection (upwind vs central)
        - Multi-dimensional stencils

        Args:
            U: Value function at current timestep
            time: Current time for time-dependent BC values

        Returns:
            Dict mapping dimension index to gradient array for that dimension.
            Key 0 = ∂u/∂x₀, Key 1 = ∂u/∂x₁, etc.
            Also includes special key -1 for the function value U itself.

        Note:
            For time-dependent BCs, operators are created per-timestep with correct time.
            For time-independent BCs, cached operators from __init__() are reused.
        """
        # Store gradients by dimension index for efficient access
        gradients: dict[int, NDArray] = {-1: U}  # -1 = function value

        # Check if we need time-dependent operators
        # For now, always create operators with current time to ensure proper BC handling
        # Potential optimization: cache operators for time-independent BCs
        if self.use_upwind:
            # Issue #2313: the momentum of the selected numerical Hamiltonian, from its one owner.
            for d, (backward, forward) in self._one_sided_differences_nd(U, time=time).items():
                gradients[d] = upwind_momentum(backward, forward, self.numerical_hamiltonian)
            return gradients

        grad_ops = gradient_operator(self.problem.geometry, bc=self.get_boundary_conditions(), time=time)

        # Apply gradient operators in each direction
        for d in range(self.dimension):
            # Operator call syntax: grad_op(U) applies stencil with BC handling
            gradients[d] = grad_ops[d](U)

        return gradients

    def _one_sided_differences_nd(self, U: NDArray, *, time: float) -> dict[int, tuple[NDArray, NDArray]]:
        """``{d: (backward, forward)}`` differences along each axis, with the solver's BC ghost padding (#2313, #2530)."""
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
        """Evaluate Hamiltonian at all grid points with variable diffusion support.

        Uses vectorized batch HamiltonianBase evaluation (Issue #784).
        For scalar diffusion, includes the diffusion term -(sigma^2/2)*Laplacian(U)
        following the 1D pattern in ``compute_hjb_residual`` (Issue #787).

        Args:
            U: Value function at current timestep
            M: Density at current timestep
            gradients: Dictionary mapping dimension index to gradient arrays.
                       Key d = dU/dxd.
            volatility_at_n: Scalar volatility coefficient (sigma)
            volatility_tensor_at_n: The volatility tensor Sigma, diagonal only; D = Sigma_ii^2/2 per axis.
            time: Current time for time-dependent Hamiltonians (required)
        """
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
        Vectorized Hamiltonian evaluation across all grid points.

        Uses batch HamiltonianBase.__call__ for the convective part (Issue #784),
        then adds -(sigma^2/2)*Laplacian(U) for the diffusion term (Issue #787).

        For tensor diffusion, uses the existing diagonal approximation path.

        Args:
            U: Value function at current timestep
            M: Density at current timestep
            gradients: Dictionary mapping dimension index to gradient arrays.
                       Key d = dU/dxd.
            volatility_at_n: Scalar volatility coefficient (sigma)
            volatility_tensor_at_n: The volatility tensor Sigma, diagonal only; D = Sigma_ii^2/2 per axis.
            time: Current time for time-dependent Hamiltonians

        Returns:
            H_values: Hamiltonian evaluated at all grid points, shape self.shape
        """
        # Build x_grid: (N_total_points, dimension)
        coord_grids = np.meshgrid(*self.grid.coordinates, indexing="ij")
        x_grid = np.stack([g.ravel() for g in coord_grids], axis=-1)  # (N_total, d)

        # Build p_grid: (N_total_points, dimension)
        p_components = []
        for d in range(self.dimension):
            if d in gradients:
                p_components.append(gradients[d].ravel())
            else:
                p_components.append(np.zeros(x_grid.shape[0]))
        p_grid = np.stack(p_components, axis=-1)  # (N_total, d)

        # Flatten density
        m_grid = M.ravel()  # (N_total,)

        if volatility_tensor_at_n is not None:
            # Tensor diffusion mode -- batch H_class + anisotropic Laplacian (Issue #784). Only a
            # constant diagonal (d, d) Sigma reaches here (_solve_hjb_nd refuses the rest, #2378), so the
            # axis weights are its diagonal. The non-diagonal warning and the per-point averaging this
            # block used to carry served override tensors read by shape, which part 2a retired.
            sigma_diag = np.diag(volatility_tensor_at_n)  # (d,)

            # Convective Hamiltonian via H_class (same pattern as scalar path)
            H_class = self.problem.hamiltonian_class
            H_convective = eval_H_batch(H_class, x_grid, m_grid, p_grid, time)

            # Anisotropic diffusion: -(1/2) * sum_d sigma_d^2 * d^2u/dx_d^2
            from mfgarchon.operators.stencils.finite_difference import weighted_laplacian_with_bc

            bc = self.get_boundary_conditions()
            spacings = list(self.problem.geometry.get_grid_spacing())
            # Issue #1506: axis_weights are the diffusion diagonal D_d = sigma_d^2/2, NOT raw sigma_d --
            # weighted_laplacian applies axis_weights LINEARLY (w_d * d2u/dx_d^2). Route sigma_diag through
            # the SAME single-source converter the scalar path uses (diffusion_from_volatility -> sigma^2/2
            # elementwise); passing raw sigma_diag with a 0.5 factor silently solved 0.5*sigma instead of
            # 0.5*sigma^2, so a per-axis/tensor volatility array discretized the wrong HJB PDE.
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
            # Scalar diffusion mode — batch HamiltonianBase (Issue #784)
            # hamiltonian_class is guaranteed by MFGComponents (Issue #670)
            H_class = self.problem.hamiltonian_class
            H_convective = eval_H_batch(H_class, x_grid, m_grid, p_grid, time)

            # Diffusion term: -(sigma^2/2) * Laplacian(U) (Issue #787)
            # Follows the 1D pattern in base_hjb's compute_hjb_residual
            sigma = _volatility_at_n(self.problem, volatility_at_n)
            # The cached operator reads its BC at its own `time`: set it to this step's, or a time-dependent value is
            # read at the time the operator was built, t = 0, while the gradient reads the step's (#2543).
            laplacian = self._get_laplacian_op()
            laplacian.time = time
            lap_u = laplacian(U).ravel()
            # A per-point D comes on the grid's shape; the Laplacian is flat.
            D = np.ravel(diffusion_from_volatility(sigma, kind="field"))
            H_values_flat = H_convective - (D if D.size > 1 else D.item()) * lap_u

        return H_values_flat.reshape(self.shape)

    # =========================================================================
    # Strict Adjoint Mode (Issue #622)
    # =========================================================================

    def build_advection_matrix(
        self,
        U: NDArray,
        *,
        time: float | None = None,
    ) -> sparse.csr_matrix:
        """
        Build upwind advection matrix from value function gradient.

        This matrix encodes the drift velocity v = -c ∇U, with c the Hamiltonian's (`fp_drift_coefficient`, #2977),
        upwinded on the sign of v. It is a velocity-mode operator, and its transpose is NOT the FP solver's own
        operator: on ``test_adjoint_verify_runs_2338``'s ``_problem(n=40)`` (no-flux, Nt=8, T=0.4,
        sigma=0.05) under the default ``engquist_osher`` Hamiltonian, at the first strict-adjoint
        sweep's U and over the interior window, max|A^T - B| reaches 245 (45 at the first step) with
        B = ``FPFDMSolver.build_advection_operator(U)``, while ``build_linearized_operator``'s
        transpose gives 2.8e-14. That is why ``BlockIterator``'s ``adjoint_mode`` values that
        transposed this matrix ("transpose", "auto") were removed; the strict-adjoint path uses
        ``build_linearized_operator`` (#707, #2338).

        Mathematical Background:
            For MFG with Hamiltonian H = (coupling/2)|∇u|², the optimal control is:
                α* = -coupling_coefficient * ∇u

            The HJB advection term is: α* · ∇u = -coupling * ∇u · ∇u
            This is discretized with upwind differences for stability.

        Args:
            U: Value function at current timestep, shape (*spatial_shape)
            time: Current time for time-dependent BCs

        Returns:
            Sparse CSR matrix A_advection of shape (N_total, N_total) where
            N_total = prod(spatial_shape). The matrix encodes the advection
            operator using velocity-based linear upwind discretization.

        Note:
            The velocity is ``-coupling * p`` with ``p`` the momentum of the solver's
            ``numerical_hamiltonian`` (#2313), and that is the optimal control only where the
            momentum is a single one-sided difference. At a discrete local maximum
            ``engquist_osher`` takes ``sqrt((a+)^2 + (b-)^2)``, up to ``sqrt(2)`` times either
            difference, so this operator moves with the preset and its velocity is not
            ``alpha*`` there. The strict-adjoint path uses `build_linearized_operator`, which is
            the exact derivative; this one is the velocity-mode operator (#707, #2338).

        See Also:
            - Issue #622: Strict Achdou adjoint mode implementation
            - solve_hjb_step_with_matrix(): Uses externally provided matrix
            - build_linearized_operator(): the exact derivative, whose transpose the strict-adjoint FP step uses

        Raises:
            NotImplementedError: If the geometry has a periodic axis; no entry crosses the seam (#2911).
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
        """Build 1D upwind advection matrix.

        Uses velocity-based linear upwind discretization. Its transpose is not the FP solver's operator
        (see ``build_advection_matrix``).

        For velocity v = -coupling * ∂U/∂x at point i:
        - If v_i > 0 (flow to right): use backward difference (info from left)
          A[i,i] += v_i/dx, A[i,i-1] -= v_i/dx
        - If v_i < 0 (flow to left): use forward difference (info from right)
          A[i,i] -= v_i/dx, A[i,i+1] += v_i/dx

        """
        import scipy.sparse as sparse

        # Get grid info
        Nx = self.problem.geometry.get_grid_shape()[0]
        dx = self.problem.geometry.get_grid_spacing()[0]

        # Get coupling coefficient
        coupling_coefficient = fp_drift_coefficient(self.problem, context="HJBFDMSolver.build_advection_matrix")

        # Compute gradient ∂U/∂x using BC-aware computation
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

        # Compute velocity: v = -coupling * ∂U/∂x
        velocity = -coupling_coefficient * grad_U

        # Build sparse matrix using COO format
        row_indices = []
        col_indices = []
        data_values = []

        for i in range(Nx):
            v_i = velocity[i]

            if abs(v_i) < 1e-14:
                # Zero velocity - no advection contribution
                continue

            if v_i > 0:
                # Flow to right: backward difference (upwind from left)
                # (v * m)' ≈ v_i * (m_i - m_{i-1}) / dx
                # Matrix form: A[i,i] = v_i/dx, A[i,i-1] = -v_i/dx
                row_indices.append(i)
                col_indices.append(i)
                data_values.append(v_i / dx)

                if i > 0:
                    row_indices.append(i)
                    col_indices.append(i - 1)
                    data_values.append(-v_i / dx)
                # Boundary: for i=0, no left neighbor (no-flux BC handles this)
            else:
                # Flow to left: forward difference (upwind from right)
                # (v * m)' ≈ v_i * (m_{i+1} - m_i) / dx
                # Matrix form: A[i,i] = -v_i/dx, A[i,i+1] = v_i/dx
                row_indices.append(i)
                col_indices.append(i)
                data_values.append(-v_i / dx)

                if i < Nx - 1:
                    row_indices.append(i)
                    col_indices.append(i + 1)
                    data_values.append(v_i / dx)
                # Boundary: for i=Nx-1, no right neighbor (no-flux BC handles this)

        # Assemble sparse matrix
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
        """Build nD upwind advection matrix.

        Extends 1D logic to multiple dimensions using the same upwind principle
        applied independently in each direction.

        For each dimension d with velocity v_d = -coupling * ∂U/∂x_d:
        - Upwind from appropriate neighbor based on flow direction
        - Matrix entries are summed across all dimensions
        """
        import scipy.sparse as sparse

        # Get coupling coefficient
        coupling_coefficient = fp_drift_coefficient(self.problem, context="HJBFDMSolver.build_advection_matrix")

        gradients = self._compute_gradients_nd(U, time=time)

        # Compute velocity in each direction: v_d = -coupling * ∂U/∂x_d
        velocities = {}
        for d in range(self.dimension):
            velocities[d] = -coupling_coefficient * gradients[d]

        # Build sparse matrix using COO format
        row_indices = []
        col_indices = []
        data_values = []

        N_total = int(np.prod(self.shape))

        for flat_idx in range(N_total):
            multi_idx = self.grid.get_multi_index(flat_idx)

            # Process each dimension
            for d in range(self.dimension):
                dx_d = self.spacing[d]
                v_d = velocities[d][multi_idx]

                if abs(v_d) < 1e-14:
                    continue

                if v_d > 0:
                    # Flow in +x_d direction: backward difference
                    row_indices.append(flat_idx)
                    col_indices.append(flat_idx)
                    data_values.append(v_d / dx_d)

                    # Check if neighbor exists
                    if multi_idx[d] > 0:
                        neighbor_idx = list(multi_idx)
                        neighbor_idx[d] -= 1
                        neighbor_flat = np.ravel_multi_index(tuple(neighbor_idx), self.shape)
                        row_indices.append(flat_idx)
                        col_indices.append(neighbor_flat)
                        data_values.append(-v_d / dx_d)
                else:
                    # Flow in -x_d direction: forward difference
                    row_indices.append(flat_idx)
                    col_indices.append(flat_idx)
                    data_values.append(-v_d / dx_d)

                    # Check if neighbor exists
                    if multi_idx[d] < self.shape[d] - 1:
                        neighbor_idx = list(multi_idx)
                        neighbor_idx[d] += 1
                        neighbor_flat = np.ravel_multi_index(tuple(neighbor_idx), self.shape)
                        row_indices.append(flat_idx)
                        col_indices.append(neighbor_flat)
                        data_values.append(v_d / dx_d)

        # Assemble sparse matrix
        A = sparse.coo_matrix(
            (data_values, (row_indices, col_indices)),
            shape=(N_total, N_total),
        ).tocsr()

        return A

    # =========================================================================
    # True Adjoint Mode (Issue #707)
    # =========================================================================

    def build_linearized_operator(
        self,
        U: NDArray,
        M: NDArray,
        time: float = 0.0,
    ) -> sparse.csr_matrix:
        """
        Build the linearized HJB advection operator (Jacobian) for true adjoint coupling.

        Returns the Hamiltonian advection part of the HJB Jacobian:
            A_adv[i,j] = (dH/dp)_i * (dp_i/dU_j)

        where dH/dp comes from the Hamiltonian class and dp/dU from the
        numerical-Hamiltonian owner's derivatives (#2313), which weight both
        one-sided differences. The transpose A_adv^T is the correct FP
        advection operator (Achdou's structure-preserving discretization).

        This is mathematically different from build_advection_matrix() which uses
        velocity v = -coupling * grad(U). The Jacobian approach is correct for
        arbitrary Hamiltonians, not just quadratic H = (c/2)|p|^2.

        Args:
            U: Value function, shape (*spatial_shape)
            M: Density field, shape (*spatial_shape) -- used for H_p evaluation
            time: Current time for time-dependent problems

        Returns:
            Sparse CSR matrix A_adv of shape (N_total, N_total).
            Transpose A_adv.T gives the correct FP advection operator.

        See Also:
            - Issue #707: True Adjoint Mode
            - Issue #706 (adjoint discretization)
            - compute_hjb_jacobian() in base_hjb.py (1D Newton solver version)
        """
        # Issue #1564 / RFC #1574 Phase 0: the linearized operator hardcodes no-flux at every
        # boundary (both 1D and nD skip boundary rows as no-flux). HJBFDMSolver declares DIRICHLET
        # supported for the NORMAL FDM solve (which honors it via its own assembly), but
        # THIS operator -- consumed only by the strict-adjoint BlockIterator (jacobian_transpose,
        # #707) as A_FP = A_HJB^T -- does not. A declared Dirichlet outflow would be silently treated
        # as mass-conserving no-flux. Fail loud on any BC this operator does not honor rather than
        # advect with the wrong wall physics (mirrors the HJBGFDMSolver Howard gate). A periodic axis is the
        # geometry's declaration (#3125) and has no BC segment, so it is refused from the geometry: the operator
        # zeroes its boundary rows as a wall's.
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
        """Build 1D linearized HJB advection operator.

        Extracts the Hamiltonian advection part of the Jacobian:
            J_D[i] += dH_dp[i] * dp_i/dU_i    (diagonal)
            J_L[i] += dH_dp[i] * dp_i/dU_{i-1} (lower)
            J_U[i] += dH_dp[i] * dp_i/dU_{i+1} (upper)

        ``dp/dU`` comes from the numerical-Hamiltonian owner (#2313): both one-sided differences carry a weight, and
        under ``engquist_osher`` both are nonzero at a discrete local maximum. Boundary rows are zeroed (no-flux), so
        this operator is the FP's transpose on the interior only.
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

        # One padding pass, then the owner: the momentum the residual evaluates and its derivatives come from the same
        # two one-sided differences (#2313; the review of #2340 measured the second pad).
        backward, forward = base_hjb._one_sided_differences_1d(U_flat, dx, bc=bc, time=time)
        precomputed_grad = upwind_momentum(backward, forward, self.numerical_hamiltonian)

        # Evaluate dH/dp at all grid points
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
        ).ravel()  # the checked (Nx, 1), as (Nx,)

        # Stencil coefficients from the numerical-Hamiltonian owner (#2313): p_i depends on the backward difference
        # (U_i - U_{i-1})/dx with weight dp/da and on the forward difference (U_{i+1} - U_i)/dx with weight dp/db.
        # Engquist-Osher weights both at a local maximum; selecting one stencil by sign(p) linearised Rouy-Tourin only.
        inv_dx = 1.0 / dx
        d_backward, d_forward = upwind_momentum_derivatives(backward, forward, self.numerical_hamiltonian)

        J_D = dH_dp * (d_backward - d_forward) * inv_dx
        J_L = dH_dp * (-d_backward) * inv_dx
        J_U = dH_dp * d_forward * inv_dx

        # Zero out boundary rows (no-flux: boundary nodes have no advection)
        J_D[0] = J_D[-1] = 0.0
        J_L[0] = J_L[-1] = 0.0
        J_U[0] = J_U[-1] = 0.0

        # Assemble tridiagonal sparse matrix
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
        """Build nD linearized HJB advection operator.

        Generalizes the 1D approach: for each dimension d, computes
        dH/dp_d * dp_d/dU_j with dp_d/dU from the numerical-Hamiltonian owner's
        derivatives in that dimension (#2313), then sums over dimensions.
        """
        import scipy.sparse as sparse

        H_class = self.problem.hamiltonian_class
        if H_class is None:
            raise ValueError("build_linearized_operator requires a Hamiltonian class with dp() method.")

        N_total = int(np.prod(self.shape))
        M_flat = np.asarray(M).ravel()

        # One padding pass per axis: the momentum and its derivatives come from the same differences (#2313).
        one_sided = self._one_sided_differences_nd(U, time=time)
        gradients = {d: upwind_momentum(b, f, self.numerical_hamiltonian) for d, (b, f) in one_sided.items()}
        derivatives = {
            d: upwind_momentum_derivatives(b, f, self.numerical_hamiltonian) for d, (b, f) in one_sided.items()
        }

        # Stack gradients as (Nx, dim) for H_class.dp()
        x_grid = self.problem.geometry.get_spatial_grid()  # (N_total, dim)
        p_grid = np.column_stack([gradients[d].ravel() for d in range(self.dimension)])

        # Evaluate dH/dp: returns (N_total, dim) -- one component per dimension
        from mfgarchon.core.hamiltonian import checked_control

        dH_dp_all = checked_control(
            eval_dH_dp_batch(H_class, x_grid, M_flat, p_grid, time),
            p_grid,
            reader="HJBFDMSolver._build_linearized_operator_nd",
            source=H_class,
            m=M_flat,
            method="evaluate_dp",
        )

        # Build sparse matrix using COO format
        row_indices = []
        col_indices = []
        data_values = []

        for flat_idx in range(N_total):
            multi_idx = self.grid.get_multi_index(flat_idx)

            # Skip boundary points (no-flux)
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
