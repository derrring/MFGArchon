"""
Finite-difference solver for the HJB equation, in any dimension. Each time step is a nonlinear equation, which an inner
solver solves (`inner_solvers`).

References:
    - Evans (2010): Partial Differential Equations, Ch. 10
    - Achdou & Capuzzo-Dolcetta (2010): Mean field games: numerical methods
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from mfgarchon.alg.numerical.hjb_solvers.h_eval import eval_H_batch
from mfgarchon.core.hamiltonian import (
    QuadraticMFGHamiltonian,
    SeparableHamiltonian,
    _population_rows,
    _ships_convex_in_p,
    _why_not_as_it_ships,
)
from mfgarchon.geometry.boundary.applicator_fdm import a_row_reads_u_itself, dirichlet_wall_rows
from mfgarchon.geometry.boundary.conditions import wrapped_axes
from mfgarchon.geometry.boundary.types import BCType
from mfgarchon.geometry.protocols.topology import periodic_axes
from mfgarchon.operators.differential.constructors import gradient_operator, laplacian_operator, require_uniform_grid
from mfgarchon.operators.stencils.finite_difference import DEFAULT_NUMERICAL_HAMILTONIAN
from mfgarchon.types.callable_protocols import evaluate_solver_source
from mfgarchon.types.held import as_handed
from mfgarchon.utils.exceptions import ConvergenceError  # exported from hjb_solvers too
from mfgarchon.utils.mfg_logging import get_logger
from mfgarchon.utils.non_finite_read import NonFiniteReadError, refuse_a_non_finite_read, run_a_naming_read
from mfgarchon.utils.numerical.linear_solve import real_array
from mfgarchon.utils.numerical.volatility import diffusion_from_volatility, is_diagonal_tensor
from mfgarchon.utils.pde_coefficients import resolve_volatility_override

from . import base_hjb
from .base_hjb import BaseHJBSolver, _volatility_at_n, density_the_hjb_step_reads
from .inner_solvers import HJBStep, checked_inner_solver, inner_solver_name
from .numerical_hamiltonians import (
    PROBE_DENSITIES,
    HamiltonianAtNodes,
    checked_numerical_hamiltonian,
    the_centered_one,
)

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
    "without removing it."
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

    from .numerical_hamiltonians import NumericalHamiltonianForm


#: Momentum magnitudes the upwind-hypothesis probe evaluates H at, per axis, with both signs.
_UPWIND_PROBE_MAGNITUDES = (0.0, 0.25, 1.0, 4.0)


def _refuse_a_hamiltonian_the_upwind_momentum_cannot_serve(
    problem: MFGProblem, dimension: int, numerical_hamiltonian: str
) -> None:
    """Refuse an ``H`` for which the upwind momentum does not give a monotone numerical Hamiltonian.

    Both presets of `upwind_momentum` evaluate ``H`` at a magnitude built from the one-sided differences, with a
    sign. That is consistent for any ``H``, and monotone only where ``H`` is even in each momentum component and
    nondecreasing in its magnitude. Outside that the solve completes to a finite, wrong answer with no warning: a
    ``DualHamiltonian`` whose Lagrangian is minimised away from 0 or bounded asymmetrically, a
    ``CongestionHamiltonian`` with ``c(m) < 0``.

    A probe, not a proof: ``H`` is evaluated at two grid points, the densities in ``PROBE_DENSITIES`` and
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
        for m in PROBE_DENSITIES:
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
                            f"it cannot solve a DualHamiltonian in d >= 2 either (#2315). numerical_hamiltonian= takes "
                            f"one of your own that is monotone for this H, such as Lax-Friedrichs' (#2316)."
                        )


class HJBFDMSolver(BaseHJBSolver):
    """
    Finite-difference solver for the HJB equation, implicit in time.

    ``inner_solver`` solves the nonlinear equation of each step. A grid of more than three dimensions is warned about,
    since its number of nodes grows as N^d.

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

    def __init__(
        self,
        problem: MFGProblem,
        inner_solver: str | Callable[[HJBStep], NDArray] = "newton",
        advection_scheme: HJBAdvectionScheme = "gradient_upwind",
        numerical_hamiltonian: str | NumericalHamiltonianForm | None = None,
        *,
        newton_tolerance: float | None = None,
        constraint: ConstraintProtocol | None = None,
        on_inner_failure: str | None = None,
        backend: str | None = None,
    ):
        """
        Args:
            problem: The MFG problem, on a uniform grid
            inner_solver: What solves the nonlinear equation of each time step: a callable ``inner_solver(step) -> u``,
                which reads an `HJBStep` and returns its last iterate, or the name of one of the library's at its defaults:
                - 'newton' (default): `InnerNewton`, which takes the matrix and the linear solve of a caller too
                - 'policy_iteration': `InnerPolicyIteration`, on the upwind scheme
                - 'fixed_point': `InnerFixedPoint`
                The library judges the iterate that comes back by ``newton_tolerance``.
            advection_scheme: How the gradient in H is differenced:
                - 'gradient_upwind' (default): by ``numerical_hamiltonian``, first order. In a coupled solve its pair is
                  FP-FDM's 'divergence_upwind'.
                - 'gradient_centered': central differences, second order. Experimental: not monotone in general, so the
                  solution may oscillate.
            numerical_hamiltonian: What 'gradient_upwind' evaluates for H(grad u), from the backward differences a and
                the forward differences b. With 'gradient_centered' none is taken.
                - 'engquist_osher', which None is: H at sqrt(a+^2 + b-^2) per axis. For a quadratic control cost its
                  linearisation is, on the interior, the transpose of the FDM FP 'divergence_upwind' operator, local
                  maxima included; the wall rows are not, because `build_linearized_operator` zeroes them. C^1 wherever
                  H is.
                - 'rouy_tourin': H at max(a+, -b-) per axis, the min/max form. Not C^1 where the branches tie, so its
                  Jacobian there is a Clarke element.
                - An object g of your own, with ``g(H, a, b)`` its value and ``g.derivatives(H, a, b)`` its derivatives in a
                  and b (`numerical_hamiltonians.NumericalHamiltonianForm`), for an H that the two named ones cannot
                  serve.
                The two named ones are monotone for an H that is even in each component of the momentum and does not fall
                in its size, and are refused for another. They differ only at a discrete local maximum along an axis.
            newton_tolerance: The inner stop's relative tolerance, rtol in `base_hjb.hjb_step_threshold`: a step is solved
                once its residual's L2 norm under the problem's measure is at most the bound given there and each
                Dirichlet wall has its value (`base_hjb.walls_hold`), or where it is solved to rounding
                (`base_hjb.solved_to_rounding`). Default 1e-6. Every inner solver is judged by it.
            constraint: The set K of a variational inequality:
                - ObstacleConstraint: u ≥ ψ or u ≤ ψ
                - BilateralConstraint: ψ_lower ≤ u ≤ ψ_upper
                - None: no constraint (default)
                Each step's solution is projected onto K before the next, earlier step reads it. The terminal
                condition is the caller's data and must already lie in K: one that does not is refused, not projected.
                A NaN or infinite projection of a finite value is refused by name.
            on_inner_failure: What a time step does whose inner solver returns an iterate that does not solve it. One that
                raises has left none: a ValueError, a RuntimeError or a LinAlgError becomes a ConvergenceError under either
                policy. A NonFiniteReadError, a NotImplementedError and any other error leave as they are.
                - 'raise': Raise ConvergenceError (default).
                - 'record': Keep the iterate, record the step in `inner_solve_failures()`, and warn. A coupled solve
                  sets this for its sweeps and does not report convergence over a recorded step.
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
        self._advection_scheme = advection_scheme
        if self.use_upwind:
            if numerical_hamiltonian is None:
                numerical_hamiltonian = DEFAULT_NUMERICAL_HAMILTONIAN
            self._g = checked_numerical_hamiltonian(numerical_hamiltonian, problem)
        elif numerical_hamiltonian is None:
            self._g = the_centered_one()
        else:
            raise ValueError(
                f"HJBFDMSolver: numerical_hamiltonian={numerical_hamiltonian!r} would not be read, since "
                "advection_scheme='gradient_centered' evaluates H at the central difference. Leave one of the two out."
            )
        self._numerical_hamiltonian = numerical_hamiltonian

        self.inner_solver = checked_inner_solver(inner_solver, "HJBFDMSolver")
        self.newton_tolerance = base_hjb.checked_inner_tolerance(newton_tolerance, "newton_tolerance", "HJBFDMSolver")
        self.constraint = constraint
        self.on_inner_failure = "raise" if on_inner_failure is None else on_inner_failure

        self.dimension = self._detect_dimension()
        self.hjb_method_name = f"FDM-{self.dimension}D-{inner_solver_name(self.inner_solver)}"

        if self._g.upwind:
            _refuse_a_hamiltonian_the_upwind_momentum_cannot_serve(problem, self.dimension, self._g.name)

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

        # Under a named numerical Hamiltonian with an H convex in p, Newton's step is a step of policy iteration on a
        # monotone operator: no diffusion has a cross term, since a solve refuses a tensor that is not diagonal. Elsewhere
        # nothing says that full steps converge.
        self._convex_steps = self._g.upwind and _ships_convex_in_p(problem.hamiltonian_class)

        # The BC and the matrices `_one_sided_matrices` built under it
        self._one_sided_matrices_of: tuple[Any, list] | None = None

        # A condition this solver cannot honour is refused here; each solve reads the conditions again.
        self._validate_bc_support(self.get_boundary_conditions())

    # The scheme is chosen at construction. Another one takes another solver.

    @property
    def advection_scheme(self) -> HJBAdvectionScheme:
        return self._advection_scheme

    @property
    def use_upwind(self) -> bool:
        return self._advection_scheme == "gradient_upwind"

    @property
    def numerical_hamiltonian(self) -> str | NumericalHamiltonianForm | None:
        """None under 'gradient_centered'."""
        return self._numerical_hamiltonian

    def _log_cfl_diagnostic(self, volatility: Any = None) -> None:
        """Log the diffusive CFL number D dt / dx² where it is above 0.5: the first time at INFO, then at DEBUG, since
        a coupled solve calls this every sweep. The implicit scheme is stable at any step, and its error in time
        grows with dt. The iteration of `InnerFixedPoint` at its default relaxation can diverge once this number is
        above about 1 / (4 d).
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

    def _why_it_solves_another_equation(self, volatility: Any) -> str | None:
        return None if self.constraint is None else "its constraint bounds u"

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
            U_coupling_prev: The value function of the previous sweep, or a guess. Above 1-D each step's iteration
                starts from it; in 1-D it starts from the next level's solution, and this is not read.
            volatility: Overrides the problem's volatility; None uses it, with its kind
            volatility_kind: 'field' or 'tensor' for an array override
            source_term: S(t, x), one value per point
            cross_density: The populations' densities stacked, in 1-D only: no FP solver reads the others' above it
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
        if cross_density is not None and self.dimension != 1:
            raise NotImplementedError(
                f"HJBFDMSolver reads cross_density in 1-D only, and this grid has dimension {self.dimension}: above 1-D "
                "no FP solver reads the other populations' densities (#2335)."
            )
        self._log_cfl_diagnostic(volatility)

        return self._solve_hjb_nd(
            M_density,
            U_terminal,
            U_coupling_prev,
            volatility,
            volatility_kind=volatility_kind,
            progress_callback=progress_callback,
            source_term=source_term,
            show_progress=show_progress,
            cross_density=cross_density,
        )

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
        cross_density: NDArray | None = None,
    ) -> NDArray:
        """One nonlinear solve per time step, backward from ``U_final``.

        The volatility is read by its declared kind: a scalar, a field or a per-point callable goes through
        CoefficientField; a tensor is admitted only as a constant diagonal (d, d) Sigma, the one case the
        axis-weighted Laplacian is exact for.
        """
        # Nt intervals
        n_time_points = self.problem.Nt + 1
        expected_shape = (n_time_points, *self.shape)
        M_density, U_final = np.asarray(M_density), np.asarray(U_final)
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
            if self.dimension == 1:
                raise NotImplementedError(
                    "HJBFDMSolver: a 1-D volatility is a scalar or a field, and this one is a tensor "
                    "(volatility_kind='tensor') (#2378)."
                )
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
            desc=f"HJB {self.dimension}D-FDM ({inner_solver_name(self.inner_solver)})",
        )

        for n in timestep_iter:
            U_next = U_solution[n + 1]
            M_n = density_the_hjb_step_reads(M_density, n)
            cross_n = None
            if cross_density is not None:
                stack = density_the_hjb_step_reads(cross_density, n)
                cross_n = _population_rows(stack, self.N_total, "HJBFDMSolver.solve_hjb_system")
            # In 1-D no line search shortens a Newton step (`InnerNewton`), so it starts near the root whatever the sweep
            # before gave: at u^{n+1}, one time step away. Above 1-D the sweep before is the nearer start once the
            # sweeps settle.
            U_guess = U_next if self.dimension == 1 else U_prev[n]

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
                cross_density=cross_n,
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
        cross_density: NDArray | None = None,
        t_idx: int = -1,
    ) -> NDArray:
        """
        Solve one time step of -∂u/∂t + H(x, ∇u, m, t) - (σ²/2) Δu = S.

        The inner solver is handed ``F(u) = (u - u_next)/dt + H - (σ²/2) Δu - S = 0`` as an `HJBStep`, and what it returns
        is judged here.

        A Dirichlet node's equation is u - g = 0, so the step's root holds the condition and nothing is written
        afterwards. A Neumann wall keeps its PDE row, whose ghost, mirrored about the wall node, imposes du/dn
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
            cross_density: Every population's density at the step's level, one row each, or None for one population
            t_idx: The step's index, for a failure's report
        """
        bc = self.get_boundary_conditions()
        # The rows read the same owner as the ghosts, with the same geometry, so they are the ghosts' faces, and a
        # placement the owner refuses is refused before the solve.
        wall, g_wall = dirichlet_wall_rows(bc, self.shape, time, self.problem.geometry)

        H = self._hamiltonian_at_the_nodes(M_next, time, cross_density)

        def hamiltonian_at(U: NDArray) -> tuple[NDArray, NDArray]:
            """The numerical Hamiltonian g at U, and g - (σ²/2) ΔU."""
            value = self._g.value(H, *self._differences(U, time))
            spread = self._diffusion_term(U, volatility_at_n, volatility_tensor_at_n, time=time)
            return value.reshape(self.shape), (value - spread).reshape(self.shape)

        def F(U: NDArray, after: NDArray) -> NDArray:
            """The step's residual at U, where ``after`` is u at the next time level."""
            residual = (U - after) / self.dt + hamiltonian_at(U)[1]
            if source_term is not None:
                residual = residual - source_term
            return np.where(wall, U - g_wall, residual)

        def name_a_non_finite_read_at_the_start() -> None:
            # A value the step read at its start state that is non-finite makes the step fail: the iterate it starts
            # from, U at t_{n+1}, the data or the density. It is named here, each term read again as it is assembled. A
            # residual that is non-finite only at a later iterate is not named, and the failure goes to the owner's
            # policy (#2993).
            from mfgarchon.alg.numerical.hjb_solvers.base_hjb import _refuse_a_non_finite_hjb_term

            solver = "HJBFDMSolver's step"
            start = U_guess
            if self.dimension == 1 and any(failed.t_idx > t_idx for failed in self.inner_solve_failures() or ()):
                # The start is u^{n+1}, which a failed step left at any size, or not finite: that says nothing of the
                # data. At u = 0 the volatility, the potentials, the densities and the source are read as they are.
                start = np.zeros_like(U_guess)
            refuse_a_non_finite_read(solver, f"the iterate it starts from, at t={time:g}", {"U_coupling_prev": start})
            points = np.asarray(self.problem.geometry.get_spatial_grid())

            # The step's own evaluation at its start state, run again. The handler below takes a ValueError or RuntimeError
            # from it as a failed step, so the same error here decides nothing, and the step's own failure stands. A
            # refusal of a callable is neither, and leaves the step.
            H._forget()
            evaluated = run_a_naming_read(lambda: hamiltonian_at(start))
            if evaluated is None or H._value_at is None:
                return
            g_values, value = evaluated
            momenta, H_values = H._value_at  # H alone: a diffusion that overflows is no read of H's
            rhs = value if source_term is None else value - source_term
            _refuse_a_non_finite_hjb_term(
                np.where(wall, 0.0, rhs).ravel(),
                self.problem,
                time,
                points,
                momenta,
                np.asarray(M_next, dtype=float).ravel(),
                np.ravel(H_values),
                None if source_term is None else np.asarray(source_term, dtype=float).ravel(),
                source_callable,
                cross_density,
                solver=solver,
                volatility=None if volatility_at_n is None else np.asarray(volatility_at_n, dtype=float).ravel(),
                hjb_step=t_idx if t_idx >= 0 else None,
            )
            named = {f"the value of numerical_hamiltonian {self._g.name!r}": np.where(wall, 0.0, g_values)}
            refuse_a_non_finite_read(solver, f"t={time:g}", named)

        name = inner_solver_name(self.inner_solver)
        try:
            residual_at_U_next = F(U_next, U_next)
            level = base_hjb.level_of_a_step(lambda U: F(U, U_next), U_next, a_row_reads_u_itself(bc, wall), self.dt)
            u_next, U_guess = U_next - level, U_guess - level
            step = HJBStep(
                self.problem,
                guess=U_guess,
                u_next=u_next,
                density=M_next,
                time=time,
                walls=wall,
                wall_values=g_wall,
                level=level,
                convex=self._convex_steps,
                residual=lambda U: F(U, u_next),
                matrix=lambda U: self._step_jacobian(
                    U, H, volatility_at_n, volatility_tensor_at_n, wall, lambda V: F(V, u_next), time=time
                ),
                control=lambda U: self._rates_at(U, H, wall, lambda V: F(V, u_next), time=time),
                equation=lambda rates: self._step_equation(
                    rates,
                    u_next,
                    H,
                    self._diffusion_per_axis(volatility_at_n, volatility_tensor_at_n),
                    wall,
                    g_wall,
                    time=time,
                    source_term=source_term,
                ),
                refuse_without_controls=self._refuse_a_step_without_controls,
                measure=self.measure,
                rtol=self.newton_tolerance,
                bound=base_hjb.hjb_step_threshold(
                    self.newton_tolerance, self.measure, u_next, residual_at_U_next, ~wall, self.problem
                ),
            )
            U_solution = real_array(self.inner_solver(step), self.shape, f"The inner solver {name!r} returned")
            solved = step.solved(U_solution)
        except (NotImplementedError, ConvergenceError, NonFiniteReadError):
            # Not a solve that failed: an operation that the residual does not support, an inner solve that already gave
            # its answer, or an input refused where it was read. The first two are RuntimeErrors, which the clause below
            # would take.
            raise
        except (np.linalg.LinAlgError, ValueError, RuntimeError) as error:
            name_a_non_finite_read_at_the_start()
            # No iterate to keep under "record"
            raise ConvergenceError(
                name, 0, float("inf"), f"HJBFDMSolver: the step at t={time:g}, solved by {name!r}, failed: {error}"
            ) from error

        if not solved:
            name_a_non_finite_read_at_the_start()
            self._inner_solve_failed(step.failure(U_solution, t_idx, name))

        U_solution = U_solution + level

        if constraint is not None:
            U_solution = base_hjb.projected_onto(constraint, U_solution, f"t={time:g}")

        return U_solution

    def _step_jacobian(
        self,
        U: NDArray,
        H: HamiltonianAtNodes,
        volatility_at_n: float | NDArray | None,
        volatility_tensor_at_n: NDArray | None,
        wall: NDArray,
        residual: Callable[[NDArray], NDArray],
        *,
        time: float,
    ) -> sparse.csr_matrix:
        """The derivative at ``U`` of ``residual``, the step's, by the chain rule.

        On each axis that residual reads U through the backward and forward differences a = B U and b = F U, whose ghosts
        carry the BC: the numerical Hamiltonian is g(a, b), and the second difference is (b - a) / h. So the derivative is
        ``I / dt + sum_axes diag(dg/da + D / h) B + diag(dg/db - D / h) F``, with D the diffusion coefficient, and a
        Dirichlet row is the identity's.
        """
        rates = self._rates_at(U, H, wall, residual, time=time)
        D = self._diffusion_per_axis(volatility_at_n, volatility_tensor_at_n)
        return base_hjb._with_the_walls_rows(self._linear_step(rates, D, time=time), wall)

    def _hamiltonian_at_the_nodes(self, M: NDArray, time: float, cross_density: NDArray | None) -> HamiltonianAtNodes:
        points = np.asarray(self.problem.geometry.get_spatial_grid())
        m = np.asarray(M, dtype=float).ravel()
        return HamiltonianAtNodes(self.problem.hamiltonian_class, points, m, time, cross_density)

    def _differences(self, U: NDArray, time: float) -> tuple[NDArray, NDArray]:
        """The backward and the forward differences at U, (N, d) each."""
        one_sided = self._one_sided_differences_nd(U, time=time).values()
        backward, forward = (
            np.column_stack([np.ravel(axis) for axis in side]) for side in zip(*one_sided, strict=True)
        )
        return backward, forward

    def _rates_at(
        self,
        U: NDArray,
        H: HamiltonianAtNodes,
        dropped: NDArray,
        residual: Callable[[NDArray], NDArray] | None,
        *,
        time: float,
        reader: str = "HJBFDMSolver's step",
    ) -> NDArray:
        """``(dg/da, -dg/db)`` at U on each axis, (N, d, 2), for the numerical Hamiltonian g, and 0 at the ``dropped`` nodes,
        whose rows read none. Where g is monotone they are the rates to the left and the right neighbour under a control,
        and where it is convex too, under the minimising one.

        One that is NaN or infinite is refused by name, if the step's ``residual``, where there is one, is finite: if it is
        not, the step's own failure stands, and names what the residual read.
        """
        H._forget()
        rates = self._g.rates(H, *self._differences(U, time))
        rates[np.ravel(dropped)] = 0.0  # and one that is not finite there alone is no fault
        if not np.all(np.isfinite(rates)) and (residual is None or np.all(np.isfinite(residual(U)))):
            if H._dp_at is not None:
                p, H_p = H._dp_at
                base_hjb.refuse_a_non_finite_dp(H_p, p, H._m, dropped, time, reader=reader)
            k = np.flatnonzero(~np.isfinite(rates).all(axis=(1, 2)))[0]
            refuse_a_non_finite_read(
                reader, f"t={time:g}, node {k}", {f"derivatives() of numerical_hamiltonian {self._g.name!r}": rates[k]}
            )
        return rates

    def _diffusion_per_axis(self, volatility_at_n: float | NDArray | None, volatility_tensor_at_n: Any) -> NDArray:
        """The diffusion coefficient D, one row per axis, of a number or of one value per node."""
        if volatility_tensor_at_n is not None:
            return np.asarray(diffusion_from_volatility(np.diag(volatility_tensor_at_n), kind="field"))[:, None]
        sigma = _volatility_at_n(self.problem, volatility_at_n)
        return np.tile(np.ravel(diffusion_from_volatility(sigma, kind="field")), (self.dimension, 1))

    def _linear_step(self, rates: NDArray, D: NDArray, *, time: float) -> sparse.csr_matrix:
        """``I / dt + sum_axes diag(l + D / h) B - diag(r + D / h) F`` for the rates (l, r), before the walls' rows."""
        import scipy.sparse as sparse

        A = sparse.identity(rates.shape[0], format="csr") / self.dt
        for d, (backward, forward) in enumerate(self._one_sided_matrices(time)):
            A += sparse.diags(rates[:, d, 0] + D[d] / self.spacing[d]) @ backward
            A -= sparse.diags(rates[:, d, 1] + D[d] / self.spacing[d]) @ forward
        return A

    def _step_equation(
        self,
        rates: NDArray,
        after: NDArray,
        H: HamiltonianAtNodes,
        D: NDArray,
        wall: NDArray,
        g_wall: NDArray,
        *,
        time: float,
        source_term: NDArray | None,
    ) -> tuple[sparse.csr_matrix, NDArray]:
        """``(A, b)`` with A u = b the step to ``after`` under the control that ``rates`` gives. H is its control cost and
        terms that read no p, so, for a numerical Hamiltonian that is named, A u - b is at most the step's residual, and
        equal to it under the control at u."""
        control_cost = self.problem.hamiltonian_class.control_cost
        still = as_handed(np.zeros(rates.shape[:2]))
        without_p = H(still) - control_cost.evaluate(still)
        b = np.ravel(after) / self.dt + self._g.running_cost(control_cost, rates) - without_p
        if source_term is not None:
            b = b + np.ravel(source_term)
        # What a wall's flux adds to the differences, which their matrices leave out
        of_the_walls = self._one_sided_differences_nd(np.zeros(self.shape), time=time)
        for d, (backward, forward) in of_the_walls.items():
            b = b - (rates[:, d, 0] + D[d] / self.spacing[d]) * np.ravel(backward)
            b = b + (rates[:, d, 1] + D[d] / self.spacing[d]) * np.ravel(forward)
        A = base_hjb._with_the_walls_rows(self._linear_step(rates, D, time=time), wall)
        return A, np.where(np.ravel(wall), np.ravel(g_wall), b)

    def _refuse_a_step_without_controls(self) -> None:
        """A step has controls on the upwind scheme, where the equation under each of them is monotone, for a Hamiltonian
        that is its control cost and terms without p."""
        why = f"its numerical Hamiltonian, {self._g.name!r}, has no running_cost(L, left, right)"
        if not self.use_upwind:
            why = "advection_scheme is 'gradient_centered', under which the equation of a control is not monotone"
        elif self._g.has_a_running_cost:
            why = _why_not_as_it_ships(self.problem.hamiltonian_class, (SeparableHamiltonian, QuadraticMFGHamiltonian))
        if why is not None:
            raise NotImplementedError(
                f"HJBFDMSolver: this step has no controls to iterate on: {why}. A control's running cost is the "
                "`lagrangian` of the control cost, on the upwind scheme and for a SeparableHamiltonian of that class "
                "exactly, with any control cost. inner_solver='newton' solves the step, and so can an inner_solver(step) -> u of your own."
            )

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

    def _one_sided_differences_nd(self, U: NDArray, *, time: float) -> dict[int, tuple[NDArray, NDArray]]:
        """``{d: (backward, forward)}`` differences along each axis, with the solver's BC ghost padding."""
        return {d: (backward(U), forward(U)) for d, (backward, forward) in enumerate(self._one_sided_operators(time))}

    def _one_sided_operators(self, time: float) -> list[tuple[PartialDerivOperator, PartialDerivOperator]]:
        """The backward and forward difference along each axis, under the solver's BC."""
        bc = self.get_boundary_conditions()
        backward = gradient_operator(self.problem.geometry, bc=bc, time=time, scheme="backward")
        forward = gradient_operator(self.problem.geometry, bc=bc, time=time, scheme="forward")
        return list(zip(backward, forward, strict=True))

    def _diffusion_term(
        self,
        U: NDArray,
        volatility_at_n: float | NDArray | None = None,
        volatility_tensor_at_n: NDArray | None = None,
        *,
        time: float,
    ) -> NDArray:
        """``(σ²/2) ΔU`` at every node, (N,).

        Args:
            U: The value function at one time level
            volatility_at_n: The volatility sigma, a number or one value per node; None is the problem's
            volatility_tensor_at_n: A constant diagonal (d, d) Sigma, whose diffusion is Sigma_ii^2/2 on axis i, or
                None
            time: The time the boundary values are read at
        """
        bc = self.get_boundary_conditions()
        if volatility_tensor_at_n is not None:
            # Only a constant diagonal (d, d) Sigma reaches here, since `_solve_hjb_nd` refuses the rest, so the axis
            # weights are its diagonal's. They multiply d^2u/dx_d^2 as they are, so they are the diffusions sigma_d^2/2 and
            # not the volatilities sigma_d.
            from mfgarchon.operators.stencils.finite_difference import weighted_laplacian_with_bc

            return weighted_laplacian_with_bc(
                U.reshape(self.shape),
                list(self.problem.geometry.get_grid_spacing()),
                axis_weights=diffusion_from_volatility(np.diag(volatility_tensor_at_n), kind="field"),
                bc=bc,
                time=time,
                periods=wrapped_axes(bc, self.problem.geometry),
            ).ravel()
        sigma = _volatility_at_n(self.problem, volatility_at_n)
        lap_u = laplacian_operator(self.problem.geometry, bc=bc, time=time)(U).ravel()
        # A per-point D comes on the grid's shape; the Laplacian is flat.
        D = np.ravel(diffusion_from_volatility(sigma, kind="field"))
        return (D if D.size > 1 else D.item()) * lap_u

    def build_linearized_operator(
        self,
        U: NDArray,
        M: NDArray,
        time: float = 0.0,
    ) -> sparse.csr_matrix:
        """
        The advection part of the HJB step's Jacobian: ``sum_axes diag(dg/da) B + diag(dg/db) F``, for the solver's
        numerical Hamiltonian g and the backward and forward differences a = B U and b = F U. Under
        ``gradient_centered`` it is that of the central difference, and under a g of the caller's own it is as exact as the
        ``derivatives`` given.

        Under ``engquist_osher`` and a quadratic control cost the transpose is, on the interior, the operator of an FP-FDM
        with ``divergence_upwind``. At a wall it is not: the rows of the boundary nodes are zero, a no-flux wall's. Under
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
            NonFiniteReadError: U holds a NaN or an infinity.
        """
        # The boundary rows are zero, which is a no-flux wall. A Dirichlet wall, which the solver honours in its own
        # steps, would then keep the mass that should leave, so any type but Neumann and no-flux is refused. A periodic
        # axis has no segment, so it is refused from the geometry.
        periodic = periodic_axes(self.problem.geometry)
        if periodic:
            raise NotImplementedError(
                f"build_linearized_operator writes every boundary row as a no-flux wall's, and "
                f"{type(self.problem.geometry).__name__} declares axes {sorted(periodic)} periodic, which it would treat "
                f"as walls (#3125)."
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
                    f"build_linearized_operator writes every boundary row as a no-flux wall's and has no row for "
                    f"{{{names}}}: a wall of that type would be treated as no-flux (#1564)."
                )
        import scipy.sparse as sparse

        if self.problem.hamiltonian_class is None:
            raise ValueError(
                "build_linearized_operator requires a Hamiltonian class with dp() method. "
                "Give the problem a Hamiltonian: Model(hamiltonian=...) or MFGComponents(hamiltonian=...)."
            )
        reader = "HJBFDMSolver's linearised operator"
        refuse_a_non_finite_read(reader, f"t={time:g}", {"U": U})
        boundary = np.ones(self.shape, dtype=bool)
        boundary[(slice(1, -1),) * self.dimension] = False
        H = self._hamiltonian_at_the_nodes(M, time, None)
        rates = self._rates_at(U, H, boundary, None, time=time, reader=reader)
        A = sparse.csr_matrix((self.N_total, self.N_total))
        for d, (backward, forward) in enumerate(self._one_sided_matrices(time)):
            A += sparse.diags(rates[:, d, 0]) @ backward - sparse.diags(rates[:, d, 1]) @ forward
        A.eliminate_zeros()
        return A
