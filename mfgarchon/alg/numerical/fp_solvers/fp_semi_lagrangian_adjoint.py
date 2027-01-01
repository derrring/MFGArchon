"""
Adjoint Semi-Lagrangian Fokker-Planck Solver for Mean Field Games.

This module implements the Forward (Adjoint) Semi-Lagrangian method for solving the Fokker-Planck equation. It is the
adjoint of the Backward SL used for HJB.

The FP equation solved is (divergence form):
    dm/dt + div(alpha * m) = sigma^2/2 * Laplacian(m)    in [0,T] x Omega
    m(0, x) = m0(x)                                       at t = 0

Key differences from Backward SL:
- **Forward tracing**: x_dest = x + α*dt (where does mass go?)
- **Splatting**: Mass is scattered to destination cells (transpose of interpolation)
- **Conservative**: the step conserves the trapezoid mass (`fp_sl_splatting`)
- **Duality**: Preserves ∫ m (S φ) dx = ∫ (S* m) φ dx with HJB operator S

References:
    - Carlini & Silva (2014): Semi-Lagrangian schemes for MFG
    - The discrete FP operator is M^{n+1} = I_{interp}^T @ M^n where I_{interp}
      is the interpolation matrix used in HJB.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from mfgarchon.alg.numerical.hjb_solvers.hjb_sl_adi import (
    DEFAULT_DIFFUSION_THETA,
    adi_diffusion_step,
    check_diffusion_theta,
    positivity_edge,
    solve_implicit_diffusion_1d,
)
from mfgarchon.alg.numerical.hjb_solvers.hjb_sl_characteristics import (
    DEFAULT_CFL_TARGET,
    DEFAULT_MAX_SUBSTEPS,
    apply_boundary_conditions_1d,
    cfl_substeps,
    check_substep_settings,
    fold_into_domain,
)
from mfgarchon.geometry.boundary.bc_utils import (
    per_axis_diffusion_types,
    per_axis_operations,
)
from mfgarchon.geometry.boundary.enforcement import enforce_periodic_value_nd
from mfgarchon.geometry.boundary.types import BCType
from mfgarchon.geometry.grids.tensor_grid import geometry_grid_axes
from mfgarchon.operators.differential.constructors import require_uniform_grid
from mfgarchon.operators.differential.gradient import reflected_value_gradient
from mfgarchon.types.callable_protocols import evaluate_solver_source
from mfgarchon.utils.mfg_logging import get_logger
from mfgarchon.utils.non_finite_read import refuse_a_non_finite_read
from mfgarchon.utils.numerical import clip_nonnegative_or_raise
from mfgarchon.utils.numerical.implicit_diffusion import neumann_cn_step
from mfgarchon.utils.numerical.quadrature import quadrature_weights_nd
from mfgarchon.utils.numerical.volatility import diffusion_from_volatility
from mfgarchon.utils.pde_coefficients import fp_drift_coefficient, resolve_volatility_override

from .base_fp import BaseFPSolver, DriftConvention
from .fp_sl_splatting import splat_1d, splat_nd

if TYPE_CHECKING:
    from collections.abc import Callable

    from mfgarchon.core.mfg_problem import MFGProblem
    from mfgarchon.geometry import BoundaryConditions

logger = get_logger(__name__)


class FPSLSolver(BaseFPSolver):
    """
    Forward Semi-Lagrangian solver for Fokker-Planck equations.

    Experimental: docs/user/numerical_methods.md has its known limits.

    The FP solver to pair with an HJB Semi-Lagrangian solver: it scatters (splats) mass to the cells it moves to,
    which is the adjoint of the interpolation the Backward SL uses.

    Algorithm (operator splitting):
        1. Advection: Forward trace x_dest = x + α*dt, scatter mass via splatting
        2. Diffusion: implicit theta-step, Crank-Nicolson unless ``diffusion_theta`` says otherwise

    Key Properties:
        - The trapezoid mass is conserved (`fp_sl_splatting`), unless the positivity gate clips
        - Density peaks form naturally from converging flow; at σ = 0 the peak at a stagnation point is too high
          (Convergence, below)
        - Discrete duality with HJB Backward SL is preserved
        - No Jacobian correction needed (conservation is intrinsic)

    Splatting Methods, each the transpose of an interpolation:
        - 'linear': linear interpolation's, 2 points (1D) / 2^d corners (nD), preserves positivity
        - 'cubic': Catmull-Rom interpolation's, 4 points (1D only)
        - 'quintic': 6-point Lagrange interpolation's (1D only)
        No order is stated for the density; Convergence, below, says what is known.

    Convergence:
        - At σ = 0 the density converges in W₁, for a given drift. That is what the scheme's theory gives:
          Carlini–Silva, arXiv:1708.02042, Theorem 4.1: on ℝ^d with no boundary, under its (H)-(Lip) and dx² = o(dt),
          every limit point in C([0,T]; P₁(ℝ^d)) solves the equation; at σ = 0 with a Lipschitz drift that solution is
          unique (below its (3.2)), so the whole sequence converges. Convergence in L¹ is not given by the theorem,
          and it fails where σ = 0 drives mass into a wall: the exact law carries an atom there.
        - It does not converge pointwise where a component of the drift changes sign, because the deposit's rate
          departs from the equation's there. In 1-D a compressive stagnation point on a node gets twice the equation's
          rate; off a node the excess is shared by the two nearest nodes. In n-D the affected nodes lie where a drift
          component changes sign along its own axis: whole grid lines (2-D) or planes (3-D) only when that set follows
          the grid.
        - With σ > 0, away from walls, the excess is diffused and the density converges pointwise. Where mass reaches
          a no-flux wall, at the default ``diffusion_theta``, it need not: the wall node can stall (#1855).
        - A deposit consistent where the drift changes sign would depart from the published scheme (#2645).

    Important: The interpolation_method must match the HJB solver's method
    to maintain exact discrete adjoint consistency.

    Dimension support:
        - 1D: Full support with linear/cubic/quintic splatting
        - nD: Full support with linear splatting + ADI diffusion

    Geometry:
        A `CartesianGrid` with uniform spacing (in nD a `TensorProductGrid`); any other is refused at construction.
    """

    # Scheme family trait for duality validation
    from mfgarchon.alg.base_solver import SchemeFamily

    _scheme_family = SchemeFamily.SL  # Forward SL (adjoint of HJB Backward SL)
    _drift_convention = DriftConvention.VALUE_FUNCTION  # takes U via potential_field
    _forms_its_drift_from_u = True  # alpha = -c*grad(U), from fp_drift_coefficient

    # The implicit diffusion sub-step is zero-flux (no-flux / Neumann g=0), so Dirichlet, Robin and absorbing walls are
    # refused. A periodic axis is the geometry's, not a BC type.
    _SUPPORTED_BC_TYPES: frozenset = frozenset({BCType.NO_FLUX, BCType.NEUMANN})

    #: No FP solver applies a Neumann value, so this stays False. It is not reached with one:
    #: BaseFPSolver reads a shared NEUMANN(0) as zero flux and refuses a shared NEUMANN(g != 0)
    #: and an explicit one.
    honors_inhomogeneous_neumann: bool = False

    def __init__(
        self,
        problem: MFGProblem,
        boundary_conditions: BoundaryConditions | None = None,
        interpolation_method: str = "linear",
        cfl_target: float = DEFAULT_CFL_TARGET,
        max_substeps: int = DEFAULT_MAX_SUBSTEPS,
        enable_adaptive_substepping: bool = True,
        diffusion_theta: float = DEFAULT_DIFFUSION_THETA,
    ):
        """
        Initialize Adjoint Semi-Lagrangian FP solver.

        Args:
            problem: MFG problem instance
            boundary_conditions: Optional boundary conditions override.
                If None, uses boundary conditions from problem.geometry.
                The advection step uses reflecting BC for mass conservation.
            interpolation_method: Splatting method (adjoint of interpolation)
                - 'linear': Linear splatting (fastest, preserves positivity)
                - 'cubic': Cubic splatting (Catmull-Rom interpolation's transpose; may produce negatives)
                - 'quintic': Quintic splatting (6-point Lagrange interpolation's transpose; may produce negatives)
                Must match the HJB solver's interpolation_method for adjoint consistency.
            cfl_target, max_substeps, enable_adaptive_substepping: How a step whose CFL number exceeds max(1,
                cfl_target) is cut into sub-steps (``cfl_substeps``), measured on this solver's own velocity. **Pair
                them with the HJB solver**: sub-step exactly when it does
                (``HJBSemiLagrangianSolver.substeps_characteristics``). A ``cfl_target`` above 1 is accepted with a
                UserWarning. A pair that sub-steps on one side only can be unstable, whichever side it is.
                ``_create_sl_pair`` does this for you. A step that needs more than ``max_substeps`` is refused with a
                ValueError.
            diffusion_theta: The theta of the implicit diffusion step, in [0.5, 1]. **Pair it with the HJB solver's**;
                ``_create_sl_pair`` does. 0.5, Crank-Nicolson (default), keeps a density non-negative up to diffusion
                number D dt / dx^2 = 3/2 (``positivity_edge``; further on small grids); 1, backward Euler, at every
                step, at first order in time. At a no-flux wall the choice is a trade-off the library leaves to the
                caller (#1855). Take dt as the step the advection takes, and |alpha| dt / h at most 1. The split
                step's steady state depends on (1 - theta) dt, because theta's explicit part diffuses the advection's
                wall increment apart from the diffusive increment that balances it. The wall node's bias is the
                semi-discrete steady state's, first order in h, plus an excess of the same sign, of the order of (1 -
                theta) |alpha| dt / h. That excess does not refine away along dt proportional to h at 0.5, and is
                absent at 1. A step whose foot CFL exceeds max(1, cfl_target) is cut into sub-steps
                (``cfl_substeps``), which keeps the advection step's CFL at most cfl_target. A step left whole above
                CFL 1 (sub-stepping off, or cfl_target above 1) leaves this split: the bias at 1 grows with dt, and
                the excess falls below that order. At 1 the error away from the walls is larger, and a pair whose HJB
                half does not sub-step can run away faster (#2465).
        """
        super().__init__(problem)
        require_uniform_grid(problem.geometry, "FPSLSolver")
        self.fp_method_name = "Adjoint Semi-Lagrangian"

        # Detect problem dimension
        self.dimension = self._detect_dimension()

        # Validate interpolation method
        valid_methods_1d = ("linear", "cubic", "quintic")
        valid_methods_nd = ("linear",)  # nD: linear only

        if self.dimension == 1:
            if interpolation_method not in valid_methods_1d:
                raise ValueError(
                    f"Unknown interpolation_method: {interpolation_method}. For 1D, use one of {valid_methods_1d}."
                )
        else:
            if interpolation_method not in valid_methods_nd:
                raise ValueError(f"For nD problems, only 'linear' splatting is supported. Got: {interpolation_method}.")
        self.interpolation_method = interpolation_method
        check_substep_settings(cfl_target, max_substeps)
        self.cfl_target = cfl_target
        self.max_substeps = max_substeps
        self.enable_adaptive_substepping = enable_adaptive_substepping
        self.diffusion_theta = check_diffusion_theta(diffusion_theta)

        # Precompute grid parameters (dimension-agnostic)
        self.dt = problem.dt

        if self.dimension == 1:
            # 1D problem: Use geometry API
            bounds = problem.geometry.get_bounds()
            self.xmin, self.xmax = bounds[0][0], bounds[1][0]
            Nx = problem.geometry.get_grid_shape()[0]
            # The grid's own node axis, from its one owner.
            axes = geometry_grid_axes(problem.geometry)
            if axes is None:
                raise ValueError(
                    f"FP semi-Lagrangian adjoint (1D): the problem's geometry ({type(problem.geometry).__name__}) "
                    "has no tensor grid to solve on (#2756)."
                )
            self.x_grid = axes[0]
            self.dx = problem.geometry.get_grid_spacing()[0]
            self.Nx = Nx
            # nD attributes set to None for 1D
            self.grid = None
            self.grid_shape = (Nx,)
            self.bounds = [(self.xmin, self.xmax)]
            self.spacing = np.array([self.dx])
            self.grid_coordinates = (self.x_grid,)
        else:
            # nD problem: Requires TensorProductGrid for per-axis coordinates
            from mfgarchon.geometry.grids.tensor_grid import TensorProductGrid

            if not isinstance(problem.geometry, TensorProductGrid):
                raise TypeError(
                    f"Multi-dimensional FP semi-Lagrangian adjoint requires TensorProductGrid. "
                    f"Got {type(problem.geometry).__name__} (dimension={self.dimension})"
                )

            # Grid shape and spacing
            self.grid_shape = problem.geometry.get_grid_shape()
            self.spacing = np.array(problem.geometry.get_grid_spacing())

            # Grid coordinates for each dimension
            self.grid_coordinates = tuple(problem.geometry.coordinates)

            # Domain bounds
            self.bounds = [(self.grid_coordinates[d][0], self.grid_coordinates[d][-1]) for d in range(self.dimension)]

            # Store grid reference
            self.grid = problem.geometry

            # 1D attributes set to None for nD
            self.x_grid = None
            self.xmin = None
            self.xmax = None
            self.dx = None
            self.Nx = None

            logger.info(
                f"FPSLSolver initialized for {self.dimension}D: shape={self.grid_shape}, spacing={self.spacing}"
            )

        # Boundary conditions. An explicit argument is cached under the name ``get_boundary_conditions()`` resolves
        # first, so it wins for the solver's lifetime. Otherwise nothing is cached: the geometry is read at every point
        # of use, so a BC replaced after construction reaches the refusal of a mixed BC in ``_axis_operations``.
        self._boundary_conditions = boundary_conditions
        # Refuse a type this solver cannot honor (Dirichlet, Robin).
        self._validate_bc_support(self.get_boundary_conditions())
        # Refuse an axis whose two faces disagree now, not at the first solve.
        self._axis_operations()

    def _axis_operations(self) -> tuple[str, ...]:
        """The fold's geometric operation on each axis, read face by face.

        Through :func:`per_axis_operations`, which refuses an axis whose two faces disagree; a different
        operation on each axis, such as no-flux walls in x and periodic in y, is honoured axis by axis.
        """
        return per_axis_operations(
            self.get_boundary_conditions(), self.dimension, consumer="FPSLSolver", geometry=self.problem.geometry
        )

    def _get_diffusion_bc_types(self) -> tuple[str, ...]:
        """The implicit diffusion's boundary on each axis, 'periodic' or 'neumann'.

        The advection's BC on each axis, so that a periodic axis gets no Neumann flux at its seam.
        """
        return per_axis_diffusion_types(self._axis_operations())

    def solve_fp_system(
        self,
        M_initial: np.ndarray | None = None,
        potential_field: np.ndarray | None = None,
        volatility: float | np.ndarray | None = None,
        source_term: Callable | None = None,
        show_progress: bool | None = None,
        *,
        volatility_kind: str | None = None,
    ) -> np.ndarray:
        """
        Solve FP system forward in time using Adjoint Semi-Lagrangian method.

        The Forward SL discretization uses mass splatting instead of interpolation:
            1. Forward trace: x_dest = x + α*dt
            2. Scatter mass to destination cells with linear weights
            3. Apply diffusion with an implicit theta-step

        Args:
            M_initial: Initial density m0(x). Shape: (Nx,)
            potential_field: Value function U from HJB (potential for drift).
                - np.ndarray: Shape (Nt+1, Nx) - U values at each time step
                  The drift velocity is computed as alpha = -grad(U) / control_cost
            volatility: Optional volatility coefficient σ (SDE noise) override; a scalar only.
            volatility_kind: "field" or "tensor" for an array; arrays are refused here.
            Note: Internally converted to diffusion D = σ²/2 for FP equation.
            show_progress: Show progress bar during solve

        Returns:
            Density evolution M(t,x). Shape: (Nt+1, Nx)
        """
        # The solution's row handed at the door, its terminal value or its initial density, is read before any work and
        # refused here if it is not finite; every other array is judged by the step that reads it.
        refuse_a_non_finite_read(
            f"{type(self).__name__}.solve_fp_system",
            "its door",
            {"M_initial": M_initial},
        )
        if M_initial is None:
            raise ValueError("M_initial is required")

        if potential_field is None:
            raise ValueError(
                "potential_field (value function U) is required for Adjoint SL FP. Pass the U solution from HJB solver."
            )

        # The volatility. None is the problem's own.
        volatility, volatility_kind = resolve_volatility_override(
            volatility, volatility_kind, problem=self.problem, consumer=f"{type(self).__name__}.solve_fp_system"
        )
        if isinstance(volatility, (int, float)):
            sigma = float(volatility)
        else:
            raise NotImplementedError(
                f"{type(self).__name__} takes one number as the volatility, not an array or a function. FPFDMSolver takes both."
            )

        # Determine number of time steps from potential_field
        Nt_points = potential_field.shape[0]

        # Allocate solution array (dimension-agnostic)
        if self.dimension == 1:
            M_shape = (Nt_points, self.Nx)
        else:
            M_shape = (Nt_points, *self.grid_shape)

        M = np.zeros(M_shape)
        M[0] = M_initial.copy().reshape(self.grid_shape if self.dimension > 1 else -1)

        # Progress bar
        from mfgarchon.utils.progress import create_progress_bar, should_show_progress

        timestep_range = create_progress_bar(
            range(Nt_points - 1),
            verbose=should_show_progress(show_progress),
            desc="FP-SL Adjoint",
        )

        # `source_term` enters as a Lie-splitting substep after the transport step: M^{n+1} = A M^n + dt * S(t_{n+1},
        # .), A the splatting matrix.
        source_points = self.problem.geometry.get_spatial_grid() if source_term is not None else None

        def _source_increment(t: float) -> np.ndarray:
            values = np.asarray(
                evaluate_solver_source(source_term, t=t, x=source_points, dimension=self.problem.dimension), dtype=float
            ).ravel()
            if values.size != M[0].size:
                raise ValueError(
                    f"FPSLSolver: source_term returned {values.size} values at t={t:.6g}, expected "
                    f"{M[0].size}. The package convention is source_term(t, x) -> (N,) with x a "
                    f"coordinate tuple of geometry.get_spatial_grid()'s points."
                )
            return values

        # Refuse a BC that does not hold axis by axis here, ahead of the first velocity: the gradient of U refuses a
        # half-periodic geometry too, but its message is about an axis and not about this solver.
        self._axis_operations()

        # Forward time stepping (dimension-agnostic dispatch). When the paired HJB half sub-steps, a step whose CFL
        # number exceeds max(1, cfl_target) is cut into sub-steps here too, by the shared cfl_substeps, with the step's
        # velocity held fixed. A pair that sub-steps on one side only can amplify an antisymmetric mode at every Picard
        # sweep.
        for n in timestep_range:
            if self.dimension == 1:
                # 1D solve
                U_n = potential_field[n, :]
                alpha = self._compute_velocity_1d(U_n, time=n * self.dt)
                n_sub, dt_sub = self._substeps(float(np.max(np.abs(alpha)) * self.dt / self.dx))
                m = M[n, :]
                for _ in range(n_sub):
                    m = self._adjoint_sl_step_1d(m, alpha, dt_sub, sigma)
                M[n + 1, :] = m
                if source_term is not None:
                    M[n + 1, :] += self.dt * _source_increment((n + 1) * self.dt)
            else:
                # nD solve
                U_n = potential_field[n].reshape(self.grid_shape)
                alpha = self._compute_velocity_nd(U_n, time=n * self.dt)
                cfl = max(float(np.max(np.abs(a))) / self.spacing[d] for d, a in enumerate(alpha)) * self.dt
                n_sub, dt_sub = self._substeps(cfl)
                m = M[n].reshape(self.grid_shape)
                for _ in range(n_sub):
                    m = self._adjoint_sl_step_nd(m, alpha, dt_sub, sigma)
                M[n + 1] = m
                if source_term is not None:
                    M[n + 1] += self.dt * _source_increment((n + 1) * self.dt).reshape(M[n + 1].shape)

        return M

    def _substeps(self, cfl: float) -> tuple[int, float]:
        """Sub-steps for a step of CFL number ``cfl``, and the sub-step length."""
        if not self.enable_adaptive_substepping:
            return 1, self.dt
        n_sub = cfl_substeps(cfl, cfl_target=self.cfl_target, max_substeps=self.max_substeps)
        return n_sub, self.dt / n_sub

    def _compute_velocity_1d(self, U: np.ndarray, time: float) -> np.ndarray:
        """Compute the optimal-control drift alpha* = -grad(U) / control_cost for 1D.

        ``grad(U)`` is the HJB half's: the geometry's central operator, and at a non-periodic wall the second-order
        one-sided difference of U, or 0 where that would drive the control out. The two halves must agree there or the
        pair's feet differ at the wall.

        The coefficient is ``fp_drift_coefficient``'s, 1/control_cost.
        """
        return -fp_drift_coefficient(self.problem, context="FPSLSolver") * self._gradient(U, time)[0]

    def _compute_velocity_nd(self, U: np.ndarray, time: float) -> tuple[np.ndarray, ...]:
        """
        Compute the optimal-control drift alpha* = -grad(U) / control_cost for nD, with the gradient the HJB half uses
        (see ``_compute_velocity_1d``).

        Returns a tuple, one array per dimension.
        """
        c = fp_drift_coefficient(self.problem, context="FPSLSolver")
        return tuple(-c * g for g in self._gradient(U, time))

    def _gradient(self, U: np.ndarray, time: float) -> tuple[np.ndarray, ...]:
        """grad(U) as the HJB half computes it.

        The geometry's central operator, whose ghosts at ``time`` carry U's boundary conditions -- the
        geometry's, not this solver's ``boundary_conditions`` override, which is m's. On a non-periodic
        domain every wall node then takes the one-sided difference of U, or 0 (`reflected_value_gradient`), as the HJB
        half's control does.
        """
        from mfgarchon.geometry.grids.tensor_grid import TensorProductGrid

        geometry = self.problem.geometry
        if not isinstance(geometry, TensorProductGrid):
            raise TypeError(
                f"FPSLSolver differentiates U with TensorProductGrid's gradient operator (#2439); got "
                f"{type(geometry).__name__}"
            )
        return reflected_value_gradient(geometry, U, time)

    def _adjoint_sl_step_1d(
        self,
        m: np.ndarray,
        alpha: np.ndarray,
        dt: float,
        volatility: float,
    ) -> np.ndarray:
        """
        One Adjoint Semi-Lagrangian step for 1D Fokker-Planck equation.

        Operator splitting:
            1. Forward advection with splatting (mass-conservative)
            2. Diffusion, an implicit theta-step with zero-flux BC

        Args:
            m: Current density, shape (Nx,)
            alpha: Velocity field, shape (Nx,)
            dt: Time step
            volatility: SDE volatility σ (the diffusion is D = σ²/2)

        Returns:
            Density at next time step, shape (Nx,)
        """
        # Step 1: Forward Advection (Splatting)
        # =====================================
        # Forward trace: where does mass at x go?
        x_dest = self.x_grid + alpha * dt

        # Apply boundary conditions based on problem BC type
        bc_op = self._axis_operations()[0]
        apply_bc = np.vectorize(lambda x: apply_boundary_conditions_1d(x, self.xmin, self.xmax, bc_op))
        x_dest_bounded = apply_bc(x_dest)

        # Splatting is the transpose of interpolation: the HJB solver's method, for the exact adjoint
        m_star = splat_1d(
            m=m,
            x_dest=x_dest_bounded,
            x_grid=self.x_grid,
            dx=self.dx,
            xmin=self.xmin,
            xmax=self.xmax,
            method=self.interpolation_method,
        )

        # Ensure non-negativity (only matters for cubic/quintic which may oscillate)
        if self.interpolation_method != "linear":
            m_star = self._clip_nonneg(m_star)

        # Step 2: Diffusion, an implicit theta-step at self.diffusion_theta
        # =====================================
        # The diffusion's BC matches the advection's: on a periodic domain the advection wraps mass across the seam, and
        # a zero-flux diffusion there would make an O(1) error at every step. solve_implicit_diffusion_1d from
        # hjb_sl_adi has both branches.
        diff_bc = self._get_diffusion_bc_types()[0]
        if diff_bc == "periodic":
            # Identify the two coincident endpoints before diffusing. `splat_1d` deposits into index 0 and index -1
            # independently, but on an endpoint-inclusive grid they are one physical point. The mean is the fold that
            # preserves this density's trapezoid mass: both nodes already carry a half weight, so summing would
            # double-count them.
            m_star = m_star.copy()
            enforce_periodic_value_nd(m_star, axis=0)
            m_new = solve_implicit_diffusion_1d(
                m_star, dt, volatility, self.x_grid, bc_type="periodic", theta=self.diffusion_theta
            )
            # Clip after diffusing, as the other paths do.
            return self._clip_nonneg(m_new, diffusion_number=self._diffusion_number(volatility, dt, self.dx))

        # Zero-flux path, with the `mirror` wall: the wall lies on the end node, which owns h/2, so the mass is the
        # trapezoid integral, and that is the integral this stencil conserves. `half_wall` conserves sum(m) instead.
        m_new = neumann_cn_step(m_star, dt, volatility, self.dx, treatment="mirror", theta=self.diffusion_theta)

        # Ensure non-negativity
        m_new = self._clip_nonneg(m_new, diffusion_number=self._diffusion_number(volatility, dt, self.dx))

        return m_new

    def _adjoint_sl_step_nd(
        self,
        m: np.ndarray,
        alpha: tuple[np.ndarray, ...],
        dt: float,
        volatility: float,
    ) -> np.ndarray:
        """
        One Adjoint Semi-Lagrangian step for nD Fokker-Planck equation.

        Operator splitting:
            1. Forward advection with linear splatting (mass-conservative)
            2. Diffusion via ADI (Peaceman-Rachford)

        Args:
            m: Current density, shape grid_shape
            alpha: Velocity field tuple, each element shape grid_shape
            dt: Time step
            volatility: SDE volatility σ (the diffusion is D = σ²/2)

        Returns:
            Density at next time step, shape grid_shape
        """
        # Step 1: Forward Advection (Splatting)
        # =====================================
        # Compute destination positions for all grid points
        # x_dest[d] = x[d] + alpha[d] * dt

        # Create meshgrid of current positions
        meshes = np.meshgrid(*self.grid_coordinates, indexing="ij")

        # Compute destination positions
        x_dest = [meshes[d] + alpha[d] * dt for d in range(self.dimension)]

        # Fold each axis by its own operation, through the fold the HJB half uses.
        ops = self._axis_operations()
        for d in range(self.dimension):
            xmin_d, xmax_d = self.bounds[d]
            x_dest[d] = fold_into_domain(x_dest[d], xmin_d, xmax_d, ops[d])

        # Stack into (N_total, dimension) array for splatting
        x_dest_array = np.stack([xd.ravel() for xd in x_dest], axis=-1)

        # Linear splatting (mass-conservative)
        m_star = splat_nd(
            m=m.ravel(),
            x_dest=x_dest_array,
            grid_coordinates=self.grid_coordinates,
            grid_shape=self.grid_shape,
            bounds=self.bounds,
            method="linear",
        )
        m_star = m_star.reshape(self.grid_shape)

        # Ensure non-negativity
        m_star = self._clip_nonneg(m_star)

        # Step 2: Diffusion via ADI
        # =========================
        # Reuse the ADI diffusion from HJB-SL module. bc_type is passed so that a periodic axis is diffused as one, as
        # the advection step above wraps it.
        diffusion_bcs = self._get_diffusion_bc_types()
        if "periodic" in diffusion_bcs:
            # splat deposits into both coincident nodes on every periodic axis, so the field is not yet periodic when it
            # reaches the sweep, which refuses that. The mean is the fold that preserves this density's trapezoid mass
            # -- both nodes already carry a half weight, so summing would double-count them. Periodic axes only.
            m_star = m_star.copy()
            for axis, bc_d in enumerate(diffusion_bcs):
                if bc_d == "periodic":
                    enforce_periodic_value_nd(m_star, axis=axis)
        m_new = adi_diffusion_step(
            U_star=m_star,
            dt=dt,
            volatility=volatility,
            spacing=self.spacing,
            grid_shape=self.grid_shape,
            bc_type=diffusion_bcs,
            theta=self.diffusion_theta,
        )

        # Ensure non-negativity
        m_new = self._clip_nonneg(m_new, diffusion_number=self._diffusion_number(volatility, dt, min(self.spacing)))

        return m_new

    @staticmethod
    def _diffusion_number(volatility: float, dt: float, dx: float) -> float:
        """D dt / dx^2 of a diffusion step, D = sigma^2 / 2 from the single owner."""
        return float(diffusion_from_volatility(float(volatility))) * dt / dx**2

    def _clip_nonneg(self, m: np.ndarray, diffusion_number: float | None = None) -> np.ndarray:
        """Clip negative density to zero, and stop the solve where the clip would add mass beyond the shared gate's
        threshold.

        Cubic/quintic splatting is not monotone, a ``source_term`` can remove more mass than a node holds, and a
        theta-step keeps a density non-negative only up to ``positivity_edge(theta)`` -- 3/2 for Crank-Nicolson,
        every step for backward Euler. ``diffusion_number`` is the step's own, given after a diffusion step. The
        message names the diffusion step only past that edge, so a negative from another cause is not blamed on
        theta.

        Both masses are measured by the grid's own weights, in which a wall node owns half a cell.
        """
        causes = []
        theta = self.diffusion_theta
        edge = positivity_edge(theta)
        if diffusion_number is not None and diffusion_number > edge:
            causes.append(
                f"the diffusion step ran at diffusion number D dt / dx^2 = {diffusion_number:.3g}, past "
                f"{edge:.3g}, beyond which a theta-step at diffusion_theta={theta} can turn a non-negative "
                "density negative. diffusion_theta=1.0 (backward Euler) keeps it at every step but is first "
                "order in time; a smaller dt keeps this theta's order (#2463). Set it with "
                "HJBSemiLagrangianSolver(diffusion_theta=...), or with create_paired_solvers(..., "
                "hjb_config={'diffusion_theta': ...}); the pair factory hands it to this half"
            )
        causes.append(
            "cubic/quintic splatting is not monotone: use linear interpolation, reduce dt, or coarsen the "
            "grid -- on this scheme refining can make the departure point span more cells and worsen it"
        )
        causes.append("a source_term can remove more mass than a node holds")
        return clip_nonnegative_or_raise(
            m,
            context="FP-SL positivity clip",
            remedy="Possible causes: " + "; ".join(causes) + ".",
            weights=quadrature_weights_nd(self.grid_coordinates),
        )

    def _get_solver_type_id(self) -> str | None:
        """Get solver type identifier for compatibility checking."""
        # Use semi_lagrangian for compatibility (adjoint is a variant)
        return "semi_lagrangian"
