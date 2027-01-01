from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import scipy.sparse as sparse

from mfgarchon.alg.base_solver import InnerSolveRecord
from mfgarchon.geometry.boundary.conditions import BoundaryConditions, wrapped_axes
from mfgarchon.geometry.boundary.types import BCType
from mfgarchon.operators.differential.constructors import require_uniform_grid
from mfgarchon.utils.mfg_logging import get_logger
from mfgarchon.utils.non_finite_read import refuse_a_non_finite_read
from mfgarchon.utils.numerical.linear_solve import refuse_what_is_no_callable
from mfgarchon.utils.pde_coefficients import fp_drift_coefficient, resolve_volatility_override

from .base_fp import BaseFPSolver
from .fp_fdm_time_stepping import (
    _capped_exit_nodes,
    _refuse_a_cap_off_upwind,
    _refuse_an_inadmissible_cap,
    _refuse_partial_periodic,
    initial_density_as_held,
    prescribed_nodes_and_values,
    reads_the_density,
)
from .fp_fdm_time_stepping import (
    solve_fp_nd_full_system as _solve_fp_nd_full_system,
)

logger = get_logger(__name__)

_NO_TIME_DERIVATIVE = 1e300
"""``dt`` for an assembly that wants the operator without the ``1/dt`` diagonal.

The scheme handlers write ``1/dt`` onto the diagonal because they assemble ``(I/dt + L)`` for one implicit step. A
value this large makes that term vanish to round-off rather than requiring a second assembly path, which is what the
adjoint claim needs: the claim is about ``L``, and ``I/dt`` is symmetric so it would cancel in the comparison anyway --
but only exactly, and only if both sides used the same ``dt``, which the HJB linearisation does not take.
"""

if TYPE_CHECKING:
    from collections.abc import Callable

    from mfgarchon.geometry.base import CartesianGrid
    from mfgarchon.utils.numerical.linear_solve import LinearSolve


# Advection schemes: the divergence form div(v*m), centred or upwind.
AdvectionScheme = Literal[
    "divergence_centered",  # Conservative (telescoping flux), oscillates for Peclet > 2
    "divergence_upwind",  # Conservative (telescoping flux), stable [default]
]


class FPFDMSolver(InnerSolveRecord, BaseFPSolver):
    """
    Finite Difference Method (FDM) solver for Fokker-Planck equations.

    Supports general FP equation: dm/dt + div(v*m) = Laplacian(D*m), D = sigma^2/2 per point (Ito; d_i d_j(A_ij m) for
    a tensor)

    Advection Scheme Options:

        | Scheme             | PDE Form   | Spatial    | Conservative | Stable |
        |--------------------|------------|------------|--------------|--------|
        | divergence_centered| div(v*m)   | Central    | YES (flux)   | Pe<2   |
        | divergence_upwind  | div(v*m)   | Upwind     | YES (flux)   | Always |

        **divergence_centered**: Conservative form with centered flux averaging. Mass-conservative via flux
            telescoping. Oscillates for Peclet > 2. Experimental.

        **divergence_upwind** [default]: Conservative form with upwind flux selection. Mass-conservative via flux
            telescoping. Stable, first-order.

    Numerical Scheme:
        - Implicit time step. Two cases are explicit, and take no Dirichlet wall: the advection of a callable drift, and
          the whole step of a volatility tensor that is not constant and diagonal or is beside a callable drift
        - A volatility σ(t, x, m) is read at the density the implicit step solves for, by an iteration
        - Central differences for diffusion terms
        - Supports periodic, Dirichlet and no-flux boundary conditions, and on its implicit step a prescribed flux and a
          Robin condition on the flux

    Geometry:
        A `CartesianGrid` with uniform spacing (`TensorProductGrid`); any other is refused at construction.
    """

    # Scheme family trait for duality validation
    from mfgarchon.alg.base_solver import SchemeFamily

    _scheme_family = SchemeFamily.FDM
    _forms_its_drift_from_u = True  # potential_field=U gives alpha = -c*grad(U), from fp_drift_coefficient

    # FP-FDM assembles Dirichlet, Neumann and no-flux boundary rows, and a prescribed flux (FLUX) and a condition on the
    # flux (ROBIN) on its implicit step. REFLECTING and the extrapolation types have no stencil here and are refused. A
    # periodic axis is the geometry's, not a BC type.
    _SUPPORTED_BC_TYPES: frozenset = frozenset(
        {BCType.DIRICHLET, BCType.NEUMANN, BCType.NO_FLUX, BCType.FLUX, BCType.ROBIN}
    )

    #: No FP solver applies a Neumann value: BaseFPSolver reads a shared NEUMANN(0) as zero flux and refuses a shared
    #: NEUMANN(g != 0) and an explicit NEUMANN.
    honors_inhomogeneous_neumann: bool = False

    #: Internal: the last ``solve_fp_system``'s outflow per DIRICHLET segment, by segment name, the mass that left
    #: through it by each time level, from 0 at the first. Not a public record (#2846). None before a solve.
    _boundary_outflow: dict[str, np.ndarray] | None = None

    def __init__(
        self,
        problem: Any,
        boundary_conditions: BoundaryConditions | None = None,
        advection_scheme: AdvectionScheme = "divergence_upwind",
        *,
        linear_solve: LinearSolve | None = None,
    ) -> None:
        """
        Initialize FDM solver for Fokker-Planck equations.

        Parameters
        ----------
        problem : Any
            MFG problem definition
        boundary_conditions : BoundaryConditions | None
            The FP's own BC: here ``DIRICHLET(g)`` is a prescribed density m = g, and ``ROBIN(alpha, beta, g)`` the
            total flux J.n = (D/beta)(alpha m - g), with g = 0 an exit at a finite rate. When None, the problem's shared
            BC (`MFGProblem.get_boundary_conditions`), the one the HJB reads, and a ``DIRICHLET(g)`` there is an exit:
            absorbing, m = 0.
        advection_scheme : str
            Advection term discretization (default: "divergence_upwind").

            Scheme names:
            - "divergence_centered": div(v*m), centered flux. Mass-conservative (telescoping).
            - "divergence_upwind": div(v*m), upwind flux. Mass-conservative (telescoping). [DEFAULT]
        linear_solve : callable, optional
            ``linear_solve(A, b, x0) -> x``, an x near x0 with A x = b, for each linear system of a step. A is a
            scipy.sparse CSR matrix, and b, x0 and x have shape (N,). x0 is the density of the step before, and 0 for the
            part of a step that a FLUX wall or the datum of a ROBIN wall adds. None (default) is a direct solve, whose cost
            grows fast above two dimensions.

            What it returns is the density, so the step judges it: its L1 error is held to the step's share, by dt, of
            1e-10 of the mass, beside an allowance for rounding that grows as 1 / dx^2. An iterative method needs a relative
            tolerance below 1e-10 / Nt for that. A step that is less exact goes by `on_inner_failure`. The nodes of a
            Dirichlet wall and the repeated end of a periodic axis are set by the library. Under "divergence_centered" it is
            the error of the mass that is held to this, and the density's can be larger.
        """

        super().__init__(problem)
        require_uniform_grid(problem.geometry, "FPFDMSolver")
        self.fp_method_name = "FDM"

        # One owner for the error string: the time-stepping module's validator, which the per-step
        # assembly calls too.
        from .fp_fdm_time_stepping import _resolve_and_validate_scheme

        self.advection_scheme = _resolve_and_validate_scheme(advection_scheme)
        refuse_what_is_no_callable(linear_solve, "FPFDMSolver: linear_solve", "(A, b, x0) -> x")
        self.linear_solve = linear_solve

        # Problem dimension
        self.dimension = self._detect_dimension()

        # The FP's own BC when it was handed one, else the problem's shared BC from its one owner.
        self._own_bc = boundary_conditions is not None
        if boundary_conditions is not None:
            self.boundary_conditions = self._fp_own_bc(boundary_conditions)
        else:
            self.boundary_conditions = problem.get_boundary_conditions()

        # A BC this solver was not handed is the problem's shared one: a DIRICHLET(g) is an exit, the HJB's u = g and an
        # absorbing wall here, a NEUMANN(0) is zero flux here and a nonzero one is refused. A BC passed explicitly is
        # the FP's own: DIRICHLET(g) is m = g there, and a NEUMANN is refused above.
        if boundary_conditions is None:
            self.boundary_conditions = self._fp_view_of_shared(self.boundary_conditions)

        # Refuse here a type FP-FDM has no stencil for, rather than assemble a no-flux wall for it.
        self._validate_bc_support(self.boundary_conditions)
        # This solver wraps every axis or none, so a grid periodic on some axes only is refused here, and by every
        # assembly entry.
        _refuse_partial_periodic(self.problem.geometry, self.dimension)
        self._warned_of_a_falling_flux: list[float] = []  # the time, once this solver has said that sigma^2 m falls

    @property
    def iterates_in_a_step(self) -> bool:
        """Whether a step can miss its stop, and be recorded: its linear solve is the caller's, or it solves for the density
        that the problem's volatility reads, by an iteration."""
        if self.linear_solve is not None:
            return True
        volatility, kind = resolve_volatility_override(None, None, problem=self.problem, consumer="FPFDMSolver")
        return kind != "tensor" and reads_the_density(volatility)

    def _validate_bc_support(self, bc: Any) -> None:
        """The base checks, with a capacity-limited exit honoured on this solver's own BC.

        A ``flux_capacity`` c is accepted on a DIRICHLET segment with value 0 of the BC handed to the constructor: an
        exit on the FP's own BC, with c a finite mass per unit time per unit boundary measure, c >= 0. Which caps are
        admissible is `_refuse_an_inadmissible_cap`'s, which the step reads too. Any other BC this is asked about --
        the problem's shared one, read through ``get_boundary_conditions()`` -- keeps the base's refusal: there the
        HJB reads the exit as u = g, which with a capped FP is not an equilibrium. A BC is this solver's own when it
        is the one handed to the constructor, whatever object it is: the problem's shared BC object handed over as
        ``boundary_conditions=`` is the user's choice of an own BC, and its cap is honoured as one.
        """
        capped = [seg for seg in getattr(bc, "segments", None) or () if seg.flux_capacity is not None]
        if not capped or not (getattr(self, "_own_bc", False) and bc is getattr(self, "boundary_conditions", None)):
            super()._validate_bc_support(bc)
            return
        super(BaseFPSolver, self)._validate_bc_support(bc)
        _refuse_an_inadmissible_cap(bc)
        _refuse_a_cap_off_upwind([seg.name for seg in capped], self.advection_scheme)

    def _log_cfl_diagnostic(self, volatility: float | np.ndarray | Callable | None = None) -> None:
        """Log the diffusive CFL number, for accuracy: at INFO the first time, then at DEBUG."""
        try:
            dt = self.problem.dt
            dx = self.problem.geometry.get_grid_spacing()[0]
            volatility = volatility if volatility is not None else self.problem.volatility
            if not isinstance(volatility, (int, float)):
                return  # a per-point or callable volatility has no single diffusive CFL number
            sigma = float(volatility)
            # The diffusive CFL number uses D = sigma^2/2
            cfl_diffusive = 0.5 * sigma**2 * dt / dx**2
            if cfl_diffusive > 0.5:
                log_fn = logger.debug if getattr(self, "_cfl_logged", False) else logger.info
                log_fn(
                    "CFL diagnostic (FP FDM): diffusive=%.2f (sigma=%.3g, dt=%.3g, dx=%.3g). "
                    "Implicit scheme is stable but accuracy may degrade for CFL >> 1.",
                    cfl_diffusive,
                    sigma,
                    dt,
                    dx,
                )
                self._cfl_logged = True
        except (AttributeError, IndexError, TypeError):
            pass  # Not enough info to compute the CFL number

    def build_advection_operator(self, U: np.ndarray) -> sparse.csr_matrix:
        """This solver's own advection operator at ``U``, for checking it against the HJB linearisation.

        It equals the transpose of `HJBFDMSolver.build_linearized_operator` on the interior for the default schemes,
        ``divergence_upwind`` and ``engquist_osher``.

        The operator is the advection block alone: the same per-node stencil this solver's `advection_scheme` uses in
        `solve_timestep_full_nd` -- `_INTERIOR_HANDLERS[scheme]` -- evaluated with ``dt -> infinity`` so the ``1/dt``
        diagonal drops out and ``sigma = 0`` so the diffusion block does.

        **Rows.** Only the nodes this scheme assembles through its INTERIOR stencil: strictly interior nodes always,
        and a periodic wall, which dispatches the same way. A no-flux or Dirichlet wall is left empty:
        `build_linearized_operator` zeroes its wall rows, so a comparison drops them.

        There is no ``time`` parameter: the interior handlers read no time, while `build_linearized_operator` takes
        one, for a time-dependent boundary.

        Args:
            U: Value function at one time level, grid-shaped or flat.

        Returns:
            Sparse operator, ``(N, N)`` over the flattened grid, with unassembled rows empty.

        Raises:
            NotImplementedError: If this solver's `advection_scheme` has no interior handler.
        """
        from .fp_fdm_time_stepping import _INTERIOR_HANDLERS

        handler = _INTERIOR_HANDLERS.get(self.advection_scheme)
        if handler is None:
            raise NotImplementedError(
                f"advection_scheme={self.advection_scheme!r} has no interior stencil to build an operator from "
                f"(#2338). Known: {sorted(_INTERIOR_HANDLERS)}."
            )
        geometry = cast("CartesianGrid", self.problem.geometry)  # refused otherwise when the solver was built
        shape = tuple(geometry.get_grid_shape())
        spacing = tuple(geometry.get_grid_spacing())
        ndim = len(shape)
        total = int(np.prod(shape))
        u_flat = np.asarray(U, dtype=float).ravel()
        # The drift coefficient c in alpha* = -c grad(U) is the Hamiltonian's, the one the time stepping reads. It
        # refuses a Hamiltonian whose drift is not -c grad(U).
        coupling_coefficient = fp_drift_coefficient(self.problem, context="FPFDMSolver.build_advection_operator")
        # The BC the constructor resolved, which every assembly call passes, and not the geometry's own, which can
        # differ.
        boundary_conditions = self.boundary_conditions
        _refuse_partial_periodic(geometry, ndim)
        if not isinstance(boundary_conditions, BoundaryConditions):
            raise TypeError(  # an object FP-FDM cannot honour
                f"Unsupported boundary_conditions type: {type(boundary_conditions).__name__}. "
                "Expected BoundaryConditions from mfgarchon.geometry.boundary."
            )
        periodic = bool(wrapped_axes(boundary_conditions, geometry))

        rows: list[int] = []
        cols: list[int] = []
        values: list[float] = []
        for flat_idx in range(total):
            multi_idx = tuple(int(i) for i in np.unravel_index(flat_idx, shape))
            interior = all(0 < i < n - 1 for i, n in zip(multi_idx, shape, strict=True))
            if not (interior or periodic):
                continue
            handler(
                rows, cols, values, flat_idx, multi_idx, shape, ndim,
                _NO_TIME_DERIVATIVE, (0.0,) * ndim, coupling_coefficient, spacing, u_flat, geometry, boundary_conditions,
            )  # fmt: skip
        return sparse.coo_matrix((values, (rows, cols)), shape=(total, total)).tocsr()

    def prescribed_density(self, level: int) -> tuple[np.ndarray, np.ndarray] | None:
        """The density the implicit step holds at level ``level``: its Dirichlet rows' nodes and values at t_level, read
        by `prescribed_nodes_and_values`, the function the step's right-hand side reads them with. On the problem's
        shared BC a Dirichlet face is an absorbing exit, 0; on the solver's own DIRICHLET(g), g. None when the step
        holds no node. A capped exit's node is not named: the step holds it at 0 only while its outflow stays under
        the cap, so each step's active set decides its row, by `_capped_exit_nodes`, the read the step makes."""
        geometry = self.problem.geometry
        shape = tuple(geometry.get_grid_shape())
        nodes, values = prescribed_nodes_and_values(self.boundary_conditions, shape, geometry, level * self.problem.dt)
        capped: dict[int, Any] = {}
        if nodes and any(
            seg.flux_capacity is not None for seg in getattr(self.boundary_conditions, "segments", None) or ()
        ):
            # Each node was read through `_grid_axes`, which takes only a CartesianGrid, the class that declares the
            # spacing.
            spacing = tuple(cast("CartesianGrid", geometry).get_grid_spacing())
            capped = _capped_exit_nodes(self.boundary_conditions, nodes, shape, geometry, spacing)
        held = [(node, value) for node, value in zip(nodes, values, strict=True) if node not in capped]
        if not held:
            return None
        return np.asarray([n for n, _ in held], dtype=np.intp), np.asarray([v for _, v in held], dtype=np.float64)

    def solve_fp_system(
        self,
        M_initial: np.ndarray | None = None,
        drift_field: np.ndarray | Callable | None = None,
        volatility: float | np.ndarray | Callable | None = None,
        show_progress: bool | None = None,
        progress_callback: Callable[[int], None] | None = None,
        *,
        # The value function U, from which the solver forms alpha = -c*grad(U). drift_field is the velocity alpha*.
        potential_field: np.ndarray | None = None,
        # MMS verification support
        source_term: Callable | None = None,
        volatility_kind: str | None = None,
    ) -> np.ndarray:
        """
        Solve FP system forward in time with general drift and diffusion support.

        Parameters
        ----------
        M_initial : np.ndarray
            Initial density m₀(x). Shape: (Nx,) for 1D or (N1, N2, ...) for nD, where each Ni is a POINT count from
            `TensorProductGrid.Nx_points`
        drift_field : np.ndarray or callable, optional
            Drift velocity specification:
            - None: Zero drift (pure diffusion)
            - np.ndarray: Drift velocity α*(t,x), shape (Nt+1, d, N1, N2, ...) for nD, and for 1D (Nt+1, Nx) or
              (Nt+1, faces). Entry i along axis d is the velocity through the face between nodes i and i+1. Read by
              "divergence_upwind" where the volatility is no tensor or a constant diagonal one; otherwise
              one that is not 0 is refused.
              Caller computes α* = -∂_p H(x, ∇U, m) for their Hamiltonian:
                * Quadratic H = (1/2)|p|²: α* = -∇U
                * L1 control H = |p|: α* = -sign(∇U)
                * Quartic H = (1/4)|p|⁴: α* = -sign(∇U) |∇U|^(1/3)
                * Custom H: Any function of ∇U
            - Callable: Custom drift function α(t, x, m) -> drift_vector
              Signature: (t: float, x_coords: list, m: ndarray) -> ndarray, at the nodes: shape (d, N1, N2, ...),
              for 1D (Nx,) or a number too. It takes "divergence_upwind".
            Default: None
        potential_field : np.ndarray, optional
            The value function u(t,x), shape (Nt+1, Nx) for 1D or (Nt+1, N1, N2, ...) for nD, from which the solver
            forms the drift -c ∇u. An array of another shape, here or above, is refused.
        volatility : float, np.ndarray, or callable, optional
            The SDE volatility, read by its declared kind:
            - None: Use problem.volatility, with the problem's kind
            - float: Constant isotropic volatility σ → D = σ²/2
            - array, volatility_kind="field": one σ per point, spatial or (Nt+1, *grid)
            - array, volatility_kind="tensor": a (d, k) Σ → D = ΣΣᵀ/2, constant or (*grid, d, k). A constant
              diagonal one is stepped implicitly as a float is, unless the drift is a callable. Any other is stepped by
              forward Euler, which refuses a time step past its stability limit.
            - Callable: σ(t, x, m) read per point; with volatility_kind="tensor", Σ(t, x, m). A σ that names m is read at
              the density the step solves for, or with a callable drift_field at the density after the step's diffusion
              half. That takes an iteration in each step (`on_inner_failure` says what a step that does not end does),
              which also reads σ a little above and below the densities it passes. A Σ is read at the density its
              explicit step starts from, and its step limit counts that it reads m. Where σ² m falls as m grows, the
              equation is a backward diffusion, and the solver warns once.
            An array without a kind is refused; a per-axis (σ₀, σ₁) is np.diag of it, as a tensor.
            Default: None
        volatility_kind : str, optional
            "field" or "tensor" for an array volatility; "tensor" for a tensor-valued callable.
        show_progress : bool
            Whether to show progress bar

        Returns
        -------
        np.ndarray
            Density evolution. Shape: (Nt+1, Nx) for 1D or (Nt+1, N1, N2, ...) for nD.

        Examples
        --------
        Pure diffusion (heat equation):
        >>> M = solver.solve_fp_system(m0)

        MFG optimal control:
        >>> drift = -problem.compute_gradient(U_hjb) / problem.control_cost
        >>> M = solver.solve_fp_system(m0, drift_field=drift)

        Custom volatility coefficient:
        >>> M = solver.solve_fp_system(m0, drift_field=drift, volatility=0.5)

        Spatially varying volatility (higher at boundaries):
        >>> Nx = problem.geometry.get_grid_shape()[0]
        >>> x_grid = np.linspace(0, 1, Nx)
        >>> volatility_array = 0.1 + 0.2 * np.abs(x_grid - 0.5)
        >>> M = solver.solve_fp_system(m0, drift_field=drift, volatility=volatility_array, volatility_kind="field")

        Spatiotemporal volatility (time and space dependent):
        >>> Nt, Nx = problem.Nt + 1, problem.geometry.get_grid_shape()[0]
        >>> sigma = np.zeros((Nt, Nx))
        >>> for t in range(Nt):
        ...     sigma[t, :] = 0.1 * (1 + 0.5 * t / Nt)  # Increasing over time
        >>> M = solver.solve_fp_system(m0, drift_field=drift, volatility=sigma, volatility_kind="field")

        State-dependent volatility (porous medium equation):
        >>> def porous_medium(t, x, m):
        ...     return 0.1 * m  # Volatility proportional to density
        >>> M = solver.solve_fp_system(m0, volatility=porous_medium)

        Density-dependent volatility with drift:
        >>> def crowd_diffusion(t, x, m):
        ...     return 0.05 + 0.15 * m / (1 + m)  # Higher volatility in crowds
        >>> M = solver.solve_fp_system(m0, drift_field=drift, volatility=crowd_diffusion)

        Pure advection (zero volatility):
        >>> M = solver.solve_fp_system(m0, drift_field=drift, volatility=0.0)

        Anisotropic volatility:
        >>> # Diagonal volatility: faster horizontal diffusion
        >>> Sigma = np.diag([0.2, 0.05])  # σ_x=0.2, σ_y=0.05 → D = diag(0.02, 0.00125)
        >>> M = solver.solve_fp_system(m0, drift_field=drift, volatility=Sigma, volatility_kind="tensor")

        Full tensor with cross-diffusion:
        >>> # 2x2 symmetric tensor
        >>> Sigma = np.array([[0.2, 0.05], [0.05, 0.1]])
        >>> M = solver.solve_fp_system(m0, drift_field=drift, volatility=Sigma, volatility_kind="tensor")

        State-dependent tensor diffusion:
        >>> def anisotropic_crowd(t, x, m):
        ...     Sigma = np.zeros((*np.shape(m), 2, 2))
        ...     Sigma[..., 0, 0] = 0.2
        ...     Sigma[..., 1, 1] = 0.05 * (1 + m / (1 + m))  # More perpendicular diffusion in crowds
        ...     return Sigma
        >>> M = solver.solve_fp_system(m0, volatility=anisotropic_crowd, volatility_kind="tensor")

        Non-quadratic Hamiltonians:

        Quadratic control (H = (1/2)|p|²):
        >>> U_hjb = hjb_solver.solve(M_density)
        >>> grad_U = problem.compute_gradient(U_hjb)
        >>> alpha_quadratic = -grad_U  # α* = -∇U for quadratic H
        >>> M = solver.solve_fp_system(m0, drift_field=alpha_quadratic)

        L1 control cost (H = |p|, minimal fuel):
        >>> U_hjb = hjb_solver.solve_hjb_L1(M_density)
        >>> grad_U = problem.compute_gradient(U_hjb)
        >>> alpha_L1 = -np.sign(grad_U)  # α* = -sign(∇U) for L1 H
        >>> M = solver.solve_fp_system(m0, drift_field=alpha_L1)

        Quartic control cost (H = (1/4)|p|⁴):
        >>> U_hjb = hjb_solver.solve_hjb_quartic(M_density)
        >>> grad_U = problem.compute_gradient(U_hjb)
        >>> alpha_quartic = -np.sign(grad_U) * np.abs(grad_U) ** (1/3)  # α* = -(∇U)^(1/3)
        >>> M = solver.solve_fp_system(m0, drift_field=alpha_quartic)
        """
        self._begin_inner_solve_record()
        # The solution's row handed at the door, its initial density, is read before any work as the step will hold it,
        # and refused here if it is not finite: level 0 is that density at every node, a Dirichlet wall's included, and
        # an uncapped exit lets that content out in the first step. Every other array is judged by the step that reads
        # it.
        refuse_a_non_finite_read(
            f"{type(self).__name__}.solve_fp_system",
            "its door",
            {"M_initial": None if M_initial is None else initial_density_as_held(M_initial)},
        )
        # Validate required parameter
        if M_initial is None:
            raise ValueError("M_initial is required")

        # The volatility and its kind, resolved once for every route below.
        volatility, volatility_kind = resolve_volatility_override(
            volatility, volatility_kind, problem=self.problem, consumer="FPFDMSolver.solve_fp_system"
        )

        # drift_field carries the velocity alpha*, potential_field the value function U, from which this solver forms
        # alpha = -c*grad(U). Passing both is ambiguous, so it is refused.
        if potential_field is not None:
            if drift_field is not None:
                raise ValueError(
                    "Cannot specify both drift_field and potential_field: they are different "
                    "objects, not two names for one. drift_field is the velocity alpha*; "
                    "potential_field is the value function U, from which this solver forms "
                    "alpha = -c*grad(U) itself, c = 1/lambda from the Hamiltonian. Pass whichever you have."
                )
            # The value function U
            effective_U = potential_field
        elif drift_field is not None:
            # The velocity α*(t,x)
            if isinstance(drift_field, np.ndarray):
                effective_U = None  # Not needed when velocity is provided directly
            elif callable(drift_field):
                # A callable drift
                return _solve_fp_nd_full_system(
                    m_initial_condition=M_initial,
                    U_solution_for_drift=None,
                    problem=self.problem,
                    boundary_conditions=self.boundary_conditions,
                    show_progress=show_progress,
                    backend=self.backend,
                    volatility=volatility,
                    volatility_kind=volatility_kind,
                    drift_field=drift_field,  # callable velocity → internal drift_field
                    advection_scheme=self.advection_scheme,
                    progress_callback=progress_callback,
                    source_term=source_term,
                    outflow=self._fresh_outflow_record(),
                    on_inner_failure=self.on_inner_failure,
                    inner_failures=self._inner_solve_failures,
                    warned_of_a_falling_flux=self._warned_of_a_falling_flux,
                    linear_solve=self.linear_solve,
                )
            else:
                raise TypeError(f"drift_field must be np.ndarray or Callable, got {type(drift_field)}")
        else:
            # No drift: a zero U
            try:
                Nt = self.problem.Nt + 1
            except AttributeError as e:
                raise ValueError("Cannot infer time steps. Ensure problem has Nt attribute.") from e

            # Create zero U field with appropriate shape
            if self.dimension == 1:
                Nx_val = getattr(self.problem, "Nx", None)
                Nx = Nx_val + 1 if Nx_val is not None else self.problem.geometry.get_grid_shape()[0]
                effective_U = np.zeros((Nt, Nx))
            else:
                grid_shape = self.problem.geometry.get_grid_shape()
                effective_U = np.zeros((Nt, *grid_shape))

        # The kind decides the route.
        is_tensor = volatility_kind == "tensor"
        effective_sigma: float | np.ndarray | Callable = volatility

        self._log_cfl_diagnostic(volatility)

        # drift_field is a velocity array when effective_U is None
        _internal_velocity = drift_field if (effective_U is None and isinstance(drift_field, np.ndarray)) else None
        # No drift was handed: the zero U above forms none, so no drift coefficient is asked for.
        drift_free = potential_field is None and drift_field is None

        # Route tensor volatility to tensor path
        if is_tensor:
            if self.dimension == 1:
                raise NotImplementedError(
                    "Anisotropic volatility not yet implemented for 1D problems. Use a scalar or field volatility for 1D."
                )
            # Route to nD solver with tensor volatility
            return _solve_fp_nd_full_system(
                m_initial_condition=M_initial,
                U_solution_for_drift=effective_U,
                problem=self.problem,
                boundary_conditions=self.boundary_conditions,
                show_progress=show_progress,
                backend=self.backend,
                volatility=effective_sigma,
                volatility_kind="tensor",
                advection_scheme=self.advection_scheme,
                progress_callback=progress_callback,
                source_term=source_term,
                velocity_field=_internal_velocity,
                drift_free=drift_free,
                outflow=self._fresh_outflow_record(),
                on_inner_failure=self.on_inner_failure,
                inner_failures=self._inner_solve_failures,
                warned_of_a_falling_flux=self._warned_of_a_falling_flux,
                linear_solve=self.linear_solve,
            )

        return _solve_fp_nd_full_system(
            m_initial_condition=M_initial,
            U_solution_for_drift=effective_U,
            problem=self.problem,
            boundary_conditions=self.boundary_conditions,
            show_progress=show_progress,
            backend=self.backend,
            volatility=effective_sigma,
            volatility_kind=volatility_kind,
            advection_scheme=self.advection_scheme,
            progress_callback=progress_callback,
            source_term=source_term,
            velocity_field=_internal_velocity,
            drift_free=drift_free,
            outflow=self._fresh_outflow_record(),
            on_inner_failure=self.on_inner_failure,
            inner_failures=self._inner_solve_failures,
            warned_of_a_falling_flux=self._warned_of_a_falling_flux,
            linear_solve=self.linear_solve,
        )

    def _fresh_outflow_record(self) -> dict[str, np.ndarray]:
        """A new ``_boundary_outflow`` for the solve about to run, filled by the implicit step."""
        self._boundary_outflow = {}
        return self._boundary_outflow
