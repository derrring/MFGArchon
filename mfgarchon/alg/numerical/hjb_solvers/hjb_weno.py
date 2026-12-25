"""
WENO Family HJB Solvers for Mean Field Games

Parameter names follow docs/user/CONVENTIONS.md § Solver method surface.

This module implements the complete family of WENO (Weighted Essentially Non-Oscillatory)
schemes for solving Hamilton-Jacobi-Bellman equations in Mean Field Games.

Available WENO Variants:
- WENO5: Standard fifth-order WENO scheme (Jiang & Shu, 1996)
- WENO-Z: Enhanced WENO with τ-based weight modification (Borges et al., 2008)
- WENO-M: Mapped WENO for better performance near critical points
- WENO-JS: Original Jiang-Shu formulation with classic weights

Mathematical Framework:
    ∂u/∂t + H(x, ∇u, m(t,x)) - (σ²/2)Δu = 0

Each WENO variant provides:
- Fifth-order spatial accuracy in smooth regions
- Non-oscillatory behavior near discontinuities
- Different weight calculation strategies for various trade-offs
- TVD-RK3 or explicit Euler time integration

Key Features:
- Unified interface for all WENO variants
- Easy switching between methods for benchmarking
- Optimized stencil operations
- Comprehensive parameter validation
- Academic-quality implementation with references

References:
- Jiang & Shu (1996): Efficient Implementation of WENO Schemes
- Borges et al. (2008): An improved weighted essentially non-oscillatory scheme
- Henrick et al. (2005): Mapped weighted essentially non-oscillatory schemes
- Shu & Osher (1988): Efficient implementation of essentially non-oscillatory schemes
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

from mfgarchon.core.hamiltonian import checked_control
from mfgarchon.geometry.boundary.applicator_fdm import PreallocatedGhostBuffer
from mfgarchon.geometry.boundary.types import BCType
from mfgarchon.operators.differential.constructors import require_uniform_grid
from mfgarchon.types.callable_protocols import evaluate_solver_source
from mfgarchon.utils.non_finite_read import refuse_a_non_finite_read
from mfgarchon.utils.numerical.volatility import diffusion_from_volatility
from mfgarchon.utils.pde_coefficients import resolve_volatility_override, scalar_volatility

from .base_hjb import BaseHJBSolver
from .h_eval import eval_dH_dp_batch, eval_H_batch

if TYPE_CHECKING:
    from collections.abc import Callable

    from mfgarchon.core.mfg_problem import MFGProblem

WenoVariant = Literal["weno5", "weno-z", "weno-m", "weno-js"]

# The largest `cfl_number` and `diffusion_stability_factor` the step uses. They hold in every dimension, because the
# step bound adds the rates of the axes (`_stable_step`, #3174).
_CFL_CAP: float = 0.5
_DIFFUSION_CAP: float = 0.25
# How far past the bound of a later stage a sub-step may reach before it is redone. The caps leave this room: at twice
# the bound the advection number is at most 1 and the diffusion number sigma^2 dt / h^2 at most 1/2, where the explicit
# step is still stable.
_REDO_FACTOR: float = 2.0


class HJBWENOSolver(BaseHJBSolver):
    """
    Unified WENO family solver for Hamilton-Jacobi-Bellman equations.

    This solver provides access to the complete family of WENO schemes through
    a single interface. Users can select the variant most appropriate for their
    problem characteristics and performance requirements.

    WENO Variants:
    - "weno5": Standard WENO5 (balanced performance, widely used)
    - "weno-z": Enhanced resolution, reduced dissipation
    - "weno-m": Better critical point handling, mapped weights
    - "weno-js": Original formulation, maximum stability

    Mathematical Approach:
    1. WENO spatial reconstruction with variant-specific weights
    2. Central differences for diffusion term -(σ²/2)Δu
    3. TVD-RK3 or explicit Euler time integration
    4. One unsplit step in every dimension (#3174): each stage reads H once per node, at the full gradient, the node's
       coordinates and the stage's time, with a Lax-Friedrichs term per axis

    The Lax-Friedrichs speed of an axis, which also bounds the step, is the largest ``|dH/dp_d|`` over the nodes, read
    at the left- and at the right-biased gradient. For an H that is convex in p and a sum over the axes, the two bound
    the speed at every gradient between them. For another H they need not. On smooth data with little diffusion, the
    dissipation of reading it at both rather than at their mean costs up to 9% more error on the cases measured (#3174).

    The scheme is not monotone. With no potential, u should stay between the extremes of u_T. On data the grid does not
    resolve, such as values that vary from node to node or a kink, it can leave them. A smaller step does not help; a grid
    that resolves the data does (measured, #3174). At no-flux walls the excess on such data is larger, up to several times
    their range, because the ghost fill extrapolates them (#3175).

    Performance Guide:
    - Use "weno5" for general problems and benchmarking
    - Use "weno-z" for problems requiring high resolution
    - Use "weno-m" for critical points and smooth solutions
    - Use "weno-js" for maximum stability requirements

    Geometry:
        A `CartesianGrid` with uniform spacing (`TensorProductGrid`); any other is refused at construction.
    """

    # Scheme family trait for duality validation (Issue #580)
    from mfgarchon.alg.base_solver import SchemeFamily

    _scheme_family = SchemeFamily.FDM  # WENO is FDM variant

    # BoundaryCapable protocol (Issue #1456 / #1562): WENO5 ghost buffers handle Neumann / no-flux /
    # periodic. DIRICHLET is NOT faithfully supported and is dropped here (Issue #1562): the ghost
    # fill writes only ghost cells and the solve loop evolves the boundary node from the PDE RHS
    # without pinning it to g, so Dirichlet is only weakly enforced (~O(h^1.5), not machine-zero /
    # 5th order) and IC/BC-inconsistent data blows the degree-5 Vandermonde ghost to NaN. Robin,
    # Reflecting and Extrapolation are likewise unsupported. All fail loud rather than silently
    # mis-enforcing. (Strong boundary-node enforcement is a follow-up before re-declaring Dirichlet.)
    # A periodic axis is the geometry's, not a BC type (#3125).
    _SUPPORTED_BC_TYPES: frozenset = frozenset({BCType.NEUMANN, BCType.NO_FLUX})

    def __init__(
        self,
        problem: MFGProblem,
        weno_variant: WenoVariant = "weno5",
        cfl_number: float = 0.3,
        diffusion_stability_factor: float = 0.25,
        weno_epsilon: float = 1e-6,
        weno_z_parameter: float = 1.0,
        weno_m_parameter: float = 1.0,
        time_integration: str = "tvd_rk3",
        max_substeps: int = 10000,
    ):
        """
        Initialize WENO family HJB solver with multi-dimensional support.

        Args:
            problem: MFG problem instance (1D, 2D, 3D, or high-dimensional)
            weno_variant: WENO scheme variant ("weno5", "weno-z", "weno-m", "weno-js")
            cfl_number: CFL number for advection terms (typically 0.1-0.5). The step uses at most 0.5
            diffusion_stability_factor: Stability factor for diffusion (typically 0.25). The step uses at most 0.25
            weno_epsilon: WENO smoothness parameter (typically 1e-6)
            weno_z_parameter: WENO-Z τ parameter for enhanced resolution (typically 1.0)
            weno_m_parameter: WENO-M mapping parameter for critical points (typically 1.0)
            time_integration: Time integration scheme ("tvd_rk3", "explicit_euler")
            max_substeps: Safety cap on CFL/diffusion-stable sub-steps per backward time
                interval (Issue #1180). Each interval is sub-stepped until the full ``dt``
                is covered; the solve fails loud if this cap is hit (mirrors the
                semi-Lagrangian solver). Generous default; raise only for extreme
                diffusion/CFL ratios.
        """
        super().__init__(problem)
        require_uniform_grid(problem.geometry, "HJBWENOSolver")

        # Validate WENO variant
        if weno_variant not in ["weno5", "weno-z", "weno-m", "weno-js"]:
            raise ValueError(f"Unknown WENO variant: {weno_variant}")

        self.weno_variant = weno_variant

        # Detect problem dimension
        self.dimension = self._detect_problem_dimension()
        # The one read of the problem's volatility: this solver uses one scalar throughout (#2376).
        self._volatility = scalar_volatility(problem.volatility, consumer="HJBWENOSolver")
        self.hjb_method_name = f"{self.dimension}D-WENO-{weno_variant.upper()}"

        # Store raw parameters for validation, then cap them
        self.cfl_number = cfl_number
        self.diffusion_stability_factor = diffusion_stability_factor
        self.weno_epsilon = weno_epsilon
        self.weno_z_parameter = weno_z_parameter
        self.weno_m_parameter = weno_m_parameter
        self.time_integration = time_integration
        self.max_substeps = max_substeps

        self._validate_parameters()
        self.cfl_number = min(cfl_number, _CFL_CAP)
        self.diffusion_stability_factor = min(diffusion_stability_factor, _DIFFUSION_CAP)

        # Setup dimension-specific grid information
        self._setup_dimensional_grid()

        # Setup ghost cell buffer for boundary handling (composition pattern)
        # WENO5 requires 2 ghost cells on each side for the 5-point stencil
        self._setup_ghost_buffer()

        # Setup WENO coefficients (shared across variants)
        self._setup_weno_coefficients()

    def _validate_parameters(self) -> None:
        """Validate all solver parameters."""
        if not 0 < self.cfl_number <= 1.0:
            raise ValueError(f"CFL number must be in (0,1], got {self.cfl_number}")
        if not 0 < self.diffusion_stability_factor <= 0.5:
            raise ValueError(f"Diffusion stability factor must be in (0,0.5], got {self.diffusion_stability_factor}")
        if self.weno_epsilon <= 0:
            raise ValueError(f"WENO epsilon must be positive, got {self.weno_epsilon}")
        if self.weno_z_parameter <= 0:
            raise ValueError(f"WENO-Z parameter must be positive, got {self.weno_z_parameter}")
        if self.weno_m_parameter <= 0:
            raise ValueError(f"WENO-M parameter must be positive, got {self.weno_m_parameter}")
        # Issue #1426: weno_m_parameter is validated and stored but never applied in the WENO-M
        # mapping. Fail loud on a non-default value rather than silently ignoring it.
        if self.weno_m_parameter != 1.0:
            raise NotImplementedError(
                f"weno_m_parameter={self.weno_m_parameter} is not implemented (Issue #1426): it is stored "
                f"but never applied in the WENO-M mapping. Only the default 1.0 is supported."
            )

    def _detect_problem_dimension(self) -> int:
        """Detect spatial dimension from geometry (unified interface, NO hasattr)."""
        # Primary: geometry.dimension (standard for all modern problems)
        try:
            return self.problem.geometry.dimension
        except AttributeError:
            pass

        # Fallback: problem.dimension attribute
        try:
            return self.problem.dimension
        except AttributeError:
            pass

        raise ValueError(
            "Cannot determine problem dimension. Ensure problem has 'geometry' with 'dimension' attribute."
        )

    def _setup_dimensional_grid(self) -> None:
        """Setup grid information from geometry (standard interface, NO hasattr)."""
        # Use standard geometry interface - all modern problems support this
        geometry = self.problem.geometry
        self.num_grid_points = list(geometry.get_grid_shape())
        self.grid_spacing = list(geometry.get_grid_spacing())
        self._nodes = np.asarray(geometry.get_spatial_grid())

    def _setup_ghost_buffer(self) -> None:
        """
        Setup ghost cell buffer for boundary handling with high-order accuracy.

        HJ-WENO5 requires:
        - ghost_depth=3: 3 ghost cells on each side for the one-sided derivative
          stencils p_minus / p_plus (undivided differences over i-3 to i+3, #1200)
        - order=5: High-order polynomial extrapolation for O(h^5) boundary accuracy

        Issue #576: Unified ghost node architecture enables WENO5 to achieve
        true 5th-order convergence at boundaries via Vandermonde extrapolation.

        Uses composition pattern: the solver holds a PreallocatedGhostBuffer
        component rather than inheriting from a BoundaryAwareSolver base class.
        """
        # Ghost depth for the Osher-Shu HJ-WENO5 one-sided derivative stencil.
        # Reconstructing p_minus / p_plus at an interior node needs the undivided
        # differences spanning u_{i-3} .. u_{i+3} (Issue #1200), i.e. 3 ghost cells
        # per side -- not 2. (2 sufficed only for the previous, incorrect, value-
        # interface reconstruction.)
        self.ghost_depth = 3

        # Reconstruction order: 5th-order accuracy at boundaries
        # Issue #576: Uses polynomial extrapolation (not simple reflection)
        self.ghost_order = 5

        # The problem's BC, from its one owner (#2530); a problem with none is refused there by name
        bc = self._get_boundary_conditions()
        # Issue #1456: fail loud now if the resolved BC requests a type WENO cannot honor
        # (Robin / Reflecting / Extrapolation), instead of silently reflecting/degrading it in the
        # ghost path.
        self._validate_bc_support(bc)

        # Build domain bounds from grid information
        domain_bounds = self._get_domain_bounds()

        # Single nD ghost buffer for every dimension. update_ghosts() fills ghosts
        # on all axes; each axis' derivatives read the BC-correct line along their
        # axis from the padded buffer (Issue #1200 -- replaces the former
        # per-dimension special-casing and the multi-D None placeholder).
        self.ghost_buffer = PreallocatedGhostBuffer(
            interior_shape=tuple(self.num_grid_points),
            boundary_conditions=bc,
            domain_bounds=domain_bounds,
            ghost_depth=self.ghost_depth,
            order=self.ghost_order,  # High-order ghost cells for WENO5
            # The owner decides a placement on the grid this solve holds (#2512 B1), and the grid's periodic axes wrap
            # (#3125).
            geometry=self.problem.geometry,
        )

    def _get_boundary_conditions(self):
        """The BC this solver solves with: ``BaseMFGSolver.get_boundary_conditions()``, the problem's from its one
        owner (#2530). On the grids WENO runs on the owner answers a BC or refuses by name, so there is no ``None``
        for the ghost buffer to meet (Issue #1429 replaced a private copy of the resolution chain here).
        """
        return self.get_boundary_conditions()

    def _get_domain_bounds(self) -> np.ndarray:
        """Get domain bounds from problem/geometry (NO hasattr per CLAUDE.md)."""
        # Priority 1: uniform get_bounds() accessor (Issue #1056). Returns (mins, maxs); rebuild
        # the (d, 2) ndarray contract this method promises. np.array(geometry.bounds) gave the
        # same (d, 2) for grid/rectangle but raised for geometries lacking the ad-hoc .bounds.
        try:
            mins, maxs = self.problem.geometry.get_bounds()
            return np.column_stack([mins, maxs])
        except AttributeError:
            pass

        # Priority 2: Try legacy problem attributes with defaults
        bounds = []
        for d in range(self.dimension):
            if d == 0:
                x_min = getattr(self.problem, "x_min", 0.0)
                x_max = getattr(self.problem, "x_max", 1.0)
                bounds.append([x_min, x_max])
            elif d == 1:
                y_min = getattr(self.problem, "y_min", 0.0)
                y_max = getattr(self.problem, "y_max", 1.0)
                bounds.append([y_min, y_max])
            elif d == 2:
                z_min = getattr(self.problem, "z_min", 0.0)
                z_max = getattr(self.problem, "z_max", 1.0)
                bounds.append([z_min, z_max])
            else:
                bounds.append([0.0, 1.0])  # Default unit interval

        return np.array(bounds)

    def _setup_weno_coefficients(self) -> None:
        """Setup WENO reconstruction coefficients (shared across variants)."""
        # Optimal linear weights
        self.d_plus = np.array([3 / 10, 3 / 5, 1 / 10])  # d₀, d₁, d₂ for positive reconstruction
        self.d_minus = np.array([1 / 10, 3 / 5, 3 / 10])  # d₀, d₁, d₂ for negative reconstruction

        # Stencil coefficients for polynomial reconstruction
        # Positive reconstruction coefficients (left-to-right bias)
        self.c_plus = np.array(
            [
                [1 / 3, -7 / 6, 11 / 6],  # S₀: u_{i-2}, u_{i-1}, u_i
                [-1 / 6, 5 / 6, 1 / 3],  # S₁: u_{i-1}, u_i, u_{i+1}
                [1 / 3, 5 / 6, -1 / 6],  # S₂: u_i, u_{i+1}, u_{i+2}
            ]
        )

        # Negative reconstruction coefficients (right-to-left bias).
        # Each row is dotted (in _weno_reconstruction) against the reversed
        # sub-stencil slice, so the value ordering below matches that dot:
        # the k-th comment lists values in the same order as the coefficients.
        self.c_minus = np.array(
            [
                [-1 / 6, 5 / 6, 1 / 3],  # S₀: u_i, u_{i-1}, u_{i-2}
                [1 / 3, 5 / 6, -1 / 6],  # S₁: u_{i+1}, u_i, u_{i-1}
                [1 / 3, -7 / 6, 11 / 6],  # S₂: u_{i+2}, u_{i+1}, u_i
            ]
        )

    def _compute_weno_weights(self, values: np.ndarray, i: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute WENO weights using the selected variant.

        Args:
            values: Array of function values
            i: Grid point index

        Returns:
            (w_plus, w_minus): WENO weights for upwind and downwind reconstruction
        """
        # Extract safe stencil values
        n = len(values)
        i_safe = max(2, min(i, n - 3))  # Ensure valid 5-point stencil
        u = values[i_safe - 2 : i_safe + 3]  # 5-point stencil: u_{i-2} to u_{i+2}

        # Compute smoothness indicators (same for all variants)
        beta = self._compute_smoothness_indicators(u)

        # Select weight calculation based on variant
        if self.weno_variant == "weno5" or self.weno_variant == "weno-js":
            w_plus = self._compute_classic_weights(beta, self.d_plus)
            w_minus = self._compute_classic_weights(beta[::-1], self.d_minus)
        elif self.weno_variant == "weno-z":
            tau = self._compute_tau_indicator(u)
            w_plus = self._compute_z_weights(beta, tau, self.d_plus)
            w_minus = self._compute_z_weights(beta[::-1], tau, self.d_minus)
        elif self.weno_variant == "weno-m":
            w_plus = self._compute_mapped_weights(beta, self.d_plus)
            w_minus = self._compute_mapped_weights(beta[::-1], self.d_minus)
        else:
            raise ValueError(f"Unknown WENO variant: {self.weno_variant}")

        return w_plus, w_minus

    def _compute_smoothness_indicators(self, u: np.ndarray) -> np.ndarray:
        """
        Compute WENO smoothness indicators β for 3-point sub-stencils.

        Args:
            u: 5-point stencil values [u_{i-2}, u_{i-1}, u_i, u_{i+1}, u_{i+2}]

        Returns:
            β: Array of 3 smoothness indicators [β₀, β₁, β₂]
        """
        # Sub-stencil S₀: u_{i-2}, u_{i-1}, u_i
        beta_0 = (13 / 12) * (u[0] - 2 * u[1] + u[2]) ** 2 + (1 / 4) * (u[0] - 4 * u[1] + 3 * u[2]) ** 2

        # Sub-stencil S₁: u_{i-1}, u_i, u_{i+1}
        beta_1 = (13 / 12) * (u[1] - 2 * u[2] + u[3]) ** 2 + (1 / 4) * (u[1] - u[3]) ** 2

        # Sub-stencil S₂: u_i, u_{i+1}, u_{i+2}
        beta_2 = (13 / 12) * (u[2] - 2 * u[3] + u[4]) ** 2 + (1 / 4) * (3 * u[2] - 4 * u[3] + u[4]) ** 2

        return np.array([beta_0, beta_1, beta_2])

    def _compute_classic_weights(self, beta: np.ndarray, d: np.ndarray) -> np.ndarray:
        """
        Compute classic WENO5/WENO-JS weights.

        Args:
            beta: Smoothness indicators [β₀, β₁, β₂]
            d: Linear weights [d₀, d₁, d₂]

        Returns:
            w: Classic WENO nonlinear weights [w₀, w₁, w₂]
        """
        # Classic WENO weight formula
        alpha = d / (self.weno_epsilon + beta) ** 2
        w = alpha / np.sum(alpha)
        return w

    def _compute_tau_indicator(self, u: np.ndarray) -> float:
        """
        Compute global smoothness indicator τ for WENO-Z scheme.

        Args:
            u: 5-point stencil values [u_{i-2}, u_{i-1}, u_i, u_{i+1}, u_{i+2}]

        Returns:
            τ: Global smoothness indicator
        """
        # WENO-Z τ₅ indicator using 4th-order differences
        tau = abs(u[0] - 4 * u[1] + 6 * u[2] - 4 * u[3] + u[4])
        return tau

    def _compute_z_weights(self, beta: np.ndarray, tau: float, d: np.ndarray) -> np.ndarray:
        """
        Compute WENO-Z weights with τ modification for enhanced resolution.

        Args:
            beta: Smoothness indicators [β₀, β₁, β₂]
            tau: Global smoothness indicator
            d: Linear weights [d₀, d₁, d₂]

        Returns:
            w: WENO-Z nonlinear weights [w₀, w₁, w₂]
        """
        # WENO-Z enhancement with τ-based modification
        tau_modified = (tau / (beta + self.weno_epsilon)) ** self.weno_z_parameter
        alpha = d * (1.0 + tau_modified)
        w = alpha / np.sum(alpha)
        return w

    def _compute_mapped_weights(self, beta: np.ndarray, d: np.ndarray) -> np.ndarray:
        """
        Compute WENO-M mapped weights for better critical point handling.

        Args:
            beta: Smoothness indicators [β₀, β₁, β₂]
            d: Linear weights [d₀, d₁, d₂]

        Returns:
            w: WENO-M mapped weights [w₀, w₁, w₂]
        """
        # Compute classic weights first
        alpha_classic = d / (self.weno_epsilon + beta) ** 2
        w_classic = alpha_classic / np.sum(alpha_classic)

        # Apply mapping function for better critical point behavior
        # Henrick mapping: g(ω) = ω(d + d²/ω - d) / (d + d²/ω - 1)
        w_mapped = np.zeros_like(w_classic)
        for k in range(len(d)):
            if w_classic[k] > self.weno_epsilon:
                g_w = w_classic[k] * (d[k] + d[k] ** 2 / w_classic[k] - d[k]) / (d[k] + d[k] ** 2 / w_classic[k] - 1.0)
                w_mapped[k] = max(g_w, 0.0)  # Ensure positivity
            else:
                w_mapped[k] = 0.0

        # Renormalize
        w_sum = np.sum(w_mapped)
        if w_sum > self.weno_epsilon:
            w_mapped /= w_sum
        else:
            w_mapped = d  # Fallback to linear weights

        return w_mapped

    def _weno_reconstruction(self, values: np.ndarray, i: int) -> tuple[float, float]:
        """
        Perform WENO reconstruction to get left and right interface values.

        Args:
            values: Array of cell-centered values
            i: Interface index (between cells i and i+1)

        Returns:
            (u_left, u_right): Reconstructed values at interface
        """
        # Get WENO weights using selected variant
        w_plus, w_minus = self._compute_weno_weights(values, i)

        # Extract stencil for reconstruction
        n = len(values)
        i_safe = max(2, min(i, n - 3))
        u = values[i_safe - 2 : i_safe + 3]

        # Reconstruct using weighted combination of sub-stencil polynomials
        u_left = 0.0
        u_right = 0.0

        for k in range(3):
            # Left reconstruction (positive direction)
            u_left += w_plus[k] * np.dot(self.c_plus[k], u[k : k + 3])

            # Right reconstruction (negative direction) - fix indexing
            if k == 0:
                u_vals = u[2::-1]  # [u2, u1, u0]
            elif k == 1:
                u_vals = u[3:0:-1]  # [u3, u2, u1]
            else:  # k == 2
                u_vals = u[4:1:-1]  # [u4, u3, u2]

            u_right += w_minus[k] * np.dot(self.c_minus[k], u_vals)

        return u_left, u_right

    def solve_hjb_step(self, u_current: np.ndarray, m_current: np.ndarray, dt: float, time: float) -> np.ndarray:
        """
        One backward step of length ``dt``, in any dimension.

        ``dt`` is taken as handed and no step is redone: the caller has to keep it within the stable step at every
        stage. A flat ``u_current`` gives no warning, since its speed is 0 until the forcing has built a gradient.
        ``solve_hjb_system`` does both.

        Args:
            u_current: Current value function, one value per grid node
            m_current: Current density, likewise
            dt: Time step size
            time: The time the step starts from, the later end of the interval. Each stage reads the Hamiltonian and
                the boundary value at its own time from it (#2605, #3022).

        Returns:
            u_new: Updated value function after one time step
        """
        self._refuse_another_shape(u_current=u_current, m_current=m_current)
        k1, _ = self._hjb_rhs(u_current, m_current, time)
        return self._advance(u_current, k1, m_current, dt, time)[0]

    def _advance(
        self,
        u: np.ndarray,
        k1: np.ndarray,
        m: np.ndarray,
        dt: float,
        t_now: float,
        source_fn: Callable[[float], np.ndarray] | None = None,
    ) -> tuple[np.ndarray, float]:
        """Advance ``u`` by ``dt`` backward from ``t_now``, with ``k1`` the right-hand side already read there.

        Returns the new values and the longest step the stages after the first allow, which the caller judges.

        Each stage reads H, the boundary value and the source at its own time (#1991, #2605, #3022): backward marching
        mirrors the forward SSP-RK3 stage times t, t + dt, t + dt/2 into t, t - dt, t - dt/2. A source added after the
        step would be explicit Euler for the source, and first order.
        """
        if self.time_integration == "tvd_rk3":
            u1 = u + dt * k1
            k2, alpha_2 = self._hjb_rhs(u1, m, t_now - dt, source_fn)
            u2 = (3 / 4) * u + (1 / 4) * u1 + (1 / 4) * dt * k2
            k3, alpha_3 = self._hjb_rhs(u2, m, t_now - 0.5 * dt, source_fn)
            u_new = (1 / 3) * u + (2 / 3) * u2 + (2 / 3) * dt * k3
            return u_new, min(self._stable_step(alpha_2), self._stable_step(alpha_3))
        elif self.time_integration == "explicit_euler":
            return u + dt * k1, float("inf")
        else:
            raise ValueError(f"Unknown time integration: {self.time_integration}")

    def _hjb_rhs(
        self,
        u: np.ndarray,
        m: np.ndarray,
        time: float,
        source_fn: Callable[[float], np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """``-du/dt`` at every node and the speed of each axis, in any dimension (#3174).

            -du/dt = -H(t, x, (p_minus + p_plus)/2, m) + sum_d (alpha_d/2) (p_plus_d - p_minus_d)
                     + (sigma^2/2) Lap u + source

        ``p_minus`` / ``p_plus`` hold the Osher-Shu HJ-WENO5 one-sided derivatives of all axes, and ``alpha_d``, the
        Lax-Friedrichs speed, is the largest ``|dH/dp_d|`` over the nodes at either of them. The Lax-Friedrichs term
        damps the high-frequency modes a central difference amplifies (#1200), and is O(h^5) where the field is smooth.
        """
        g = self.ghost_depth
        # BC-aware ghost padding on every axis, the boundary value read at the stage's `time` (#2605)
        self.ghost_buffer.interior[:] = u
        self.ghost_buffer.update_ghosts(time=time)
        u_padded = self.ghost_buffer.padded

        p_minus = np.empty((u.size, self.dimension))
        p_plus = np.empty((u.size, self.dimension))
        laplacian = np.zeros(u.shape)
        for axis, h in enumerate(self.grid_spacing):
            left, right = self._weno5_hj_derivatives(u_padded, axis, h)
            p_minus[:, axis], p_plus[:, axis] = left.ravel(), right.ravel()
            # The line along `axis` with its nearest ghosts, the other axes restricted to the interior
            line = [slice(g, -g)] * self.dimension
            line[axis] = slice(g - 1, 1 - g)
            laplacian += np.diff(u_padded[tuple(line)], n=2, axis=axis) / h**2

        H_class, m_flat = self.problem.hamiltonian_class, np.ravel(m)
        h_mid = eval_H_batch(H_class, self._nodes, m_flat, 0.5 * (p_minus + p_plus), time)
        speeds = [
            checked_control(
                eval_dH_dp_batch(H_class, self._nodes, m_flat, p, time),
                p,
                reader="HJBWENOSolver",
                source=H_class,
                m=m_flat,
                method="evaluate_dp",
            )
            for p in (p_minus, p_plus)
        ]
        refuse_a_non_finite_read(
            "HJBWENOSolver", f"the stage at t={time:g}", {"the Hamiltonian": h_mid, "its derivative in p": speeds}
        )
        alpha = np.abs(speeds).max(axis=(0, 1))

        h_hat = h_mid - 0.5 * (p_plus - p_minus) @ alpha
        rhs = -h_hat.reshape(u.shape) + diffusion_from_volatility(self._volatility) * laplacian
        if source_fn is not None:
            rhs = rhs + np.asarray(source_fn(time), dtype=float).reshape(u.shape)
        return rhs, alpha

    def _weno5_hj_derivatives(self, u_padded: np.ndarray, axis: int, dx: float) -> tuple[np.ndarray, np.ndarray]:
        """Osher-Shu HJ-WENO5 one-sided nodal derivatives along ``axis``.

        Returns ``(p_minus, p_plus)`` -- the left- and right-biased fifth-order
        WENO reconstructions of ``du/dx_axis`` at every interior node, shaped like
        the interior field. Both are O(h^5) where the field is smooth and degrade
        gracefully (no Gibbs growth) near kinks. Requires ``ghost_depth >= 3``: the
        stencils span the undivided differences over ``u_{i-3} .. u_{i+3}``.
        """
        g = self.ghost_depth
        # Keep ghosts on the swept axis (the derivative needs them); restrict every
        # other axis to its interior so the result is interior-shaped on all axes.
        interior = [slice(g, -g)] * u_padded.ndim
        interior[axis] = slice(None)
        ua = np.moveaxis(u_padded[tuple(interior)], axis, -1)
        # Undivided differences D[k] = (u[k+1] - u[k]) / dx, living at k+1/2.
        diffs = np.diff(ua, axis=-1) / dx
        n = ua.shape[-1] - 2 * g

        # Left-biased stencil:  v_minus = [D[i],   D[i+1], D[i+2], D[i+3], D[i+4]]
        vm = np.stack([diffs[..., k : k + n] for k in range(5)], axis=-1)
        # Right-biased stencil: v_plus  = [D[i+5], D[i+4], D[i+3], D[i+2], D[i+1]]
        vp = np.stack([diffs[..., (5 - k) : (5 - k) + n] for k in range(5)], axis=-1)

        p_minus = self._weno5_reconstruct_derivative(vm)
        p_plus = self._weno5_reconstruct_derivative(vp)
        return np.moveaxis(p_minus, -1, axis), np.moveaxis(p_plus, -1, axis)

    def _weno5_reconstruct_derivative(self, v: np.ndarray) -> np.ndarray:
        """Fifth-order WENO combination of three candidate derivative stencils.

        ``v`` has shape ``(..., 5)`` and holds the five undivided differences,
        ordered so the smooth (optimal-weight) combination approximates the nodal
        derivative. Honours the selected WENO variant via the nonlinear weights.
        Each candidate's coefficients sum to one, so on a constant-gradient field
        the reconstruction is exact.
        """
        beta = self._weno5_smoothness(v)
        w = self._weno5_nonlinear_weights(beta)
        v1, v2, v3, v4, v5 = (v[..., k] for k in range(5))
        # Candidate third-order derivative reconstructions (Osher-Shu / Jiang-Peng).
        q0 = v1 / 3.0 - 7.0 * v2 / 6.0 + 11.0 * v3 / 6.0
        q1 = -v2 / 6.0 + 5.0 * v3 / 6.0 + v4 / 3.0
        q2 = v3 / 3.0 + 5.0 * v4 / 6.0 - v5 / 6.0
        return w[..., 0] * q0 + w[..., 1] * q1 + w[..., 2] * q2

    @staticmethod
    def _weno5_smoothness(v: np.ndarray) -> np.ndarray:
        """Vectorised WENO5 smoothness indicators from stacked differences ``v`` (..., 5)."""
        v1, v2, v3, v4, v5 = (v[..., k] for k in range(5))
        b0 = (13.0 / 12.0) * (v1 - 2.0 * v2 + v3) ** 2 + 0.25 * (v1 - 4.0 * v2 + 3.0 * v3) ** 2
        b1 = (13.0 / 12.0) * (v2 - 2.0 * v3 + v4) ** 2 + 0.25 * (v2 - v4) ** 2
        b2 = (13.0 / 12.0) * (v3 - 2.0 * v4 + v5) ** 2 + 0.25 * (3.0 * v3 - 4.0 * v4 + v5) ** 2
        return np.stack([b0, b1, b2], axis=-1)

    def _weno5_nonlinear_weights(self, beta: np.ndarray) -> np.ndarray:
        """Vectorised nonlinear weights for the HJ derivative reconstruction.

        Optimal linear weights for the one-sided derivative are ``(0.1, 0.6, 0.3)``.
        ``weno5`` / ``weno-js`` use the classic Jiang-Shu weights; ``weno-z`` adds
        the global smoothness measure ``tau_5 = |beta_0 - beta_2|``; ``weno-m``
        applies the Henrick mapping toward the optimal weights.
        """
        eps = self.weno_epsilon
        d = np.array([0.1, 0.6, 0.3])

        if self.weno_variant == "weno-z":
            tau5 = np.abs(beta[..., 0:1] - beta[..., 2:3])
            alpha = d * (1.0 + (tau5 / (eps + beta)) ** self.weno_z_parameter)
        elif self.weno_variant == "weno-m":
            alpha0 = d / (eps + beta) ** 2
            w0 = alpha0 / np.sum(alpha0, axis=-1, keepdims=True)
            # Henrick et al. (2005) mapping toward the optimal linear weights.
            alpha = w0 * (d + d * d - 3.0 * d * w0 + w0 * w0) / (d * d + w0 * (1.0 - 2.0 * d))
        else:  # weno5 / weno-js (classic Jiang-Shu)
            alpha = d / (eps + beta) ** 2

        return alpha / np.sum(alpha, axis=-1, keepdims=True)

    def _stable_step(self, alpha: np.ndarray) -> float:
        """The longest stable step for the axes' speeds ``alpha``: an unsplit explicit step adds the advection and the
        diffusion rates of all axes. With neither, there is no limit.

        There is no floor: a step raised above the bound would run unstably, where without one a solve that needs too
        many steps reaches ``max_substeps`` and says so.
        """
        h = np.asarray(self.grid_spacing)
        advection = np.sum(alpha / h) / self.cfl_number
        diffusion = 2 * diffusion_from_volatility(self._volatility) * np.sum(1 / h**2) / self.diffusion_stability_factor
        rate = float(advection + diffusion)
        return 1.0 / rate if rate > 0.0 else float("inf")

    def solve_hjb_system(
        self,
        M_density: np.ndarray | None = None,
        U_terminal: np.ndarray | None = None,
        U_coupling_prev: np.ndarray | None = None,
        volatility: float | np.ndarray | None = None,
        source_term: Callable | None = None,
        volatility_kind: str | None = None,
    ) -> np.ndarray:
        """
        Solve the complete HJB system using WENO spatial discretization.

        Args:
            M_density: Density m(t,x) from FP solver
            U_terminal: Terminal condition u(T,x)
            U_coupling_prev: Value function from previous coupling iteration
            volatility: Optional volatility override. Honoured only when it is the scalar read at
                construction; any other value is refused (Issue #1316).
            source_term: ``source_term(t, x) -> array``, the forcing ``r_u`` of
                ``-u_t - (sigma^2/2) Lap u + H(x, grad u, m) = r_u``, with ``x`` a coordinate tuple per the contract in
                :mod:`base_hjb`. Each stage reads it at its own time.
            volatility_kind: "field" or "tensor" for an array volatility (#2378).

        Returns:
            U_solved: Complete solution u(t,x) over time domain
        """
        # The solution's row handed at the door, its terminal value or its initial density, is read before any work and
        # refused here if it is not finite; every other array is judged by the step that reads it (#2975).
        refuse_a_non_finite_read(
            f"{type(self).__name__}.solve_hjb_system",
            "its door",
            {"U_terminal": U_terminal},
        )
        # Issue #1316: this solver takes one scalar volatility from the problem at construction
        # (self._volatility) and uses it in the diffusion CFL bound and in every stage. A
        # volatility that differs from it is refused, not accepted and ignored, which would
        # solve HJB with one diffusion while FP uses another. An equal scalar override is a no-op;
        # equality is by value, never by identity with problem.volatility (#2378 part 2a).
        if volatility is not None or volatility_kind is not None:
            volatility, volatility_kind = resolve_volatility_override(
                volatility, volatility_kind, problem=self.problem, consumer="HJBWENOSolver.solve_hjb_system"
            )
            if callable(volatility) or np.ndim(volatility) != 0 or float(volatility) != self._volatility:
                raise NotImplementedError(
                    "HJBWENOSolver cannot honor a volatility that differs from the problem's "
                    "volatility: it uses the problem's scalar volatility, read once at construction, at "
                    "several sites (Issue #1316). A spatially-varying or mismatched field would make HJB "
                    "solve a different diffusion than FP, breaking the Picard fixed point. Use "
                    "HJBGFDMSolver (which consumes a volatility field), or build the problem with that "
                    "volatility."
                )

        # Validate required parameters
        if M_density is None:
            raise ValueError("M_density is required")
        if U_terminal is None:
            raise ValueError("U_terminal is required")
        if U_coupling_prev is None:
            raise ValueError("U_coupling_prev is required")
        self._refuse_another_shape(U_terminal=U_terminal, **{"each time level of M_density": M_density[0]})

        source_fn = None
        if source_term is not None:

            def source_fn(t: float) -> np.ndarray:
                return evaluate_solver_source(source_term, t=t, x=self._nodes, dimension=self.dimension)

        n_time_points = M_density.shape[0]
        dt = self.problem.T / (n_time_points - 1)
        U_solved = np.zeros((n_time_points, *self.num_grid_points))
        U_solved[-1] = U_terminal
        for t_idx in range(n_time_points - 2, -1, -1):
            U_solved[t_idx] = self._advance_full_interval(
                U_solved[t_idx + 1], M_density[t_idx], dt, (t_idx + 1) * dt, source_fn
            )
        return U_solved

    def _refuse_another_shape(self, **fields: np.ndarray) -> None:
        """An array of another shape would be broadcast, or read in another node order, without an error."""
        for name, values in fields.items():
            if np.shape(values) != tuple(self.num_grid_points):
                raise ValueError(
                    f"HJBWENOSolver: {name} has shape {np.shape(values)}, and the grid has {tuple(self.num_grid_points)}"
                )

    def _advance_full_interval(
        self,
        u: np.ndarray,
        m: np.ndarray,
        dt: float,
        t_now: float,
        source_fn: Callable[[float], np.ndarray] | None,
    ) -> np.ndarray:
        """March ``u`` backward over the whole interval ``dt`` from ``t_now``, in stable sub-steps (#1180).

        A sub-step starts at the bound of its first stage. The gradient can grow within it: from a flat ``u`` the first
        speed is 0, and the forcing builds a gradient by the next stage. So a sub-step longer than ``_REDO_FACTOR``
        times the bound at any later stage, or at its end, is redone at half its length. A forcing that is zero at every
        one of those times is not seen; the outer interval has to resolve it. The right-hand side at the end is the next
        sub-step's first stage, so it costs one more evaluation per interval.

        A stage that reads a non-finite value raises. A redone sub-step counts towards ``max_substeps``, at which this
        fails loud rather than returning a solution that stopped short of the interval's end.
        """
        t_remaining = dt
        n_sub = 0
        k1, alpha = self._hjb_rhs(u, m, t_now, source_fn)
        dt_stable = self._stable_step(alpha)
        dt_sub = min(dt_stable, t_remaining)
        while t_remaining > 1e-14 * dt and n_sub < self.max_substeps:
            n_sub += 1
            u_new, dt_stages = self._advance(u, k1, m, dt_sub, t_now, source_fn)
            k_end, alpha = self._hjb_rhs(u_new, m, t_now - dt_sub, source_fn)
            dt_stable = self._stable_step(alpha)
            if dt_sub > _REDO_FACTOR * min(dt_stages, dt_stable):
                dt_sub /= 2
                continue
            u, k1 = u_new, k_end
            t_now -= dt_sub
            t_remaining -= dt_sub
            dt_sub = min(dt_stable, t_remaining)
        if t_remaining > 1e-12 * dt:
            raise ValueError(
                f"WENO HJB: hit max_substeps={self.max_substeps} with {t_remaining:.3e} of "
                f"dt={dt:.3e} uncovered (last dt_stable={dt_stable:.3e}). "
                "The CFL/diffusion limit is extreme for this grid; raise max_substeps or coarsen."
            )
        return u

    def get_variant_info(self) -> dict[str, str]:
        """
        Get information about the current WENO variant.

        Returns:
            dict: Information about the selected WENO variant
        """
        variant_info = {
            "weno5": {
                "name": "WENO5",
                "description": "Standard fifth-order WENO scheme",
                "characteristics": "Balanced performance, widely used, good stability",
                "best_for": "General MFG problems, benchmarking, production use",
            },
            "weno-z": {
                "name": "WENO-Z",
                "description": "Enhanced WENO with τ-based weight modification",
                "characteristics": "Reduced dissipation, better shock resolution",
                "best_for": "High-resolution requirements, discontinuous solutions",
            },
            "weno-m": {
                "name": "WENO-M",
                "description": "Mapped WENO for critical point handling",
                "characteristics": "Better critical points, enhanced accuracy preservation",
                "best_for": "Smooth solutions, critical points, long-time integration",
            },
            "weno-js": {
                "name": "WENO-JS",
                "description": "Original Jiang-Shu WENO formulation",
                "characteristics": "Maximum stability, conservative approach",
                "best_for": "Stability-critical applications, extreme conditions",
            },
        }

        return variant_info[self.weno_variant]
