"""
WENO solver for the HJB equation of a mean field game.

It solves, backward from u(T, x) = g(x),

    -∂u/∂t + H(t, x, ∇u, m) - (σ²/2)Δu = source

with fifth-order WENO one-sided derivatives, a Lax-Friedrichs Hamiltonian and an explicit step in time.

Parameter names follow docs/user/CONVENTIONS.md § Solver method surface.

References:
- Jiang & Shu (1996): Efficient Implementation of Weighted ENO Schemes
- Jiang & Peng (2000): Weighted ENO Schemes for Hamilton-Jacobi Equations
- Henrick, Aslam & Powers (2005): Mapped weighted essentially non-oscillatory schemes
- Borges et al. (2008): An improved weighted essentially non-oscillatory scheme
- Shu & Osher (1988): Efficient implementation of essentially non-oscillatory shock-capturing schemes
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from mfgarchon.core.hamiltonian import checked_control
from mfgarchon.geometry.boundary.applicator_fdm import PreallocatedGhostBuffer
from mfgarchon.geometry.boundary.types import BCType
from mfgarchon.operators.differential.constructors import require_uniform_grid
from mfgarchon.types.callable_protocols import evaluate_solver_source
from mfgarchon.utils.non_finite_read import refuse_a_non_finite_read
from mfgarchon.utils.numerical.volatility import diffusion_from_volatility
from mfgarchon.utils.pde_coefficients import resolve_volatility_override, scalar_volatility

from .base_hjb import BaseHJBSolver, density_the_hjb_step_reads
from .h_eval import eval_dH_dp_batch, eval_H_batch

if TYPE_CHECKING:
    from collections.abc import Callable

    from mfgarchon.core.mfg_problem import MFGProblem

WenoVariant = Literal["weno5", "weno-z", "weno-m"]

# The largest `cfl_number` and `diffusion_stability_factor` the step uses. They hold in every dimension, because the
# step bound adds the rates of the axes (`_stable_step`).
_CFL_CAP: float = 0.5
_DIFFUSION_CAP: float = 0.25
# How far past the bound of a later stage a sub-step may reach before it is redone. The caps leave this room: at twice
# the bound the advection number is at most 1 and the diffusion number sigma^2 dt / h^2 at most 1/2, where `tvd_rk3` is
# still stable. `explicit_euler` is not, over many such steps, but no sub-step starts longer than its own bound.
_REDO_FACTOR: float = 2.0


class HJBWENOSolver(BaseHJBSolver):
    """
    WENO solver for the HJB equation, in any dimension, on a `CartesianGrid` with uniform spacing.

    Experimental: docs/user/numerical_methods.md has its known limits.

    One step advances every axis at once. Each of its stages reads H once per node, at the mean of the left- and
    right-biased gradients, and adds a Lax-Friedrichs term per axis; the diffusion is the three-point difference. The
    step from t_{n+1} to t_n reads the density m^{n+1} and takes as many sub-steps as stability asks for.

    Order, for a smooth u: the one-sided derivatives are of fifth order in h and the diffusion of second. In time the
    sub-steps are of third order for ``"tvd_rk3"`` and first for ``"explicit_euler"``, with the density held. Every
    sub-step of a step reads the one m^{n+1}, so where the density moves in time, as in a coupled solve, the answer is
    of first order in the problem's dt.

    The variants differ in the weights of the three candidate stencils:
    - ``"weno5"``: the weights of Jiang & Shu. Where the second derivative of u vanishes they fall below fifth order.
    - ``"weno-z"``: those of Borges et al., which lose less there
    - ``"weno-m"``: those of Jiang & Shu, mapped towards the optimal ones as in Henrick et al., which lose less there

    The Lax-Friedrichs speed of an axis, which also bounds the step, is the largest ``|dH/dp_d|`` over the nodes, read
    at the left- and at the right-biased gradient. For an H that is convex in p and a sum over the axes, the two bound
    the speed at every gradient between them. For another H they need not.

    For an H that is not convex in p, the answer can depend on ``cfl_number``, and at the default it can be far off.
    Solve again with a smaller one and compare.

    The scheme is not monotone. With no potential, u should stay between the extremes of u_T. On data the grid does
    not resolve, such as values that vary from node to node or a kink, it can leave them. A smaller step does not
    help; a grid that resolves the data does. At no-flux walls the excess on such data is larger, because the ghost
    fill extrapolates them (#3175). A forcing the grid does not resolve can carry u off in the same way.

    What it solves on: no-flux walls, Neumann walls with their value, and periodic axes; any other condition is
    refused at construction. The volatility is one scalar.
    """

    # Read when an HJB and an FP solver are paired
    from mfgarchon.alg.base_solver import SchemeFamily

    _scheme_family = SchemeFamily.FDM

    # The types whose ghost values make the solve honour the condition. Dirichlet is not one: the ghosts alone would
    # carry g, and the boundary node would follow the equation and not g. A periodic axis is the geometry's, not a type
    # here.
    _SUPPORTED_BC_TYPES: frozenset = frozenset({BCType.NEUMANN, BCType.NO_FLUX})

    def __init__(
        self,
        problem: MFGProblem,
        weno_variant: WenoVariant = "weno5",
        cfl_number: float = 0.3,
        diffusion_stability_factor: float = 0.25,
        weno_epsilon: float = 1e-6,
        weno_z_parameter: float = 1.0,
        time_integration: str = "tvd_rk3",
        max_substeps: int = 10000,
    ):
        """
        Args:
            problem: The problem, on a `CartesianGrid` with uniform spacing
            weno_variant: "weno5", "weno-z" or "weno-m"
            cfl_number: The advection's share of the stable step, in (0, 1]. The step uses at most 0.5
            diffusion_stability_factor: The diffusion's, σ² dt Σ 1/h², in (0, 0.5]. The step uses at most 0.25
            weno_epsilon: Added to each smoothness indicator, which scales as (h · second derivative of u)².
                Indicators well below it no longer steer the weights
            weno_z_parameter: The power of "weno-z"'s correction. The other variants do not read it
            time_integration: "tvd_rk3" or "explicit_euler"
            max_substeps: The most sub-steps of one interval, the redone ones included. A solve that needs more raises
        """
        super().__init__(problem)
        require_uniform_grid(problem.geometry, "HJBWENOSolver")

        if weno_variant not in ["weno5", "weno-z", "weno-m"]:
            raise ValueError(f"Unknown WENO variant: {weno_variant}")

        self.weno_variant = weno_variant

        self.dimension = self._detect_problem_dimension()
        # The one read of the problem's volatility: this solver uses one scalar throughout.
        self._volatility = scalar_volatility(problem.volatility, consumer="HJBWENOSolver")
        self.hjb_method_name = f"{self.dimension}D-WENO-{weno_variant.upper()}"

        # The arguments are judged as given, and capped after
        self.cfl_number = cfl_number
        self.diffusion_stability_factor = diffusion_stability_factor
        self.weno_epsilon = weno_epsilon
        self.weno_z_parameter = weno_z_parameter
        self.time_integration = time_integration
        self.max_substeps = max_substeps

        self._validate_parameters()
        self.cfl_number = min(cfl_number, _CFL_CAP)
        self.diffusion_stability_factor = min(diffusion_stability_factor, _DIFFUSION_CAP)

        self._setup_dimensional_grid()

        self._setup_ghost_buffer()

    def _validate_parameters(self) -> None:
        """Refuse a parameter outside its range."""
        if not 0 < self.cfl_number <= 1.0:
            raise ValueError(f"CFL number must be in (0,1], got {self.cfl_number}")
        if not 0 < self.diffusion_stability_factor <= 0.5:
            raise ValueError(f"Diffusion stability factor must be in (0,0.5], got {self.diffusion_stability_factor}")
        if self.weno_epsilon <= 0:
            raise ValueError(f"WENO epsilon must be positive, got {self.weno_epsilon}")
        if self.weno_z_parameter <= 0:
            raise ValueError(f"WENO-Z parameter must be positive, got {self.weno_z_parameter}")

    def _detect_problem_dimension(self) -> int:
        """The dimension of the geometry."""
        try:
            return self.problem.geometry.dimension
        except AttributeError:
            pass

        try:
            return self.problem.dimension
        except AttributeError:
            pass

        raise ValueError(
            "Cannot determine problem dimension. Ensure problem has 'geometry' with 'dimension' attribute."
        )

    def _setup_dimensional_grid(self) -> None:
        """The grid's shape, its spacing and its nodes."""
        geometry = self.problem.geometry
        self.num_grid_points = list(geometry.get_grid_shape())
        self.grid_spacing = list(geometry.get_grid_spacing())
        self._nodes = np.asarray(geometry.get_spatial_grid())

    def _setup_ghost_buffer(self) -> None:
        """
        The buffer that holds u with its ghost values on every axis, filled from the problem's boundary condition.
        """
        # The one-sided derivatives at a node read u from three nodes to its left to three to its right.
        self.ghost_depth = 3

        # The ghosts at a wall come from the polynomial through the five nearest nodes that has the wall's slope.
        self.ghost_order = 5

        # The problem's BC, from its one owner; a problem with none is refused there by name
        bc = self._get_boundary_conditions()
        # A type that the ghosts cannot honour is refused here
        self._validate_bc_support(bc)

        domain_bounds = self._get_domain_bounds()

        self.ghost_buffer = PreallocatedGhostBuffer(
            interior_shape=tuple(self.num_grid_points),
            boundary_conditions=bc,
            domain_bounds=domain_bounds,
            ghost_depth=self.ghost_depth,
            order=self.ghost_order,
            # The owner of the ghosts places them on this grid, and wraps its periodic axes
            geometry=self.problem.geometry,
        )

    def _get_boundary_conditions(self):
        """The problem's BC, from its one owner. On a grid that WENO runs on it answers a BC or refuses by name, so
        the ghost buffer never meets None.
        """
        return self.get_boundary_conditions()

    def _get_domain_bounds(self) -> np.ndarray:
        """The bounds of the grid, shape (d, 2)."""
        try:
            mins, maxs = self.problem.geometry.get_bounds()
            return np.column_stack([mins, maxs])
        except AttributeError:
            pass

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
                bounds.append([0.0, 1.0])

        return np.array(bounds)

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
                the boundary value at its own time from it.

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

        Each stage reads H, the boundary value and the source at its own time: backward marching mirrors the forward
        SSP-RK3 stage times t, t + dt, t + dt/2 into t, t - dt, t - dt/2. A source added after the step would be
        explicit Euler for the source, and first order.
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
        """``-du/dt`` at every node and the speed of each axis, in any dimension.

            -du/dt = -H(t, x, (p_minus + p_plus)/2, m) + sum_d (alpha_d/2) (p_plus_d - p_minus_d)
                     + (sigma^2/2) Lap u + source

        ``p_minus`` / ``p_plus`` hold the one-sided derivatives of all axes, and ``alpha_d``, the Lax-Friedrichs
        speed, is the largest ``|dH/dp_d|`` over the nodes at either of them. The Lax-Friedrichs term damps the
        high-frequency modes a central difference amplifies, and is O(h^5) where the field is smooth.
        """
        g = self.ghost_depth
        # BC-aware ghost padding on every axis, the boundary value read at the stage's `time`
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
        """The left- and right-biased derivatives along ``axis`` at every node, ``(p_minus, p_plus)``, each shaped
        like the interior field.

        They are of fifth order where the field is smooth. Near a kink the weights turn to the stencils that do not
        cross it. The differences they combine span ``u_{i-3} .. u_{i+3}``, so ``ghost_depth`` is at least 3.
        """
        g = self.ghost_depth
        # Ghosts stay on this axis, whose differences read them; the other axes are cut to the interior.
        interior = [slice(g, -g)] * u_padded.ndim
        interior[axis] = slice(None)
        ua = np.moveaxis(u_padded[tuple(interior)], axis, -1)
        # D[k] = (u[k+1] - u[k]) / dx, at k + 1/2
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
        """The weighted combination of the three candidate derivatives.

        ``v`` has shape ``(..., 5)``: the five differences, ordered from the far side of the bias. Each candidate's
        coefficients sum to one, so a constant gradient is reproduced exactly.
        """
        beta = self._weno5_smoothness(v)
        w = self._weno5_nonlinear_weights(beta)
        v1, v2, v3, v4, v5 = (v[..., k] for k in range(5))
        # The three candidates, each of third order
        q0 = v1 / 3.0 - 7.0 * v2 / 6.0 + 11.0 * v3 / 6.0
        q1 = -v2 / 6.0 + 5.0 * v3 / 6.0 + v4 / 3.0
        q2 = v3 / 3.0 + 5.0 * v4 / 6.0 - v5 / 6.0
        return w[..., 0] * q0 + w[..., 1] * q1 + w[..., 2] * q2

    @staticmethod
    def _weno5_smoothness(v: np.ndarray) -> np.ndarray:
        """The smoothness indicators of Jiang & Shu, one per candidate, from ``v`` of shape (..., 5)."""
        v1, v2, v3, v4, v5 = (v[..., k] for k in range(5))
        b0 = (13.0 / 12.0) * (v1 - 2.0 * v2 + v3) ** 2 + 0.25 * (v1 - 4.0 * v2 + 3.0 * v3) ** 2
        b1 = (13.0 / 12.0) * (v2 - 2.0 * v3 + v4) ** 2 + 0.25 * (v2 - v4) ** 2
        b2 = (13.0 / 12.0) * (v3 - 2.0 * v4 + v5) ** 2 + 0.25 * (3.0 * v3 - 4.0 * v4 + v5) ** 2
        return np.stack([b0, b1, b2], axis=-1)

    def _weno5_nonlinear_weights(self, beta: np.ndarray) -> np.ndarray:
        """The weights of the three candidates, shape (..., 3), by ``weno_variant``.

        With the optimal ones, ``(0.1, 0.6, 0.3)``, the combination is of fifth order. ``weno-z`` measures the
        smoothness of the whole stencil by ``tau_5 = |beta_0 - beta_2|``; ``weno-m`` maps the Jiang-Shu weights
        towards the optimal ones.
        """
        eps = self.weno_epsilon
        d = np.array([0.1, 0.6, 0.3])

        if self.weno_variant == "weno-z":
            tau5 = np.abs(beta[..., 0:1] - beta[..., 2:3])
            alpha = d * (1.0 + (tau5 / (eps + beta)) ** self.weno_z_parameter)
        elif self.weno_variant == "weno-m":
            alpha0 = d / (eps + beta) ** 2
            w0 = alpha0 / np.sum(alpha0, axis=-1, keepdims=True)
            # The map of Henrick et al. (2005)
            alpha = w0 * (d + d * d - 3.0 * d * w0 + w0 * w0) / (d * d + w0 * (1.0 - 2.0 * d))
        else:  # weno5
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
        Solve the HJB equation backward in time over every interval of ``M_density``.

        Args:
            M_density: The density at every time level, shape ``(Nt + 1, *grid)``. The step to level n reads row n + 1
            U_terminal: The terminal condition, one value per node
            U_coupling_prev: Required by the common signature and not read
            volatility: Taken only when it equals the problem's scalar; any other value is refused
            source_term: ``source_term(t, x) -> array``, the forcing ``r_u`` of
                ``-u_t - (sigma^2/2) Lap u + H(x, grad u, m) = r_u``, with ``x`` a coordinate tuple per the contract
                in :mod:`base_hjb`. Each stage reads it at its own time.
            volatility_kind: "field" or "tensor" for an array volatility, which this solver refuses

        Returns:
            u at every time level, shape ``(Nt + 1, *grid)``
        """
        # The solution's row handed at the door, its terminal value or its initial density, is read before any work and
        # refused here if it is not finite; every other array is judged by the step that reads it.
        refuse_a_non_finite_read(
            f"{type(self).__name__}.solve_hjb_system",
            "its door",
            {"U_terminal": U_terminal},
        )
        # The volatility was read once, at construction, and bounds the step and enters every stage. Another value is
        # refused, since the FP solver would use it and this one would not. An equal scalar is the same volatility,
        # compared by value.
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

        if M_density is None:
            raise ValueError("M_density is required")
        if U_terminal is None:
            raise ValueError("U_terminal is required")
        if U_coupling_prev is None:
            raise ValueError("U_coupling_prev is required")
        self._refuse_another_shape(U_terminal=U_terminal, **{"each time level of M_density": M_density[0]})

        n_time_points = M_density.shape[0]
        dt = self.problem.T / (n_time_points - 1)
        U_solved = np.zeros((n_time_points, *self.num_grid_points))
        U_solved[-1] = U_terminal
        for t_idx in range(n_time_points - 2, -1, -1):
            # Every stage of step t_idx reads the step's density, and the source is told the step it is read in.
            source_fn = None if source_term is None else partial(self._source_in_step, source_term, t_idx)
            U_solved[t_idx] = self._advance_full_interval(
                U_solved[t_idx + 1], density_the_hjb_step_reads(M_density, t_idx), dt, (t_idx + 1) * dt, source_fn
            )
        return U_solved

    def _source_in_step(self, source_term: Callable[..., Any], step: int, t: float) -> np.ndarray:
        """The source at ``t``, a stage time of HJB step ``step``."""
        return evaluate_solver_source(source_term, t=t, x=self._nodes, dimension=self.dimension, hjb_step=step)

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
        """March ``u`` backward over the whole interval ``dt`` from ``t_now``, in stable sub-steps.

        A sub-step starts at the bound of its first stage. The gradient can grow within it: from a flat ``u`` the first
        speed is 0, and the forcing builds a gradient by the next stage. So a sub-step longer than ``_REDO_FACTOR``
        times the bound at any later stage, or at its end, is redone at half its length. A forcing that is zero at every
        stage time is not seen, which for ``explicit_euler`` is the start alone; the outer interval has to resolve it. The
        right-hand side at the end is the next sub-step's first stage, so it costs one more evaluation per interval.

        A stage that reads a non-finite value raises. A redone sub-step counts towards ``max_substeps``, at which
        this raises, and does not return a solution that stopped short of the interval's end.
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
        The name of the variant and a description of it, as strings.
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
        }

        return variant_info[self.weno_variant]
