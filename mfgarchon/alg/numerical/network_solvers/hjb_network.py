"""
HJB Solver for Networks/Graphs.

The Hamilton-Jacobi-Bellman equation of a Mean Field Game on a graph.

Mathematical formulation:
-∂u/∂t + ρ u - σ²/2 Δ_G u + H_i(m, ∇_G u, t) = 0 at node i
u(T, i) = g(i)                                             terminal condition

where:
- H_i: Hamiltonian at node i
- ρ: the discount rate, a number or a function of t and x, with x the node; 0 unless the model has one
- Δ_G = -L, with L = diag(row sums of A) - A the graph Laplacian; σ is the solve's volatility
- ∇_G: Discrete gradient on graph
- Network-specific boundary conditions

Solvers:
- NetworkHJBSolver: integrates the backward system with scipy's `solve_ivp`; it refuses a node BC
- NetworkPolicyIterationHJBSolver: backward Euler, each step by policy iteration; it applies the geometry's node BCs
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from mfgarchon.alg.base_solver import refuse_another_number_of_levels
from mfgarchon.alg.numerical.hjb_solvers.base_hjb import (
    BaseHJBSolver,
    InnerSolveFailure,
    checked_inner_budget,
    density_the_hjb_step_reads,
    discount_factors,
    discount_rate_at,
)
from mfgarchon.alg.numerical.network_solvers.fp_network import (
    network_diffusion,
    refuse_a_problem_a_network_solver_cannot_read,
    refuse_what_a_network_solver_does_not_read,
)
from mfgarchon.geometry.boundary.applicator_graph import GraphApplicator
from mfgarchon.utils.non_finite_read import refuse_a_non_finite_read

if TYPE_CHECKING:
    from collections.abc import Callable

    from mfgarchon.core.mfg_problem import MFGProblem
    from mfgarchon.geometry.graph.network_geometry import NetworkGeometry


#: `_policies_equal`'s bound on a transition rate's change between policy iterations, `np.allclose`'s atol + rtol *
#: |rate|; a policy that has not settled is recorded against the same bound.
_RATES_ATOL = 1e-10
_RATES_RTOL = 1e-5


class NetworkHJBSolver(BaseHJBSolver):
    """
    HJB solver for Mean Field Games on networks.

    Experimental: docs/user/tutorial_network_mfg.md has what it reads and what it refuses. No coupled solve takes a problem
    on a network, ``problem.solve()`` included (#2568).

    Solves the discrete HJB equation:
    -∂u/∂t + ρ u - σ²/2 Δ_G u + H_i(m, ∇_G u, t) = 0

    with σ the solve's volatility and ρ its discount rate: ``volatility=`` and ``discount_rate=`` where they are given,
    else the problem's.

    Required Geometry Traits:
        - SupportsGraphLaplacian: Discrete Laplacian L = D - A for diffusion operators
        - SupportsAdjacency: Adjacency matrix A and neighbor queries for connectivity

    Compatible Geometries:
        - NetworkGeometry (Grid, Random, ScaleFree, Custom networks)
        - MazeGeometry (2D grids with obstacles)
        - Any graph geometry implementing required traits
    """

    # This solver integrates the backward HJB ODE (`_solve_ode` via `solve_ivp`) with terminal data only, so it cannot
    # honor a node BC: `False`. `NetworkPolicyIterationHJBSolver`, which applies them each step, overrides it to `True`.
    _honors_node_bc: bool = False
    # What a solve reads from its problem, refused by name at construction when absent
    _problem_reads: tuple[str, ...] = (
        "geometry.network_data",
        "hamiltonian_class.population_index",
        "source_term_hjb",
        "nonlocal_operator",
    )
    # The problem's sources this solver does not read, refused at construction
    _unread_sources: tuple[str, ...] = ("source_term_hjb", "nonlocal_operator")

    def __init__(
        self,
        problem: MFGProblem,
        scheme: str | type = "RK45",
        tolerance: float = 1e-6,
    ):
        """
        Initialize network HJB solver.

        Args:
            problem: Network MFG problem instance
            scheme: Any ``scipy.integrate.solve_ivp`` method — either a name
                string ("RK45", "BDF", etc.) or an ``OdeSolver`` subclass
                for custom integrators. Default "RK45" (adaptive, O(dt^5)).
            tolerance: ODE solver tolerance (rtol for solve_ivp)
        """
        super().__init__(problem)
        refuse_a_problem_a_network_solver_cannot_read(problem, type(self).__name__, self._problem_reads)
        refuse_what_a_network_solver_does_not_read(problem, type(self).__name__, self._unread_sources)

        self.network_problem = problem
        # The graph is the geometry's; a problem whose geometry is not a network's is refused above
        self.network = cast("NetworkGeometry", problem.geometry)
        self._refuse_a_node_bc_it_does_not_apply(self.network)

        self.scheme = scheme
        self.tolerance = tolerance

        self.num_nodes = self.network.num_nodes
        self.adjacency_matrix = self.network.network_data.adjacency_matrix
        self.laplacian_matrix = self.network.network_data.laplacian_matrix

        # Time discretization
        self.dt = problem.T / problem.Nt
        self.times = np.linspace(0, problem.T, problem.Nt + 1)

        # Solver name
        scheme_name = scheme if isinstance(scheme, str) else scheme.__name__
        self.hjb_method_name = f"NetworkHJB_{scheme_name}"

        # Precompute neighbor lists for Hamiltonian evaluation
        self.gradient_ops: dict[int, list[int]] = {}
        for i in range(self.num_nodes):
            self.gradient_ops[i] = self.network.get_neighbors(i)

    def solve_hjb_system(
        self,
        M_density: np.ndarray | None = None,
        U_terminal: np.ndarray | None = None,
        U_coupling_prev: np.ndarray | None = None,
        volatility: float | np.ndarray | None = None,
        volatility_kind: str | None = None,
        discount_rate: float | Callable | None = None,
    ) -> np.ndarray:
        """
        Solve HJB system on network with given density evolution.

        Args:
            M_density: (Nt+1, num_nodes) density evolution from FP solver
            U_terminal: Terminal condition u(T, i)
            U_coupling_prev: Previous Picard iterate for coupling
            volatility: The SDE volatility sigma, a scalar; the viscous term is ``D Lap_G(u)``, D = sigma^2/2. None
                reads the problem's. For a coupled solve, pass the same sigma to ``FPNetworkSolver.solve_fp_system``.
            volatility_kind: "field" or "tensor" for an array volatility.
            discount_rate: The rate ρ, a number or a function of t and x, with x the node; 0 is no discount, and None
                uses the problem's.

        Returns:
            (Nt+1, num_nodes) value function evolution
        """
        # The solution's row handed at the door, its terminal value or its initial density, is read before any work and
        # refused here if it is not finite; every other array is judged by the step that reads it.
        refuse_a_non_finite_read(
            f"{type(self).__name__}.solve_hjb_system",
            "its door",
            {"U_terminal": U_terminal},
        )
        diffusion = network_diffusion(
            volatility, volatility_kind, problem=self.network_problem, consumer="NetworkHJBSolver.solve_hjb_system"
        )
        # Validate required parameters
        if M_density is None:
            raise ValueError("M_density is required")
        if U_terminal is None:
            raise ValueError("U_terminal is required")

        Nt = self.network_problem.Nt
        refuse_another_number_of_levels(self, "M_density", M_density, Nt)
        rate_at = discount_rate_at(self.network_problem, discount_rate, np.arange(self.num_nodes), type(self).__name__)
        return self._solve_ode(U_terminal, M_density, Nt + 1, diffusion, rate_at)

    def _refuse_a_node_bc_it_does_not_apply(self, geometry: NetworkGeometry) -> None:
        """Refuse a node BC this solver cannot honour. The node BC lives on the geometry
        (GraphGeometry.has_explicit_boundary_conditions), and the ODE path applies only the terminal condition.
        Read at construction: a network a built problem holds refuses a node BC given later.
        `NetworkPolicyIterationHJBSolver` (which applies it) sets `_honors_node_bc`."""
        if not self._honors_node_bc and geometry.has_explicit_boundary_conditions():
            raise NotImplementedError(
                f"{type(self).__name__} does not support node boundary conditions "
                f"(the graph geometry carries an explicit node-BC config). The base network HJB "
                f"integrates the backward ODE with terminal data only and never applies node-BC, so "
                f"it would be silently ignored (Issue #1468, #1456, #1471). Use "
                f"NetworkPolicyIterationHJBSolver, which applies node-BC, or remove the geometry's BC."
            )

    def _evaluate_hamiltonian_batch(self, u: np.ndarray, m: np.ndarray, t: float) -> np.ndarray:
        """Evaluate Hamiltonian at all nodes.

        Returns H_i for i = 0, ..., N-1 as a single array.
        """
        H_class = self.network_problem.hamiltonian_class
        H = np.zeros(self.num_nodes)
        for i in range(self.num_nodes):
            H[i] = float(H_class(x=self.network.node_x(i), m=m, p=u, t=t))
        return H

    def _source_terms(self, m: np.ndarray, t: float) -> np.ndarray:
        """Per-node RHS source terms V(t, i) + f(t, i, m) — node potential + congestion coupling. In mfgarchon's
        convention ``-u_t + H_control = source`` these sit on the RHS, so in reversed time they enter ``du/ds`` with
        the OPPOSITE sign to the control Hamiltonian. Read only by policy evaluation, whose running cost is the
        Lagrangian ``c(alpha) + V + f``.
        """
        # The source V + f_m through the Hamiltonian object, as `_evaluate_hamiltonian_batch` takes it
        # (`network_problem.hamiltonian` -> `hamiltonian_class`), which reads its own population's density.
        H = self.network_problem.hamiltonian_class
        return np.array([H.source_term(x=self.network.node_x(i), m=m, t=t) for i in range(self.num_nodes)])

    def _solve_ode(
        self,
        U_terminal: np.ndarray,
        M_density: np.ndarray,
        n_time_points: int,
        diffusion: float,
        rate_at: Callable[[float], np.ndarray] | None,
    ) -> np.ndarray:
        """Solve HJB backward via scipy.integrate.solve_ivp.

        Reformulates the backward HJB system as an ODE:
            du/ds = -H(u, m(T-s), T-s) - D L u - ρ(T-s) u,  s in [0, T],  u(0) = U_terminal
        with ``D L u = -D Lap_G(u)`` the viscous term, absent at D = 0, and ρ the discount, absent where there is none.

        where s = T - t is the reversed time variable.

        The density is constant over each step of the time grid, the one the step reads (`density_the_hjb_step_reads`),
        so the integrator's order in time is not the solve's. No step of the integrator is longer than one of the grid: it
        would pass over a cost or a rate that lasts one step.
        """
        from scipy.integrate import solve_ivp

        T = self.network_problem.T

        def rhs(s, u_flat):
            # s is forward time in the reversed system: t = T - s
            t_physical = T - s
            # The step whose interval [t_n, t_{n+1}] holds t; a knot belongs to the step above it, and T to the last.
            step = min(int(t_physical / self.dt), n_time_points - 2)
            m = density_the_hjb_step_reads(M_density, step)
            # -u_t + H = 0 with H = control - V - f, added whole. In reversed time s = T - t this is du/ds = -H.
            du = -self._evaluate_hamiltonian_batch(u_flat, m, t_physical)
            if diffusion:
                du -= diffusion * (self.laplacian_matrix @ u_flat)
            if rate_at is not None:
                du -= rate_at(t_physical) * u_flat
            return du

        sol = solve_ivp(
            rhs,
            [0, T],
            U_terminal,
            method=self.scheme,
            t_eval=np.linspace(0, T, n_time_points),
            rtol=self.tolerance,
            atol=self.tolerance * 0.1,
            max_step=self.dt,
        )

        if not sol.success:
            # The integrator stopped short of t = 0. No value is returned for the levels it did not reach.
            from mfgarchon.utils.exceptions import NumericalInstabilityError

            last = float(T - sol.t[-1]) if sol.t.size else float(T)  # sol.t holds only the levels of t_eval it reached
            raise NumericalInstabilityError(
                f"the network HJB's ODE integrator ({self.scheme}) stopped before reaching t = 0; the last time level "
                f"it computed is t = {last:.6g}: {sol.message} No value is returned for the levels below it (#1689)",
                problematic_values={"last level computed": last, "t sought": 0.0, "integrator message": sol.message},
                solver_name=type(self).__name__,
            )

        # sol.y shape: (num_nodes, n_time_points) — reversed time. t_eval covers every level, so a successful
        # solve returns all of them. Flip back to physical time: index 0 = t=0, index -1 = t=T
        return sol.y.T[::-1]  # (n_time_points, num_nodes)


class NetworkPolicyIterationHJBSolver(NetworkHJBSolver):
    """
    Policy iteration solver for network HJB equations.

    Experimental: docs/user/tutorial_network_mfg.md has what it reads and what it refuses. No coupled solve takes a problem
    on a network, ``problem.solve()`` included (#2568).

    Alternates between:
    1. Policy evaluation: Solve linear system for current policy
    2. Policy improvement: Update control policy
    """

    # Policy iteration applies the geometry's node BCs at every timestep, read at each solve: a value that a condition
    # holds is a row of the system.
    _honors_node_bc: bool = True
    _problem_reads = (
        *NetworkHJBSolver._problem_reads,
        "hamiltonian_class.has_custom_hamiltonian",
    )

    def __init__(
        self,
        problem: MFGProblem,
        max_policy_iterations: int = 50,
        policy_tolerance: float = 1e-6,
        on_inner_failure: str = "raise",
        **kwargs: Any,
    ) -> None:
        """
        Initialize policy iteration HJB solver.

        Args:
            problem: Network MFG problem
            max_policy_iterations: Maximum policy iteration steps
            policy_tolerance: Not read; a value other than the default is refused
            on_inner_failure: What a time step whose policy iteration exhausts its budget does: "raise" (the default)
                or "record".
            **kwargs: Additional arguments for base solver
        """
        super().__init__(problem, scheme="BDF", **kwargs)  # Scheme unused — policy iteration overrides solve
        H = problem.hamiltonian_class
        if H is not None and H.has_custom_hamiltonian:
            raise NotImplementedError(
                "NetworkPolicyIterationHJBSolver cannot honour a custom hamiltonian_func: policy "
                "evaluation assembles the built-in control's running cost plus the built-in node "
                "congestion m^2/2, and never reads your H (#1545). Use NetworkHJBSolver, which adds a "
                "custom H whole with any solve_ivp scheme but does not support node BCs, or drop "
                "hamiltonian_func."
            )

        self.on_inner_failure = on_inner_failure
        self.max_policy_iterations = checked_inner_budget(
            max_policy_iterations, "max_policy_iterations", "NetworkPolicyIterationHJBSolver"
        )
        self.policy_tolerance = policy_tolerance
        # policy_tolerance is not read: policy iteration stops when the rates settle (`_policies_equal`). A value other
        # than the default is refused.
        if policy_tolerance != 1e-6:
            raise NotImplementedError(
                f"NetworkPolicyIterationHJBSolver(policy_tolerance={policy_tolerance}) is not "
                "implemented (Issue #1426): policy iteration terminates when the policy stops "
                "changing (exact convergence), not on a value tolerance, so policy_tolerance is "
                "never used. Omit it (default 1e-6); use max_policy_iterations to bound the loop."
            )
        self.hjb_method_name = "NetworkHJB_PolicyIteration"

        # Current policy: the full transition-rate vector alpha*_i per node, not a single dominant action — finite-state
        # control is a full rate row over neighbors.
        self.current_rates: dict[int, np.ndarray] = {}

    def solve_hjb_system(
        self,
        M_density: np.ndarray | None = None,
        U_terminal: np.ndarray | None = None,
        U_coupling_prev: np.ndarray | None = None,
        volatility: float | np.ndarray | None = None,
        volatility_kind: str | None = None,
        discount_rate: float | Callable | None = None,
    ) -> np.ndarray:
        """Solve HJB using policy iteration; ``volatility`` and ``discount_rate`` as `NetworkHJBSolver.solve_hjb_system`
        reads them."""
        # The geometry's node BCs, which a network a built problem holds keeps as its problem was built with
        node_bc = GraphApplicator.of_the_geometry(self.network)
        # The solution's row handed at the door, its terminal value or its initial density, is read before any work and
        # refused here if it is not finite; every other array is judged by the step that reads it.
        refuse_a_non_finite_read(
            f"{type(self).__name__}.solve_hjb_system",
            "its door",
            {"U_terminal": U_terminal},
        )
        diffusion = network_diffusion(
            volatility,
            volatility_kind,
            problem=self.network_problem,
            consumer="NetworkPolicyIterationHJBSolver.solve_hjb_system",
        )
        # Validate required parameters
        if M_density is None:
            raise ValueError("M_density is required")
        if U_terminal is None:
            raise ValueError("U_terminal is required")

        # Nt = number of time intervals
        # n_time_points = Nt + 1 (number of time knots including t=0 and t=T)
        Nt = self.network_problem.Nt
        refuse_another_number_of_levels(self, "M_density", M_density, Nt)
        n_time_points = Nt + 1
        U = np.zeros((n_time_points, self.num_nodes))

        # Set terminal condition at index Nt (last time point)
        U[Nt, :] = U_terminal

        # Backward time stepping with policy iteration
        # Nt steps from index (Nt-1) down to 0
        self._begin_inner_solve_record()
        discount = discount_factors(self.network_problem, discount_rate, np.arange(self.num_nodes), type(self).__name__)
        for n in range(Nt - 1, -1, -1):
            t = self.times[n]
            m_current = density_the_hjb_step_reads(M_density, n)

            held = {} if node_bc is None else node_bc.held_values(t)
            u_next = U[n + 1] if discount is None else discount[n] * U[n + 1]
            U[n, :] = self._policy_iteration_step(u_next, m_current, t, diffusion, t_idx=n, held=held)

            # A CUSTOM rule reads the solved values, so it is applied to them
            if node_bc is not None:
                U[n, :] = node_bc.apply_hjb(U[n, :], t)

        return U

    def _policy_iteration_step(
        self,
        u_next: np.ndarray,
        m: np.ndarray,
        t: float,
        diffusion: float,
        t_idx: int = -1,
        *,
        held: dict[int, float],
    ) -> np.ndarray:
        """Single backward time step via Howard policy iteration. ``u_next`` is the next level, times 1 - dt ρ under a
        discount.

        The "policy" is the full transition-rate vector ``alpha*(u) = H.optimal_control`` (not a single dominant
        action). Each iteration solves the linear policy-evaluation
        ``(I/dt + L^pi + D L) u = u_next/dt + c(alpha) + source``, then recomputes the rates, until they stabilize.
        At the fixed point this is the backward-Euler discretization of the HJB that `NetworkHJBSolver` integrates:
        with the generator's action ``= 2*H_control`` and ``c = H_control`` the row reads
        ``-du/dt + ρ u = -H_control + source``. The nodes of ``held`` take the value given there, and the others read it.
        """
        self._initialize_policy(u_next, m, t)
        u_current = u_next.copy()
        for _policy_iter in range(self.max_policy_iterations):
            u_new = self._policy_evaluation(u_next, m, t, diffusion, held)
            old_rates = self.current_rates
            self._policy_improvement(u_new, m, t)
            u_current = u_new
            if self._policies_equal(old_rates, self.current_rates):
                break
        else:
            # The rates did not settle within the budget, so the value is not the policy-iteration fixed point. The
            # residual is the stopping test's own quantity, so it is compared with 1: `np.allclose` bounds a change by
            # atol + rtol * |rate|, not by atol alone.
            change = max(
                float(
                    np.max(
                        np.abs(old_rates[i] - self.current_rates[i])
                        / (_RATES_ATOL + _RATES_RTOL * np.abs(self.current_rates[i]))
                    )
                )
                for i in range(self.num_nodes)
            )
            self._inner_solve_failed(
                InnerSolveFailure(
                    t_idx=t_idx,
                    residual=change,
                    tolerance=1.0,
                    steps=self.max_policy_iterations,
                    reason="policy iteration budget exhausted",
                    measure=(
                        "the largest ratio of a transition rate's change at the last iteration to the bound the "
                        f"stopping test allows it, {_RATES_ATOL:g} + {_RATES_RTOL:g} * |rate|"
                    ),
                )
            )
        return u_current

    def _rates_at(self, u: np.ndarray, m: np.ndarray, t: float) -> dict[int, np.ndarray]:
        """Full transition-rate vector ``alpha*_i`` for every node from the single-source Hamiltonian."""
        H = self.network_problem.hamiltonian_class
        if H is None:
            raise RuntimeError(
                "NetworkPolicyIterationHJBSolver requires a wired hamiltonian_class (Issue #1474). "
                "The legacy edge-cost policy evaluation assembled a singular row-sum-zero system "
                "(returned NaN); a problem on a network binds the NetworkHamiltonian it is given (#1472)."
            )
        from mfgarchon.core.hamiltonian import checked_control

        return {
            i: checked_control(
                H.optimal_control(x=self.network.node_x(i), m=m, p=u, t=t),
                u,
                reader="NetworkPolicyIterationHJBSolver",
                source=H,
                m=m,
            )
            for i in range(self.num_nodes)
        }

    def _initialize_policy(self, u: np.ndarray, m: np.ndarray, t: float) -> None:
        self.current_rates = self._rates_at(u, m, t)

    def _policy_improvement(self, u: np.ndarray, m: np.ndarray, t: float) -> None:
        self.current_rates = self._rates_at(u, m, t)

    def _policy_evaluation(
        self, u_next: np.ndarray, m: np.ndarray, t: float, diffusion: float, held: dict[int, float]
    ) -> np.ndarray:
        """Solve ``(I/dt + L^pi + D L) u = u_next/dt + c(alpha) + source`` for the frozen rate policy, with the ``u_next``
        of `_policy_iteration_step`.

        ``D L`` is the viscous term, L the problem's graph Laplacian; it keeps the matrix an M-matrix (off-diagonals
        <= 0, rows summing to 0), and is not added at D = 0.

        ``L^pi = -Q^pi`` is the policy-weighted graph Laplacian (``A_ii = 1/dt + sum_j alpha_ij``,
        ``A_ij = -alpha_ij``) — a strictly diagonally-dominant M-matrix, non-singular for any ``alpha >= 0``.
        ``c_i(alpha) = 0.5 * sum_j alpha_ij^2 / w_ij`` is the control cost; ``source = V + coupling``. A node of
        ``held`` has the row ``u_i = held[i]`` instead.
        """
        A = sp.lil_matrix((self.num_nodes, self.num_nodes))
        b = np.zeros(self.num_nodes)
        source = self._source_terms(m, t)
        for i in range(self.num_nodes):
            alpha_i = self.current_rates[i]
            A[i, i] = 1.0 / self.dt
            control_cost = 0.0
            for j in self.gradient_ops[i]:
                a = float(alpha_i[j])
                if a > 0.0:
                    A[i, i] += a
                    A[i, j] -= a
                    w = self.network.network_data.get_edge_weight(i, j)
                    control_cost += 0.5 * a * a / w
            # b: u_next/dt + L(alpha), with L = c(alpha) + V + f the cost-signed running cost. At the optimal-policy
            # fixed point (generator action = 2*H_control, c = H_control) this reduces to (u_i - u_next)/dt = -H_control
            # + V + f = -H.
            b[i] = u_next[i] / self.dt + control_cost + source[i]
        A_csr = A.tocsr() + diffusion * self.laplacian_matrix if diffusion else A.tocsr()
        if held:
            nodes = list(held)
            A_csr = A_csr.tolil()
            A_csr[nodes] = sp.identity(self.num_nodes, format="csr")[nodes]
            A_csr = A_csr.tocsr()
            b[nodes] = list(held.values())
        return np.asarray(spsolve(A_csr, b))

    def _policies_equal(self, rates1: dict[int, np.ndarray], rates2: dict[int, np.ndarray]) -> bool:
        """Two rate policies are equal when every node's rate vector matches."""
        return all(np.allclose(rates1[i], rates2[i], rtol=_RATES_RTOL, atol=_RATES_ATOL) for i in range(self.num_nodes))
