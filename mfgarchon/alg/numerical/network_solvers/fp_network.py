"""
Fokker-Planck Solver for Networks/Graphs.

The Fokker-Planck equation of a Mean Field Game on a graph.

Mathematical formulation:
∂m/∂t - div_G(m ∇_G H_p) - σ²/2 Δ_G m = 0  on network
m(0, i) = m_0(i)                             initial condition

where:
- div_G: Graph divergence operator
- Δ_G: Graph Laplacian operator
- H_p: Derivative of Hamiltonian w.r.t. momentum
- σ: Volatility, D = σ²/2
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from mfgarchon.alg.numerical.fp_solvers.base_fp import BaseFPSolver, DriftConvention
from mfgarchon.geometry.boundary.applicator_graph import GraphApplicator
from mfgarchon.utils.mfg_logging import get_logger
from mfgarchon.utils.non_finite_read import refuse_a_non_finite_read
from mfgarchon.utils.numerical import clip_nonnegative_or_raise
from mfgarchon.utils.numerical.volatility import diffusion_from_volatility
from mfgarchon.utils.pde_coefficients import resolve_volatility_override

_logger = get_logger(__name__)

# The network path's own threshold, above the shared default: the mass that a clip adds here runs continuously from
# round-off to O(1), and the default refuses solves whose mass drift is small. It is a line and not a separation, since
# on scale-free networks the sound and the failed solves meet (#1758). It was chosen by measurement for the transition
# rates as they are computed now, so measure again if their computation changes.
_MAX_NETWORK_CLIP_FABRICATION = 1e-4

if TYPE_CHECKING:
    from collections.abc import Callable

    from mfgarchon.core.mfg_problem import MFGProblem
    from mfgarchon.geometry.graph.network_geometry import NetworkGeometry


def refuse_a_problem_a_network_solver_cannot_read(problem: Any, solver: str, reads: tuple[str, ...]) -> None:
    """Refuse by name, at construction, a problem that lacks an attribute a network solver reads from it. ``reads`` are
    dotted attribute paths on the problem."""
    missing = []
    for path in reads:
        held = problem
        try:
            for name in path.split("."):
                held = getattr(held, name)
        except AttributeError:
            missing.append(path)
    if missing:
        raise NotImplementedError(
            f"{solver} reads {', '.join(missing)} from its problem, which this {type(problem).__name__} on a "
            f"{type(problem.geometry).__name__} lacks. A network solve takes a problem on a network geometry with a "
            "NetworkHamiltonian, which the problem binds (#1472, Issue #2045)."
        )


def network_diffusion(
    volatility: float | np.ndarray | None, volatility_kind: str | None, *, problem: Any, consumer: str
) -> float:
    """The network diffusion ``D = sigma^2/2`` a network solve reads, the one owner FP and the HJB solvers share.

    The volatility is the one a solve reads: the per-solve override, else the problem's own. The HJB is
    ``-u_t - D Lap_G(u) + H = 0`` with ``Lap_G = -L``, ``L = deg - A`` the problem's graph Laplacian, the operator
    ``FPNetworkSolver`` applies as ``D Lap_G(m)``. A scalar only: an array or callable volatility is refused.
    """
    volatility, _ = resolve_volatility_override(volatility, volatility_kind, problem=problem, consumer=consumer)
    if volatility is None:
        return 0.0
    if isinstance(volatility, np.ndarray) or callable(volatility):
        raise NotImplementedError(
            f"{consumer} takes a scalar volatility: a spatially varying or callable one is not supported on a "
            "network (Issue #1544)."
        )
    return float(diffusion_from_volatility(float(volatility)))


def refuse_what_a_network_solver_does_not_read(problem: Any, solver: str, sources: tuple[str, ...]) -> None:
    """Refuse by name, at construction, an input of ``problem`` that ``solver`` does not read: one of the problem's
    ``sources`` that it was given; a `NetworkHamiltonian`'s ``hamiltonian_dm_func``, which no network solver reads;
    and a ``population_index`` other than 0, since a network solver hands one population's density. A second
    population and common noise are refused where every route refuses them, by the problem's own declaration
    (`refuse_what_this_route_does_not_read`)."""
    unread = [f"{name}=" for name in sources if getattr(problem, name) is not None]
    hamiltonian = problem.hamiltonian_class
    if hamiltonian.has_custom_dm:
        unread.append("NetworkHamiltonian(hamiltonian_dm_func=...)")
    if hamiltonian.population_index != 0:
        unread.append(f"NetworkHamiltonian(population_index={hamiltonian.population_index})")
    if unread:
        raise NotImplementedError(
            f"{solver} does not read {', '.join(unread)}, which this problem was given; it would be dropped from the "
            "solve. Remove it (#1472)."
        )


class FPNetworkSolver(BaseFPSolver):
    """
    Fokker-Planck solver for Mean Field Games on networks.

    Experimental: docs/user/tutorial_network_mfg.md has what it reads and what it refuses. No coupled solve takes a problem
    on a network, ``problem.solve()`` included (#2568).

    Solves the discrete FP equation:
    ∂m/∂t - div_G(m ∇_G H_p) - σ²/2 Δ_G m = 0

    with network-specific operators and mass conservation.

    Required Geometry Traits:
        - SupportsGraphLaplacian: Discrete Laplacian Δ_G for diffusion term (σ²/2) Δ_G m
        - SupportsAdjacency: Adjacency matrix for graph divergence operators

    Compatible Geometries:
        - NetworkGeometry (Grid, Random, ScaleFree, Custom networks)
        - MazeGeometry (2D grids with obstacles)
        - Any graph geometry implementing required traits

    Note:
        Uses trait-based graph operators for discrete density evolution on networks.
        Trait validation occurs at problem/geometry level.
        Mass conservation enforced through discrete operators.
    """

    # consumes the value function U via `potential_field`
    _drift_convention = DriftConvention.VALUE_FUNCTION

    # Node BCs: the network BC model is the geometry's `GraphBCConfig`, node-level and without `segments`, so the
    # inherited `_validate_bc_support` (which returns when `bc` has no `segments`) checks nothing here. This solver
    # applies the node BC to the density at each step through the geometry's node-BC applicator, read at each solve
    # (`GraphApplicator.of_the_geometry`).

    def __init__(
        self,
        problem: MFGProblem,
        scheme: str = "explicit",
        diffusion_coefficient: float | None = None,
        cfl_factor: float = 0.5,
        max_iterations: int = 1000,
        tolerance: float = 1e-6,
    ):
        """
        Initialize network FP solver.

        Args:
            problem: Network MFG problem instance
            scheme: Time discretization ("explicit" or "implicit"). "implicit" treats the diffusion implicitly and the
                drift explicitly, so it too needs a small enough step.
            diffusion_coefficient: Network diffusion coefficient D = σ²/2. If None (default), the problem's volatility
                gives it, the one the HJB solvers read, at each solve. One that disagrees with the problem's
                volatility is refused, when the solver is built and at each solve. A solve handed `volatility=σ` reads
                that instead, as the HJB solvers do.
            cfl_factor: CFL stability factor for explicit schemes
            max_iterations: Not read; a value other than the default is refused
            tolerance: Not read; a value other than the default is refused
        """
        super().__init__(problem)
        refuse_a_problem_a_network_solver_cannot_read(
            problem,
            "FPNetworkSolver",
            (
                "geometry.network_data",
                "hamiltonian_class.has_custom_hamiltonian",
                "hamiltonian_class.has_custom_dm",
                "hamiltonian_class.population_index",
                "source_term_fp",
            ),
        )
        refuse_what_a_network_solver_does_not_read(problem, "FPNetworkSolver", ("source_term_fp",))

        self.network_problem = problem
        H = problem.hamiltonian_class
        if H is not None and H.has_custom_hamiltonian:
            raise NotImplementedError(
                "FPNetworkSolver cannot honour a custom hamiltonian_func: its transition rates come "
                "from NetworkHamiltonian.optimal_control, which uses the built-in control whatever H "
                "you supplied (#1545), so the density would move by a different control than the HJB "
                "solved. Until #1545 lands, a custom network H is usable only for a standalone "
                "NetworkHJBSolver solve on a geometry without node BCs."
            )

        # The geometry's node BC, through GraphApplicator. ABSORBING nodes are exits (their mass leaves, m -> 0),
        # applied to the density field each step; DIRICHLET / NEUMANN are no-ops on density.

        self.scheme = scheme
        # Any other scheme is refused.
        if scheme not in ("explicit", "implicit"):
            raise NotImplementedError(
                f"FPNetworkSolver(scheme={scheme!r}) is not supported (Issue #1541). Only 'explicit' "
                f"and 'implicit' are implemented; 'upwind' was a proven identity map (no transport) "
                f"and would duplicate 'explicit' if fixed, and 'flow' was never implemented. "
                f"Use scheme='explicit'."
            )
        # The highest drift this instance has reported; see the report site.
        self._reported_mass_drift = 0.0
        self._given_coefficient = diffusion_coefficient
        self._the_network_diffusion()
        self.cfl_factor = cfl_factor
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        # The implicit step is a direct sparse solve and reads neither max_iterations nor tolerance, so a value other
        # than the default is refused.
        if max_iterations != 1000:
            raise NotImplementedError(
                f"FPNetworkSolver(max_iterations={max_iterations}) is not implemented (Issue #1426): "
                "the implicit scheme is a direct sparse solve (spsolve), not iterative, so "
                "max_iterations is never used. Omit it (default 1000)."
            )
        if tolerance != 1e-6:
            raise NotImplementedError(
                f"FPNetworkSolver(tolerance={tolerance}) is not implemented (Issue #1426): the "
                "implicit scheme is a direct sparse solve, so there is no iterative tolerance. Omit "
                "it (default 1e-6)."
            )
        self._current_rates: dict | None = None  # precomputed per timestep

        # The graph is the geometry's
        self.network = cast("NetworkGeometry", problem.geometry)
        self.num_nodes = self.network.num_nodes
        self.adjacency_matrix = self.network.network_data.adjacency_matrix
        self.laplacian_matrix = self.network.network_data.laplacian_matrix

        # Time discretization
        self.dt = problem.T / problem.Nt
        self.times = np.linspace(0, problem.T, problem.Nt + 1)

        # Solver name
        self.fp_method_name = f"NetworkFP_{scheme}"

        # Initialize discrete operators
        self._initialize_network_operators()

    def _initialize_network_operators(self):
        """Initialize network-specific discrete operators."""
        # Graph divergence operator structure
        self.divergence_ops = {}
        for i in range(self.num_nodes):
            neighbors = self.network.get_neighbors(i)
            self.divergence_ops[i] = neighbors

    @property
    def diffusion_coefficient(self) -> float:
        """The D a solve handed no volatility reads, resolved now from the problem's volatility. Read-only: the
        problem's volatility is its one source."""
        return self._the_network_diffusion()

    def _the_network_diffusion(
        self, volatility: Any = None, volatility_kind: str | None = None, consumer: str = "FPNetworkSolver"
    ) -> float:
        """The D a solve reads, resolved when it is read through the owner the HJB solvers read (`network_diffusion`): a
        volatility handed to the solve; else the problem's volatility, which ``diffusion_coefficient``, when this
        solver was given one, must agree with, or it is refused by name."""
        diffusion = network_diffusion(volatility, volatility_kind, problem=self.network_problem, consumer=consumer)
        given = self._given_coefficient
        if volatility is None and volatility_kind is None and given is not None:
            if not math.isclose(given, diffusion, rel_tol=1e-12, abs_tol=0.0):
                raise ValueError(
                    f"FPNetworkSolver(diffusion_coefficient={given!r}) disagrees with the problem's volatility, whose "
                    f"diffusion is D = sigma^2/2 = {diffusion!r}: the network diffusion has one source. Drop "
                    f"diffusion_coefficient= to read the problem's, or "
                    f"{self.network_problem._how_to_set_the_diffusion('diffusion_coefficient')} (#1472)."
                )
        return diffusion

    def prescribed_density(self, level: int) -> tuple[np.ndarray, np.ndarray] | None:
        """None when the network carries no node BC, where the step applies none. With one, refused: the step holds an
        ABSORBING node at 0 and a SOURCE node at its value, and naming them would need three things the step does not
        share -- a SOURCE value is read at t_n for level n + 1, a CUSTOM rule reads the field the step hands it, and
        the conditions apply in order, the last write winning. A graph whose node BCs are DIRICHLET or NEUMANN only,
        which do not touch the density, is refused too."""
        if GraphApplicator.of_the_geometry(self.network) is None:
            return None
        raise NotImplementedError(
            f"{type(self).__name__}.prescribed_density: this network carries node boundary conditions, and the step "
            "holds an ABSORBING node at 0 and a SOURCE node at its value. Naming them would need three things the step "
            "does not share: a SOURCE value read at t_n for level n + 1, a CUSTOM rule that reads the field it is "
            "handed, and the conditions' order, the last write winning. A graph whose node BCs are DIRICHLET or NEUMANN "
            "only, which do not touch the density, is refused too (#2991)."
        )

    def solve_fp_system(
        self,
        M_initial: np.ndarray | None = None,
        potential_field: np.ndarray | Callable | None = None,
        volatility: float | np.ndarray | Callable | None = None,
        show_progress: bool | None = None,
        *,
        volatility_kind: str | None = None,
    ) -> np.ndarray:
        """
        Solve FP system on network with unified drift and diffusion API.

        Args:
            M_initial: Initial density m_0(i).
            potential_field: Value function U(t, i) specification (optional):
                - None: Zero drift (pure diffusion on network).
                - np.ndarray: Value function array, shape (Nt+1, num_nodes).
                  The solver differentiates U internally to compute drift.
                - Callable: not supported.
            volatility: SDE volatility sigma (optional); D = sigma^2/2 internally:
                - None: the problem's volatility, through `network_diffusion`, which a given
                  `diffusion_coefficient` must agree with.
                - float: constant SDE volatility sigma; the diffusion is D = sigma^2/2.
                - np.ndarray/Callable: refused.
            volatility_kind: "field" or "tensor" for an array volatility; read by the shared override rule, which this
                solver then refuses for any array.
            show_progress: Whether to display progress bar for timesteps.

        Returns:
            (Nt+1, num_nodes) density evolution.
        """
        # The geometry's node BCs, which a network a built problem holds keeps as its problem was built with
        node_bc = GraphApplicator.of_the_geometry(self.network)
        # The solution's row handed at the door, its terminal value or its initial density, is read before any work and
        # refused here if it is not finite; every other array is judged by the step that reads it.
        refuse_a_non_finite_read(
            f"{type(self).__name__}.solve_fp_system",
            "its door",
            {"M_initial": M_initial},
        )
        # Validate required parameter
        if M_initial is None:
            raise ValueError("M_initial is required")

        # Handle potential_field parameter (U-semantic: value function that the
        # solver differentiates internally to compute the drift velocity).
        if potential_field is None:
            # Zero drift (pure diffusion): create zero U field for internal use
            # Use n_time_points = problem.Nt + 1 for consistency
            n_time_points = self.network_problem.Nt + 1
            effective_U = np.zeros((n_time_points, self.num_nodes))
        elif isinstance(potential_field, np.ndarray):
            # Precomputed value function field
            effective_U = potential_field
        elif callable(potential_field):
            # A callable value function
            raise NotImplementedError(
                "FPNetworkSolver does not yet support callable potential_field. "
                "Pass precomputed value function as np.ndarray. "
                "Support for callable potential_field coming in Phase 2."
            )
        else:
            raise TypeError(f"potential_field must be None, np.ndarray, or Callable, got {type(potential_field)}")

        # The D this solve reads, resolved now through the owner the HJB solvers read: a volatility handed to the solve,
        # else the problem's, which a given diffusion_coefficient must agree with.
        diffusion = self._the_network_diffusion(volatility, volatility_kind, consumer="FPNetworkSolver.solve_fp_system")
        if self.scheme == "explicit":
            max_degree = np.max(np.array(self.adjacency_matrix.sum(axis=1)).flatten())
            dt_stable = self.cfl_factor / (max_degree * diffusion + 1e-12)
            if self.dt > dt_stable:
                print(f"Warning: dt={self.dt:.2e} > dt_stable={dt_stable:.2e}")

        # n_time_points = problem.Nt + 1 (number of time knots including t=0 and t=T)
        # n_intervals = problem.Nt (number of time intervals between knots)
        n_intervals = self.network_problem.Nt
        n_time_points = n_intervals + 1
        M = np.zeros((n_time_points, self.num_nodes))

        # Set initial condition
        M[0, :] = M_initial

        # M[0] keeps the caller's mass: the FP equation is linear in m, so a rescale would be the evolution of another
        # density.

        # Forward time stepping with progress bar
        from mfgarchon.utils.progress import create_progress_bar, should_show_progress

        # Forward FP loop: n_intervals steps (problem.Nt) from t=0 to t=T
        timestep_range = create_progress_bar(
            range(n_intervals),
            verbose=should_show_progress(show_progress),
            desc="FP (forward)",
        )

        for n in timestep_range:
            t = self.times[n]

            # Current value function for drift computation
            u_current = effective_U[n, :]

            # Precompute transition rates via H.optimal_control
            self._current_rates = self._precompute_transition_rates(M[n, :], u_current, t)

            # Solve single time step
            if self.scheme == "explicit":
                M[n + 1, :] = self._explicit_step(M[n, :], u_current, t, diffusion)
            else:  # implicit
                M[n + 1, :] = self._implicit_step(M[n, :], u_current, t, diffusion)

            # The clip refuses a step that would add mass past the threshold; neither the clip nor the solve rescales.
            # The node masses are the mass functional here (`np.sum`), so the ratio needs no weights.
            M[n + 1, :] = clip_nonnegative_or_raise(
                M[n + 1, :],
                context=f"Network FP solve: at step {n + 1}/{n_intervals}, scheme={self.scheme!r}",
                remedy=(
                    "Increase Nt. Switching to implicit does not help -- it raises "
                    "earlier on the same configuration, because its drift term is explicit "
                    "too. Lowering the diffusion coefficient does clear the gate "
                    "eventually (measured: at u=50 the fabricated fraction falls with D and "
                    "the solve completes at D <= 1e-4), but D is physics rather than a "
                    "discretisation knob -- changing it answers a different question."
                    if self.scheme == "explicit"
                    else "Increase Nt. Despite the name, `_implicit_step` is IMEX: only "
                    "the diffusion is solved implicitly, and the drift term is explicit "
                    "(see `_implicit_step`, 'Drift terms (explicit for simplicity)'), so it "
                    "carries a forward-Euler restriction. Measured on a 5x5 grid at D=0.1: "
                    "Nt=3 stops at 10.991%, Nt=20 and Nt=100 both complete."
                ),
                threshold=_MAX_NETWORK_CLIP_FABRICATION,
            )

            # Apply the geometry's node BC to the density field (ABSORBING -> the exit node's mass leaves, m -> 0).
            # DIRICHLET / NEUMANN are no-ops on density.
            if node_bc is not None:
                M[n + 1, :] = node_bc.apply_fp(M[n + 1, :], t)

        # The scheme conserves mass by construction; the drift over the solve is reported and nothing is rescaled.
        #
        # A logger rather than `warnings.warn`, whose filter keys on the message: the message holds the drift, so a
        # coupled solve would warn at every Picard iteration.
        #
        # Not gated on the node BC: with an ABSORBING or SOURCE node the mass legitimately changes, and the drift is
        # then what was absorbed or added. The message says what the number is rather than calling it an error, because
        # only the caller knows which of the two they configured.
        mass_initial = float(np.sum(M[0, :]))
        if mass_initial > 0:
            mass_final = float(np.sum(M[-1, :]))
            drift = abs(mass_final - mass_initial) / mass_initial
            # Report the first drift and any escalation, not every call: a coupled solve invokes this once per Picard
            # iteration. A drift that grows is worth another line; one that repeats is not.
            if drift > 1e-6 and drift > self._reported_mass_drift * 1.05:
                self._reported_mass_drift = drift
                _logger.warning(
                    "Network FP solve: total mass changed by %.3f%% over the solve "
                    "(%.6g -> %.6g). With an absorbing or source node this is the boundary "
                    "flux and is expected. Without one it is the scheme losing mass, and the "
                    "density returned carries that drift rather than being rescaled to hide "
                    "it (Issue #1683). Repeats are suppressed unless the drift grows.",
                    drift * 100.0,
                    mass_initial,
                    mass_final,
                )

        return M

    def _explicit_step(self, m_current: np.ndarray, u_current: np.ndarray, t: float, diffusion: float) -> np.ndarray:
        """Explicit time step for network FP equation."""
        m_next = m_current.copy()

        # Compute flows for each node
        for i in range(self.num_nodes):
            neighbors = self.divergence_ops[i]

            # Diffusion term: -σ²/2 * Δ_G m
            diffusion_term = 0.0
            for j in neighbors:
                edge_weight = self.network.network_data.get_edge_weight(i, j)
                diffusion_term += edge_weight * (m_current[j] - m_current[i])
            diffusion_term *= diffusion

            # Drift term: -div_G(m ∇_G H_p)
            drift_term = self._compute_drift_term(i, m_current, u_current, t)

            # Forward Euler step
            m_next[i] = m_current[i] + self.dt * (diffusion_term + drift_term)

        return m_next

    def _implicit_step(self, m_current: np.ndarray, u_current: np.ndarray, t: float, diffusion: float) -> np.ndarray:
        """Implicit time step for network FP equation."""
        # Build linear system for implicit step
        A = sp.lil_matrix((self.num_nodes, self.num_nodes))
        b = m_current.copy()

        for i in range(self.num_nodes):
            neighbors = self.divergence_ops[i]

            # Diagonal term
            A[i, i] = 1.0

            # Diffusion terms (implicit)
            for j in neighbors:
                edge_weight = self.network.network_data.get_edge_weight(i, j)
                coeff = self.dt * diffusion * edge_weight

                A[i, i] += coeff
                A[i, j] -= coeff

            # Drift terms (explicit for simplicity)
            drift_term = self._compute_drift_term(i, m_current, u_current, t)
            b[i] += self.dt * drift_term

        # Solve linear system
        A = A.tocsr()
        m_next = spsolve(A, b)
        # Ensure result is numpy array
        # scipy.sparse may return a matrix
        if hasattr(m_next, "toarray"):
            m_next = m_next.toarray().flatten()
        m_next = np.asarray(m_next)

        return m_next

    def _precompute_transition_rates(self, m: np.ndarray, u: np.ndarray, t: float) -> dict:
        """Precompute transition rates alpha[i][j] for all nodes.

        Uses H.optimal_control(). Returns dict mapping node i -> {j: alpha_ij} for all neighbors j.
        """
        from mfgarchon.core.hamiltonian import checked_control

        H_class = self.network_problem.hamiltonian_class
        rates = {}
        for i in range(self.num_nodes):
            neighbors = self.divergence_ops.get(i, [])
            if H_class is None:
                # A problem on a network binds the NetworkHamiltonian it is given (`hamiltonian_class`), so this is
                # unreachable.
                raise RuntimeError(
                    "FPNetworkSolver: problem.hamiltonian_class is None. The network transition rates "
                    "must come from the single-source NetworkHamiltonian.optimal_control (Issue #1474). "
                    "A problem on a network binds the NetworkHamiltonian it is given (#1472)."
                )
            alpha = checked_control(
                H_class.optimal_control(x=self.network.node_x(i), m=m, p=u, t=t),
                u,
                reader="FPNetworkSolver",
                source=H_class,
                m=m,
            )
            # `alpha[j] > 0` below would drop a NaN rate and read it as no transition, so a NaN value field would give a
            # finite M. The rates the step uses are refused here if one is not finite, after the value field they are
            # read from: at the node, which every rate out of it reads, and at each neighbour, which the rate into it
            # reads. Each is named by its own node and the rate that reads it. A node with no neighbours has no rate out
            # of it, so nothing reads its value there.
            if neighbors:
                values = np.asarray(u, dtype=float)
                reads = {f"potential_field at node {i}, read for the rates out of node {i}": values[i]}
                reads.update(
                    {
                        f"potential_field at node {j}, read for the rate out of node {i} into node {j}": values[j]
                        for j in neighbors
                    }
                )
                reads.update({f"the transition rate out of node {i} into node {j}": alpha[j] for j in neighbors})
                refuse_a_non_finite_read("FPNetworkSolver", f"t={t:g}", reads)
            rates[i] = {j: float(alpha[j]) for j in neighbors if alpha[j] > 0}
        return rates

    def _compute_drift_term(self, node: int, m: np.ndarray, u: np.ndarray, t: float) -> float:
        """Compute drift term for FP equation at given node.

        Uses precomputed rates from _precompute_transition_rates. Raises if they were not precomputed.
        """
        if self._current_rates is not None:
            # Use precomputed rates: inflow - outflow
            outflow = sum(rate * m[node] for rate in self._current_rates.get(node, {}).values())
            inflow = sum(
                self._current_rates.get(j, {}).get(node, 0.0) * m[j] for j in self.divergence_ops.get(node, [])
            )
            return inflow - outflow

        # solve_fp_system precomputes self._current_rates before each step, so reaching here means the caller stepped
        # without it.
        raise RuntimeError(
            "FPNetworkSolver._compute_drift_term: transition rates were not precomputed "
            "(self._current_rates is None). Call solve_fp_system (which precomputes rates via "
            "H.optimal_control each step) rather than stepping directly (Issue #1546 / #1474)."
        )

    def forward_step(self, m_prev: np.ndarray, u_current: np.ndarray, dt: float) -> np.ndarray:
        """Not implemented: it raises. Use solve_fp_system, which precomputes the transition rates and applies the
        node BC at each step.
        """
        raise NotImplementedError(
            "FPNetworkSolver.forward_step is not implemented consistently with solve_fp_system "
            "(it skips rate precomputation and the node-BC / mass-renorm gate, Issue #1546). "
            "Use solve_fp_system(M_initial=..., ...) for network FP time stepping."
        )


# Alias
NetworkFPSolver = FPNetworkSolver
