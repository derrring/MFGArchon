"""
Network Mean Field Games Problem Formulation.

This module implements MFG problems on network/graph structures, extending
the continuous MFG framework to discrete network domains.

Mathematical Framework:
- State space: Discrete nodes of the network
- Density evolution: Network flow dynamics on edges
- HJB equation: Discrete optimal control on graphs
- Coupling: Local interactions at nodes and along edges

Key differences from continuous MFG:
- Spatial derivatives → Graph discrete derivatives (differences)
- Laplacian operator → Graph Laplacian matrix
- Continuous density → Discrete node masses/flows
- Boundary conditions → Network boundary nodes
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from mfgarchon.core.hamiltonian import (
    HamiltonianBase,
)
from mfgarchon.types.callable_protocols import (
    NETWORK_HAMILTONIAN_SLOTS,
    NODE_INTERACTION_SLOTS,
    NODE_POTENTIAL_SLOTS,
    BoundCallable,
    Slots,
    bound_attribute,
)

if TYPE_CHECKING:
    from mfgarchon.geometry.graph.network_geometry import NetworkData, NetworkGeometry
    from mfgarchon.types.callable_protocols import Slots


# The network's user callables and their slots (#2375 ruling 8), bound by `NetworkHamiltonian`.
_USER_CALLABLE_SLOTS = {
    "_hamiltonian_func": NETWORK_HAMILTONIAN_SLOTS,
    "_hamiltonian_dm_func": NETWORK_HAMILTONIAN_SLOTS,
    "_node_potential": NODE_POTENTIAL_SLOTS,
    "_node_interaction": NODE_INTERACTION_SLOTS,
}


class NetworkHamiltonian(HamiltonianBase):
    """HamiltonianBase subclass for finite-state MFG on graphs.

    Issue #910: Wraps network Hamiltonian logic in the class-based API.
    Accepts either a callable H(t, node, neighbors, p, m) or provides
    a default quadratic Hamiltonian on edges.

    It holds no graph: ``bind(geometry)`` returns a copy bound to a network geometry, whose graph it reads at each read
    (#1472). A problem on a network binds the one it is given (#1472 stage 2a).

    Parameters
    ----------
    hamiltonian_func : callable or None
        Custom whole H(t, node, neighbors, p, m) -> float, cost-signed (control - V - f). Only
        NetworkHJBSolver honours it (any solve_ivp scheme, on a geometry without node BCs); policy
        iteration and the network FP solver refuse it (#1545).
        If None, the built-in one-sided control ``0.5*sum_j w_ij*max(u_i - u_j, 0)^2`` minus the node
        potential and the node congestion.
    hamiltonian_dm_func : callable or None
        Custom dH/dm(t, node, neighbors, p, m) -> float, the same order as ``hamiltonian_func``. Read only by ``dm``,
        which no network solver calls, so each refuses it (#1472).
    node_potential_func : callable or None
        V(t, node) -> float.
    node_interaction_func : callable or None
        f(t, node, m) -> float. Read on the FULL density (Issue #1470 reconciliation).
    """

    # A graph's node plays x, and it is read node by node.
    reads_a_batch = False

    # Read in the node form the network solvers hand: an integer node, and p and m one entry per node (#2974).
    HELD_SOURCES: ClassVar[dict[str, tuple[str, Slots]]] = {
        "node_potential_func": ("_node_potential", _USER_CALLABLE_SLOTS["_node_potential"]),
    }
    NOT_HELD: ClassVar[dict[str, str]] = {
        "hamiltonian_func": "takes p and m, which the network solvers are handed by their caller, not the problem (#2974)",
        "node_interaction_func": "takes m, which the network solvers are handed by their caller, not the problem (#2974)",
        "hamiltonian_dm_func": "read only by dm, which no network solver calls; each refuses it (#1472)",
    }

    def __init__(
        self,
        hamiltonian_func=None,
        hamiltonian_dm_func=None,
        node_potential_func=None,
        node_interaction_func=None,
        population_index: int = 0,
    ):
        super().__init__(population_index=population_index)
        # Issue #1474/#1476: the finite-state MFG is minimisation-only (#2373). Cost-to-go sends agents
        # DOWNHILL toward lower value, so the control orientation `s` below is the constant +1. The
        # cost-signed convention (#2375 rulings 3-4) changed only how the source enters H, not this.
        if hamiltonian_func is not None and (node_potential_func is not None or node_interaction_func is not None):
            raise ValueError(
                "A custom hamiltonian_func is the whole Hamiltonian, H = control - V - f (#2375 rulings "
                "3-4), and only NetworkHJBSolver honours it: policy iteration and the network FP "
                "solver use the built-in control and refuse a custom H (#1545). node_potential_func / "
                "node_interaction_func passed alongside it would feed the problem's node_potential / "
                "density_coupling but not the NetworkHJBSolver solve. Put V and f inside "
                "hamiltonian_func, with the cost sign, or drop hamiltonian_func and pass them with the "
                "built-in control."
            )
        self._geometry: NetworkGeometry | None = None
        self._hamiltonian_func = hamiltonian_func
        self._hamiltonian_dm_func = hamiltonian_dm_func
        self._node_potential = node_potential_func
        self._node_interaction = node_interaction_func
        # Each user callable is bound at acceptance and invoked by keyword (#2375 ruling 8)
        for attr, slots in _USER_CALLABLE_SLOTS.items():
            if getattr(self, attr) is not None:
                bound_attribute(self, attr, slots, role=attr.lstrip("_"))

    @property
    def has_custom_dm(self) -> bool:
        """True when a user-supplied ``hamiltonian_dm_func`` replaces the built-in dH/dm, which no network solver reads,
        so each refuses it (#1472 stage 2a)."""
        return self._hamiltonian_dm_func is not None

    @property
    def has_custom_hamiltonian(self) -> bool:
        """True when a user-supplied ``hamiltonian_func`` replaces the built-in H.

        Only ``NetworkHJBSolver`` honours it, with any ``solve_ivp`` scheme. ``optimal_control`` and
        ``dp`` still use the built-in control (#1545), so policy iteration and the network FP solver
        refuse such a problem rather than silently solving a different one.
        """
        return self._hamiltonian_func is not None

    def bind(self, geometry: NetworkGeometry) -> NetworkHamiltonian:
        """A copy of this Hamiltonian bound to ``geometry``, a network geometry, whose graph it reads at each read (#1472)."""
        try:
            data = geometry.network_data
        except AttributeError:
            raise TypeError(
                f"NetworkHamiltonian.bind takes a network geometry, one that holds a graph (network_data), and was handed "
                f"a {type(geometry).__name__} (#1472)."
            ) from None
        if data is None:
            raise ValueError(
                f"NetworkHamiltonian.bind takes a network geometry whose graph is built, and this {type(geometry).__name__} "
                f"holds none (network_data is None): build it with create_network() first (#1472)."
            )
        bound = copy.copy(self)
        bound._geometry = geometry
        return bound

    @property
    def geometry(self) -> NetworkGeometry:
        """The network geometry this Hamiltonian is bound to (`bind`)."""
        if self._geometry is None:
            raise RuntimeError(
                "This NetworkHamiltonian is bound to no network geometry, so it has no graph to read: bind it with "
                ".bind(geometry), or hand it to a problem on that geometry, which binds it (#1472)."
            )
        return self._geometry

    @property
    def network_data(self) -> NetworkData:
        """The graph of the geometry it is bound to, read at each read (#1472)."""
        return self.geometry.network_data

    @property
    def num_nodes(self) -> int:
        return self.geometry.num_nodes

    def _node(self, x: Any, method: str) -> int:
        """The node a method reads from ``x`` (#3012). A one-entry array of integer dtype is unwrapped here and any other
        array refused; the rest goes to the bound geometry's `node_x`, which hands the node at the library's doors, takes
        an int or a numpy integer that is one of the graph's nodes, and refuses anything else by name."""
        if isinstance(x, np.ndarray):
            if x.size != 1 or not np.issubdtype(x.dtype, np.integer):
                raise TypeError(
                    f"NetworkHamiltonian.{method} reads x as one node, an int, a numpy integer or a one-entry array of integer dtype, and was "
                    f"handed an array of {x.size} entries of dtype {x.dtype} (#3012)."
                )
            x = x.reshape(()).item()
        try:
            return self.geometry.node_x(x)
        except (TypeError, ValueError) as error:
            raise type(error)(f"NetworkHamiltonian.{method}: {error}") from None

    def _extract_own_density(self, m: np.ndarray) -> np.ndarray:
        """Extract this population's density from stacked m_all.

        If m has length N (single population), return as-is.
        If m has length K*N (stacked multi-population), extract slice.
        """
        N = self.num_nodes
        if len(m) == N:
            return m
        k = self.population_index
        return m[k * N : (k + 1) * N]

    def __call__(self, t, x, p, m):
        """Evaluate H at node x with density m and costate p.

        x: the node, an int, a numpy integer or a one-entry array of integer dtype (`_node`)
        m: density vector, shape (N,) — this population's density.
        p: costate vector at all nodes, shape (N,)
        """
        node = self._node(x, "__call__")
        m_arr = np.atleast_1d(m)
        p_arr = np.atleast_1d(p)

        if self._hamiltonian_func is not None:
            neighbors = self.network_data.get_neighbors(node)
            # Single-pop: custom H gets own density only
            return float(self._bound("_hamiltonian_func")(t=t, node=node, neighbors=neighbors, p=p_arr, m=m_arr))

        return self._default_hamiltonian(node, m_arr, p_arr, t)

    def _bound(self, attr: str) -> BoundCallable:
        return bound_attribute(self, attr, _USER_CALLABLE_SLOTS[attr], role=attr.lstrip("_"))

    def _default_hamiltonian(self, node, m, p, t):
        """Default: quadratic control on edges + potential + congestion.

        For multi-population: congestion uses own density slice.
        Custom hamiltonian_func receives full m_all for cross-coupling.
        """
        neighbors = self.network_data.get_neighbors(node)
        # Finite-state MFG control cost (Issue #1474/#1476): one-sided / piecewise-quadratic — the value
        # of the constrained optimum over rates alpha >= 0 (a valid CTMC generator). Only the ACTIVE side
        # contributes: downhill edges u_i>u_j give 0.5*sum w*max(u_i-u_j,0)^2. Consistent with
        # optimal_control (both use max(s*(u_i-u_j),0), s = +1).
        s = 1.0  # minimisation-only (#2373): the control is oriented downhill
        control_cost = 0.0
        for neighbor in neighbors:
            w = self.network_data.get_edge_weight(node, neighbor)
            du = s * (p[node] - p[neighbor])  # oriented: u_i - u_j (MIN) / u_j - u_i (MAX)
            control_cost += 0.5 * w * max(du, 0.0) ** 2

        # H = control - (V + f): the source is cost-signed and enters H with a minus sign (#2375
        # rulings 3-4). `source_term` is also the running cost that policy evaluation reads.
        return control_cost - self.source_term(x=node, m=m, t=t)

    def source_term(self, t, x, m):
        """The p-independent source ``V(node) + f(node, m)`` — the RHS in ``-u_t + H_control = source``.

        Cost-signed (#2375 ruling 3). Single source consumed by ``_default_hamiltonian`` (as
        ``control - source``) AND by ``hjb_network._source_terms``, the running cost policy evaluation
        pays (Issue #1470): computing it once here removes the multi-population fork where the HJB used
        to re-derive ``V + density_coupling`` on the raw stacked ``m`` while the Hamiltonian used
        ``_extract_own_density``. Coupling ``f(t, node, m)`` reads ``node_interaction_func`` on the FULL density
        (cross-coupling), else defaults to quadratic node congestion ``0.5 * m_own[node]^2``.
        ``_extract_own_density`` is the identity for single-population ``m`` (byte-identical) and slices
        the own population for stacked ``K*N`` ``m``.
        """
        return self.node_potential_value(x=x, t=t) + self.coupling_value(x=x, m=m, t=t)

    def node_potential_value(self, t, x):
        """Node potential ``V(t, node)`` (Issue #1470 Strand A). ``0.0`` when no ``node_potential_func`` is set."""
        node = self._node(x, "node_potential_value")
        return float(self._bound("_node_potential")(t=t, node=node)) if self._node_potential else 0.0

    def coupling_value(self, t, x, m):
        """Density coupling ``f(t, node, m)`` (Issue #1470 Strand A). Reads ``node_interaction_func``
        on the FULL density (cross-coupling), else the default quadratic node congestion
        ``0.5 * m_own[node]^2`` on the OWN-population slice. ``_extract_own_density`` is the identity for
        single-population ``m`` (byte-identical to the legacy raw ``m[node]``) and slices the own
        population for stacked ``K*N`` ``m``.
        """
        node = self._node(x, "coupling_value")
        if self._node_interaction is not None:
            return float(self._bound("_node_interaction")(t=t, node=node, m=m))
        return 0.5 * float(self._extract_own_density(m)[node]) ** 2

    def optimal_control(self, t, x, p, m):
        """Optimal transition rates from node x (Issue #1474/#1476).

        Finite-state MFG: ``alpha*_ij = w_ij * max(s*(u_i - u_j), 0)`` with orientation ``s = +1`` (minimisation-only)
        — the argmax of the one-sided control Hamiltonian. Agents move DOWNHILL toward lower
        cost-to-go: ``max(u_i - u_j, 0)``. There is no uphill variant — the library is
        minimisation-only (#2373), so ``u`` is a cost-to-go and never a reward-to-go, and the
        mirrored form ``max(u_j - u_i, 0)`` is not reachable. Rates are non-negative by construction (a valid
        conservative CTMC generator). Returns an array of rates to neighbors (zero for non-neighbors).
        """
        node = self._node(x, "optimal_control")
        p_arr = np.atleast_1d(p)
        neighbors = self.network_data.get_neighbors(node)

        s = 1.0  # minimisation-only (#2373): the control is oriented downhill
        alpha = np.zeros_like(p_arr)
        for neighbor in neighbors:
            w = self.network_data.get_edge_weight(node, neighbor)
            du = s * (p_arr[node] - p_arr[neighbor])  # downhill (MIN) / uphill (MAX)
            alpha[neighbor] = w * max(du, 0.0)
        return alpha

    def dp(self, t, x, p, m):
        """dH/dp at node x (Issue #1474/#1476). Gradient of the one-sided control Hamiltonian
        ``0.5 sum_j w_ij max(s*(u_i-u_j),0)^2`` with ``s = +1``: differentiating gives
        ``dH/du_i = +s*sum_j alpha*_ij`` and ``dH/du_j = -s*alpha*_ij`` where
        ``alpha*_ij = w_ij max(s*(u_i-u_j),0) >= 0``. So both the rate orientation and the gradient sign
        are oriented downhill (``s = +1``), and ``dp`` equals the
        generator action ``-Q^{alpha*} u``."""
        node = self._node(x, "dp")
        p_arr = np.atleast_1d(p)
        neighbors = self.network_data.get_neighbors(node)

        s = 1.0  # minimisation-only (#2373): the control is oriented downhill
        grad = np.zeros_like(p_arr)
        for neighbor in neighbors:
            w = self.network_data.get_edge_weight(node, neighbor)
            a = w * max(s * (p_arr[node] - p_arr[neighbor]), 0.0)  # alpha*_{i,neighbor} (oriented) >= 0
            grad[neighbor] -= s * a
            grad[node] += s * a
        return grad

    def dm(self, t, x, p, m):
        """dH/dm at node x. The coupling enters H as -f (#2375 ruling 3), so this is -df/dm. Issue #1470
        Strand A: the default node congestion has the EXACT analytic derivative ``d/dm (0.5 * m_own[node]^2)
        = m_own[node]`` (own-population slice, matching ``coupling_value``); a custom
        ``node_interaction_func`` has no analytic form here, so uses a node-wise central finite difference
        of the coupling. A custom ``hamiltonian_func`` is not differentiated here: pass its derivative
        as ``hamiltonian_dm_func`` (#1545). No network solver calls it (#1472).
        """
        node = self._node(x, "dm")
        if self._hamiltonian_dm_func is not None:
            neighbors = self.network_data.get_neighbors(node)
            return float(
                self._bound("_hamiltonian_dm_func")(
                    t=t, node=node, neighbors=neighbors, p=np.atleast_1d(p), m=np.atleast_1d(m)
                )
            )
        if self._node_interaction is None:
            return -float(self._extract_own_density(np.atleast_1d(m))[node])
        # Custom node_interaction_func: central finite difference of the coupling in the OWN node
        # component of the full density. The base HamiltonianBase._finite_diff_dm collapses m to a
        # scalar (np.mean), which breaks node-indexed interaction funcs (m[node] on a length-1 array
        # -> IndexError) — #1537 review. Difference coupling_value on the full vector instead.
        m_arr = np.atleast_1d(np.asarray(m, dtype=float))
        eps = 1e-7
        m_plus = m_arr.copy()
        m_minus = m_arr.copy()
        m_plus[node] += eps
        m_minus[node] -= eps
        return -(self.coupling_value(x=node, m=m_plus, t=t) - self.coupling_value(x=node, m=m_minus, t=t)) / (2.0 * eps)
