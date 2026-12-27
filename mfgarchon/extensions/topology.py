"""
The Hamiltonian of a finite-state mean field game on a graph.

The state is a node, the density one mass per node, and the control the vector of transition rates along the edges.
The solvers are ``mfgarchon.alg.numerical.network_solvers``.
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


# The network's user callables and their slots, bound by `NetworkHamiltonian`.
_USER_CALLABLE_SLOTS = {
    "_hamiltonian_func": NETWORK_HAMILTONIAN_SLOTS,
    "_hamiltonian_dm_func": NETWORK_HAMILTONIAN_SLOTS,
    "_node_potential": NODE_POTENTIAL_SLOTS,
    "_node_interaction": NODE_INTERACTION_SLOTS,
}


class NetworkHamiltonian(HamiltonianBase):
    """The Hamiltonian of a finite-state MFG on a graph, H = control - V - f.

    It holds no graph: ``bind(geometry)`` returns a copy bound to a network geometry, whose graph it reads at each
    read. A problem on a network binds the one it is given.

    Parameters
    ----------
    hamiltonian_func : callable or None
        Custom whole H(t, node, neighbors, p, m) -> float, cost-signed (control - V - f). Only NetworkHJBSolver
        honours it (any solve_ivp scheme, on a geometry without node BCs); policy iteration and the network FP
        solver refuse it (#1545). If None, the built-in one-sided control ``0.5*sum_j w_ij*max(u_i - u_j, 0)^2``
        minus the node potential and the node congestion.
    hamiltonian_dm_func : callable or None
        Custom dH/dm(t, node, neighbors, p, m) -> float, the same order as ``hamiltonian_func``. Read only by
        ``dm``, which no network solver calls, so each refuses it.
    node_potential_func : callable or None
        V(t, node) -> float.
    node_interaction_func : callable or None
        f(t, node, m) -> float, read on the full density, of every population. None gives ``0.5 * m[node]^2`` on
        this population's own.
    """

    # A graph's node plays x, and it is read node by node.
    reads_a_batch = False

    # Read in the node form the network solvers hand: an integer node, and p and m one entry per node.
    HELD_SOURCES: ClassVar[dict[str, tuple[str, Slots]]] = {
        "node_potential_func": ("_node_potential", _USER_CALLABLE_SLOTS["_node_potential"]),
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
        # The library minimises, so cost-to-go sends agents downhill, toward lower value: the control orientation `s`
        # below is the constant +1. How the source enters H is a separate sign.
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
        # Each user callable is bound when it is accepted and called by keyword.
        for attr, slots in _USER_CALLABLE_SLOTS.items():
            if getattr(self, attr) is not None:
                bound_attribute(self, attr, slots, role=attr.lstrip("_"))

    @property
    def has_custom_dm(self) -> bool:
        """True when a user-supplied ``hamiltonian_dm_func`` replaces the built-in dH/dm, which no network solver reads,
        so each refuses it."""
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
        """A copy of this Hamiltonian bound to ``geometry``, a network geometry, whose graph it reads at each read."""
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
        """The graph of the geometry it is bound to, read at each read."""
        return self.geometry.network_data

    @property
    def num_nodes(self) -> int:
        return self.geometry.num_nodes

    def _node(self, x: Any, method: str) -> int:
        """The node a method reads from ``x``. A one-entry array of integer dtype is unwrapped here and any other array
        refused; the rest goes to the bound geometry's `node_x`, which hands the node at the library's doors, takes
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
            return float(self._bound("_hamiltonian_func")(t=t, node=node, neighbors=neighbors, p=p_arr, m=m_arr))

        return self._default_hamiltonian(node, m_arr, p_arr, t)

    def _bound(self, attr: str) -> BoundCallable:
        return bound_attribute(self, attr, _USER_CALLABLE_SLOTS[attr], role=attr.lstrip("_"))

    def _default_hamiltonian(self, node, m, p, t):
        """The built-in H: one-sided quadratic control on the edges, minus the source V + f (`source_term`)."""
        neighbors = self.network_data.get_neighbors(node)
        # The value of the optimum over rates alpha >= 0, which is what a generator of a Markov chain needs. Only the
        # downhill edges, u_i > u_j, contribute, and `optimal_control` takes the same ones.
        s = 1.0  # downhill: the library minimises
        control_cost = 0.0
        for neighbor in neighbors:
            w = self.network_data.get_edge_weight(node, neighbor)
            du = s * (p[node] - p[neighbor])
            control_cost += 0.5 * w * max(du, 0.0) ** 2

        # The source is cost-signed and enters H with a minus sign.
        return control_cost - self.source_term(x=node, m=m, t=t)

    def source_term(self, t, x, m):
        """The p-independent source ``V(node) + f(node, m)``, the right-hand side of ``-u_t + H_control = source``.

        Its one owner: `_default_hamiltonian` subtracts it from the control, and the HJB solver's policy evaluation
        reads it as the running cost, so that the two cannot read different densities.
        """
        return self.node_potential_value(x=x, t=t) + self.coupling_value(x=x, m=m, t=t)

    def node_potential_value(self, t, x):
        """Node potential ``V(t, node)``, 0 when no ``node_potential_func`` is set."""
        node = self._node(x, "node_potential_value")
        return float(self._bound("_node_potential")(t=t, node=node)) if self._node_potential else 0.0

    def coupling_value(self, t, x, m):
        """Density coupling ``f(t, node, m)``: ``node_interaction_func`` on the full density, for a coupling across
        populations, else the default node congestion ``0.5 * m_own[node]^2`` on this population's own.
        """
        node = self._node(x, "coupling_value")
        if self._node_interaction is not None:
            return float(self._bound("_node_interaction")(t=t, node=node, m=m))
        return 0.5 * float(self._extract_own_density(m)[node]) ** 2

    def optimal_control(self, t, x, p, m):
        """Optimal transition rates from node x: ``alpha*_ij = w_ij * max(u_i - u_j, 0)``, the argmax of the one-sided
        control Hamiltonian.

        Agents move downhill, toward lower cost-to-go, since the library minimises. The rates are non-negative, so
        they are the off-diagonal entries of a conservative Markov generator. Returns one entry per node, zero at a
        node that is not a neighbour.
        """
        node = self._node(x, "optimal_control")
        p_arr = np.atleast_1d(p)
        neighbors = self.network_data.get_neighbors(node)

        s = 1.0  # downhill: the library minimises
        alpha = np.zeros_like(p_arr)
        for neighbor in neighbors:
            w = self.network_data.get_edge_weight(node, neighbor)
            du = s * (p_arr[node] - p_arr[neighbor])
            alpha[neighbor] = w * max(du, 0.0)
        return alpha

    def dp(self, t, x, p, m):
        """dH/dp at node x, one entry per node: ``dH/du_i = sum_j alpha*_ij`` and ``dH/du_j = -alpha*_ij``, with
        ``alpha*`` the rates `optimal_control` returns. It is row i of ``-Q``, Q being the generator of those
        rates."""
        node = self._node(x, "dp")
        p_arr = np.atleast_1d(p)
        neighbors = self.network_data.get_neighbors(node)

        s = 1.0  # downhill: the library minimises
        grad = np.zeros_like(p_arr)
        for neighbor in neighbors:
            w = self.network_data.get_edge_weight(node, neighbor)
            a = w * max(s * (p_arr[node] - p_arr[neighbor]), 0.0)  # alpha*_{i,neighbor} >= 0
            grad[neighbor] -= s * a
            grad[node] += s * a
        return grad

    def dm(self, t, x, p, m):
        """dH/dm at node x, which is -df/dm since the coupling enters H as -f.

        It is exact for the default congestion, ``-m_own[node]``. For a custom ``node_interaction_func`` it is a
        central difference in entry ``node`` of the density it is given, which in a stacked density is population
        0's whatever ``population_index`` is. A custom ``hamiltonian_func`` is not differentiated:
        ``hamiltonian_dm_func`` gives its derivative (#1545). No network solver calls this method.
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
        # A custom node_interaction_func: a central difference in one entry of the full density.
        # HamiltonianBase._finite_diff_dm would hand the function the mean of m, which has no entry for a node.
        m_arr = np.atleast_1d(np.asarray(m, dtype=float))
        eps = 1e-7
        m_plus = m_arr.copy()
        m_minus = m_arr.copy()
        m_plus[node] += eps
        m_minus[node] -= eps
        return -(self.coupling_value(x=node, m=m_plus, t=t) - self.coupling_value(x=node, m=m_minus, t=t)) / (2.0 * eps)
