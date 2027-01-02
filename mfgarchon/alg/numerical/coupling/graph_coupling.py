"""
Coupling between the nodes of a graph, each of which has its own HJB-FP system.

The coupling enters node k through the source terms of its two solvers, on the right-hand side:

    -dv^k/dt + H^k(x, Dv^k, m^k) = diffusion of v^k + S_hjb^k
     dm^k/dt - L^k[m^k]          = S_fp^k

so a positive S_hjb raises v^k and a positive S_fp adds mass to node k. The signs of the library's couplings are in
docs/user/CONVENTIONS.md, § *Sources that join nodes or regimes*. `GraphMFGSolver` solves such a system, and
`RegimeSwitchingIterator` the one whose coupling is a Markov chain's generator. A game with finitely many states and
no space at a node is `NetworkHJBSolver`'s.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

from mfgarchon.alg.numerical.hjb_solvers.base_hjb import density_the_hjb_step_reads
from mfgarchon.types.callable_protocols import GRAPH_COUPLING_SLOTS, bind_user_callable

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from mfgarchon.alg.numerical.gfdm_components.grid_collocation_mapper import GridCollocationMapper


@runtime_checkable
class GraphCouplingOperator(Protocol):
    """What `GraphMFGSolver` asks of a coupling: a source for each node's HJB and FP solver, given the state of all
    nodes.

    A source is ``(t, x) -> NDArray``, the ``source_term`` of `BaseHJBSolver.solve_hjb_system` and
    `BaseFPSolver.solve_fp_system`. A closure that the library's couplings return takes x as the solver's array of
    points, and the HJB one also ``hjb_step``, the step that reads it, from which it takes the densities
    (`density_the_hjb_step_reads`), and ``from_nodes``, the solver's map from the grid's nodes to those points
    (`read_where_the_iterates_lie`). A closure of your own reads x as a coordinate tuple and is handed neither
    (`evaluate_solver_source`).

    `AdjacencyCoupling` and `LaplacianCoupling` implement it.
    """

    def compute_hjb_source(
        self,
        node_idx: int,
        values: list[NDArray],
        densities: list[NDArray],
        dt: float,
    ) -> Callable[..., NDArray]:
        """The HJB source of one node, given the state of all nodes.

        Args:
            node_idx: The node being solved
            values: Every node's value function, each of its node's iterate shape (Nt+1, *shape): the grid's shape,
                or the DOF count on a mesh
            densities: Every node's density, of the same shapes
            dt: The time step that all nodes share, to find the level at the time the solver asks for

        Returns:
            source_term(t, x) -> the source's N values at the solver's N points x, a 1-D array in the geometry's
            order of its points (`IterationState.level_at_points`). The library's couplings return one that takes
            ``hjb_step`` and ``from_nodes`` as well
        """
        ...

    def compute_fp_source(
        self,
        node_idx: int,
        values: list[NDArray],
        densities: list[NDArray],
        dt: float,
    ) -> Callable[[float, NDArray], NDArray]:
        """The FP source of one node, given the state of all nodes.

        Args:
            node_idx: The node being solved
            values: Every node's value function
            densities: Every node's density
            dt: The time step that all nodes share

        Returns:
            source_term(t, x) -> the source's N values at the solver's N points x, as for `compute_hjb_source`
        """
        ...

    @property
    def n_nodes(self) -> int:
        """The number of nodes."""
        ...


class AdjacencyCoupling:
    """Coupling through the edges of a weighted graph.

        S_hjb of node i: sum over j != i of A_ij * g_hjb,    by default alpha * (v_j - v_i)
        S_fp of node i:  sum over j != i of A_ij * g_fp,     by default beta * (m_j - m_i)

    Positive strengths bring joined nodes together: the default FP source moves mass along an edge from the denser node
    to the other, and the default HJB source draws v_i towards v_j. For a symmetric A the total mass is conserved.

    Parameters
    ----------
    adjacency : NDArray
        A, shape (N, N). A_ij is the weight with which node j acts on node i. The diagonal is not read.
    coupling_hjb : Callable[..., NDArray] | None
        g_hjb, read by the names it declares of t, i, j, v_j and m_j. ``v_j`` and ``m_j`` are node j's levels, of
        the grid's shape, or the DOF count on a mesh: ``v_j`` the one at time t, ``m_j`` the one the HJB step
        reads. It returns N values at the solver's points, a 1-D array in the geometry's order
        (`IterationState.level_at_points`), or one value for all of them.
    coupling_fp : Callable[..., NDArray] | None
        g_fp, read by the same names, with both levels at time t, and returning the same.
    alpha : float
        The strength of the default g_hjb.
    beta : float
        The strength of the default g_fp.

    Example
    -------
    >>> # A ring of 3 nodes
    >>> A = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)
    >>> coupling = AdjacencyCoupling(A, alpha=0.1, beta=0.05)
    """

    def __init__(
        self,
        adjacency: NDArray,
        coupling_hjb: Callable | None = None,
        coupling_fp: Callable | None = None,
        alpha: float = 0.1,
        beta: float = 0.1,
    ):
        self._A = np.asarray(adjacency, dtype=float)
        N = self._A.shape[0]
        if self._A.shape != (N, N):
            raise ValueError(f"Adjacency must be square, got {self._A.shape}")
        self._N = N
        self._alpha = alpha
        self._beta = beta
        self._coupling_hjb = (
            None
            if coupling_hjb is None
            else bind_user_callable(coupling_hjb, GRAPH_COUPLING_SLOTS, role="coupling_hjb")
        )
        self._coupling_fp = (
            None if coupling_fp is None else bind_user_callable(coupling_fp, GRAPH_COUPLING_SLOTS, role="coupling_fp")
        )

    @property
    def n_nodes(self) -> int:
        return self._N

    def compute_hjb_source(
        self,
        node_idx: int,
        values: list[NDArray],
        densities: list[NDArray],
        dt: float,
    ) -> Callable[..., NDArray]:
        i = node_idx
        A_row = self._A[i]
        alpha = self._alpha
        custom = self._coupling_hjb

        def source(t_eval: float, x: NDArray, *, hjb_step: int, from_nodes: Any = None) -> NDArray:
            def at(points: NDArray) -> NDArray:
                Nx = points.shape[0]
                s = np.zeros(Nx)
                for j in range(len(values)):
                    if j == i or A_row[j] == 0:
                        continue
                    v_i = _get_time_slice(values[i], t_eval, dt)
                    v_j = _get_time_slice(values[j], t_eval, dt)
                    m_j = density_the_hjb_step_reads(densities[j], hjb_step)
                    if custom is not None:
                        s += A_row[j] * custom(t=t_eval, i=i, j=j, v_j=v_j, m_j=m_j)
                    else:
                        v_i, v_j = _at_points(v_i), _at_points(v_j)
                        n = min(len(v_i), len(v_j), Nx)
                        s[:n] += A_row[j] * alpha * (v_j[:n] - v_i[:n])
                return s

            return read_where_the_iterates_lie(at, x, from_nodes)

        return source

    def compute_fp_source(
        self,
        node_idx: int,
        values: list[NDArray],
        densities: list[NDArray],
        dt: float,
    ) -> Callable[[float, NDArray], NDArray]:
        i = node_idx
        A_row = self._A[i]
        beta = self._beta
        custom = self._coupling_fp

        def source(t_eval: float, x: NDArray) -> NDArray:
            Nx = x.shape[0]
            s = np.zeros(Nx)
            for j in range(len(densities)):
                if j == i or A_row[j] == 0:
                    continue
                v_j = _get_time_slice(values[j], t_eval, dt)
                m_i = _get_time_slice(densities[i], t_eval, dt)
                m_j = _get_time_slice(densities[j], t_eval, dt)
                if custom is not None:
                    s += A_row[j] * custom(t=t_eval, i=i, j=j, v_j=v_j, m_j=m_j)
                else:
                    m_i, m_j = _at_points(m_i), _at_points(m_j)
                    n = min(len(m_i), len(m_j), Nx)
                    s[:n] += A_row[j] * beta * (m_j[:n] - m_i[:n])
            return s

        return source


class LaplacianCoupling:
    """Coupling through the graph Laplacian L = D - A, with D the diagonal matrix of A's row sums.

        S_hjb of node i: -kappa * sum over j of L_ij v_j
        S_fp of node i:  -kappa * sum over j of L_ij m_j

    A diffusion across the graph of strength kappa > 0: it moves mass from the denser of two joined nodes to the other.
    These are `AdjacencyCoupling`'s defaults at alpha = beta = kappa. For a symmetric A the total mass is conserved.

    Parameters
    ----------
    adjacency : NDArray
        A, shape (N, N).
    kappa : float
        The strength of the diffusion.
    """

    def __init__(self, adjacency: NDArray, kappa: float = 0.1):
        A = np.asarray(adjacency, dtype=float)
        N = A.shape[0]
        if A.shape != (N, N):
            raise ValueError(f"Adjacency must be square, got {A.shape}")
        D = np.diag(A.sum(axis=1))
        self._L = D - A
        self._N = N
        self._kappa = kappa

    @property
    def n_nodes(self) -> int:
        return self._N

    def compute_hjb_source(
        self,
        node_idx: int,
        values: list[NDArray],
        densities: list[NDArray],
        dt: float,
    ) -> Callable[..., NDArray]:
        i = node_idx
        L_row = self._L[i]
        kappa = self._kappa

        # It reads no density, so it does not use the step
        def source(t_eval: float, x: NDArray, *, hjb_step: int, from_nodes: Any = None) -> NDArray:
            def at(points: NDArray) -> NDArray:
                Nx = points.shape[0]
                s = np.zeros(Nx)
                for j in range(len(values)):
                    if L_row[j] == 0:
                        continue
                    v_j = _at_points(_get_time_slice(values[j], t_eval, dt))
                    n = min(len(v_j), Nx)
                    s[:n] -= kappa * L_row[j] * v_j[:n]
                return s

            return read_where_the_iterates_lie(at, x, from_nodes)

        return source

    def compute_fp_source(
        self,
        node_idx: int,
        values: list[NDArray],
        densities: list[NDArray],
        dt: float,
    ) -> Callable[[float, NDArray], NDArray]:
        i = node_idx
        L_row = self._L[i]
        kappa = self._kappa

        def source(t_eval: float, x: NDArray) -> NDArray:
            Nx = x.shape[0]
            s = np.zeros(Nx)
            for j in range(len(densities)):
                if L_row[j] == 0:
                    continue
                m_j = _at_points(_get_time_slice(densities[j], t_eval, dt))
                n = min(len(m_j), Nx)
                s[:n] -= kappa * L_row[j] * m_j[:n]
            return s

        return source


def read_where_the_iterates_lie(
    evaluate: Callable[[NDArray], Any], x: NDArray, from_nodes: GridCollocationMapper | None
) -> Any:
    """``evaluate`` as one value per row of ``x``, an HJB solver's points, or the one number it returns.

    A term that reads the density or u, or an array over the grid, is evaluated where they lie: at ``x``, or, where the
    solver hands its map ``from_nodes``, at the grid's nodes, whose values are then taken to ``x``. The solver says which,
    since it alone knows: its points can be as many as the nodes and lie elsewhere or in another order.
    """
    values = evaluate(x if from_nodes is None else from_nodes.nodes)
    if np.size(values) == 1:
        return values
    return np.ravel(values) if from_nodes is None else from_nodes.map_grid_to_collocation(np.ravel(values))


def _at_points(level: NDArray) -> NDArray:
    """A level of a node's iterate as its values at the source's points, in the geometry's order
    (`IterationState.level_at_points`). Imported here because `iteration_state` imports ``base_mfg``, which imports
    this module."""
    from .iteration_state import IterationState

    return IterationState.level_at_points(level)


def _get_time_slice(arr: NDArray, t: float, dt: float) -> NDArray:
    """The level of a node's iterate, of shape (Nt+1, *shape), whose time is nearest to t, within [0, Nt]. An array of
    one dimension is returned as it is.
    """
    if arr.ndim == 1:
        return arr
    n = min(round(t / dt), arr.shape[0] - 1)
    n = max(n, 0)
    return arr[n]
