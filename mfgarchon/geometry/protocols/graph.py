"""
Protocols for what a graph geometry can provide: its Laplacian, its adjacency matrix, node positions, distances.

A solver asks for the protocol it needs:

    def diffuse(geometry: SupportsGraphLaplacian, m, sigma, dt):
        L = geometry.get_graph_laplacian()
        return m - dt * 0.5 * sigma**2 * (L @ m)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray


@runtime_checkable
class SupportsGraphLaplacian(Protocol):
    """
    The geometry gives a graph Laplacian L = D - A, with A the adjacency matrix and D the diagonal matrix of its row
    sums.

    L 1 = 0. On an undirected graph with nonnegative weights L is symmetric and positive semi-definite, the sign
    opposite to that of the Laplace operator: the diffusion equation on the graph is dm/dt = -(σ²/2) L m.

    Example:
        >>> from mfgarchon.geometry.graph.network_geometry import GridNetwork
        >>> GridNetwork(width=3, height=1).get_graph_laplacian().tolist()
        [[1, -1, 0], [-1, 2, -1], [0, -1, 1]]
    """

    def get_graph_laplacian(
        self,
        normalized: bool = False,
    ) -> NDArray | Callable[[NDArray], NDArray]:
        """
        The graph Laplacian as an (N, N) matrix, or a linear operator.

        Args:
            normalized: False gives L = D - A, the one to diffuse with. True gives I - D^(-1/2) A D^(-1/2), whose
                eigenvalues lie in [0, 2] on an undirected graph with nonnegative weights
        """
        ...


@runtime_checkable
class SupportsAdjacency(Protocol):
    """
    The geometry gives an adjacency matrix A: A[i, j] is the weight of the edge from i to j, 0 for no edge.

    A is symmetric when the graph is undirected, and its entries are 0 and 1 when it is unweighted.
    """

    def get_adjacency_matrix(self) -> NDArray:
        """
        The (N, N) adjacency matrix, dense or sparse.
        """
        ...

    def get_neighbors(self, node_idx: int) -> list[int]:
        """
        The nodes that an edge from ``node_idx`` reaches.

        Raises:
            IndexError: If ``node_idx`` is out of range
        """
        ...


@runtime_checkable
class SupportsSpatialEmbedding(Protocol):
    """
    The geometry places its nodes in R^d.

    `isinstance` looks only at the method names, so a geometry can pass and have no positions: a `NetworkGeometry`
    without them returns None from ``get_node_positions``.
    """

    def get_node_positions(self) -> NDArray:
        """
        The (N, d) node positions, row i for node i.
        """
        ...

    def get_euclidean_distance(
        self,
        node_i: int,
        node_j: int,
    ) -> float:
        """
        Euclidean distance |x_i - x_j| between the positions of two nodes.

        It is not the graph distance, which follows the edges.
        """
        ...


@runtime_checkable
class SupportsGraphDistance(Protocol):
    """
    The geometry gives distances along its edges: the length of the shortest path between two nodes. The geometry
    states how long an edge is.
    """

    def get_graph_distance(
        self,
        node_i: int,
        node_j: int,
    ) -> float:
        """
        Length of the shortest path from ``node_i`` to ``node_j``; inf if there is none.
        """
        ...

    def compute_all_pairs_distance(self) -> NDArray:
        """
        Distances between all pairs of nodes, (N, N), with entry [i, j] the distance from i to j and inf where there
        is no path.
        """
        ...
