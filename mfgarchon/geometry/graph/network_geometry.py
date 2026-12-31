"""
Networks as the state space of a mean field game: the players sit on nodes and move along edges.

`NetworkData` holds a graph and the matrices derived from it. `NetworkGeometry` is the geometry a problem takes;
`GridNetwork`, `RandomNetwork` and `ScaleFreeNetwork` build their graph, and `CustomNetwork` takes an adjacency matrix
or a networkx graph.
"""

from __future__ import annotations

from abc import abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.sparse import csr_matrix, diags

from mfgarchon.utils.mfg_logging import get_logger

if TYPE_CHECKING:
    from numpy.typing import NDArray

from mfgarchon.geometry.base import GraphGeometry
from mfgarchon.geometry.protocol import GeometryType
from mfgarchon.types.held import _RefusesWritesOnceBuilt

from .network_backend import AbstractNetworkBackend, NetworkBackendType, get_backend_manager

try:
    import networkx as nx

    NETWORKX_AVAILABLE = True
except ImportError:
    NETWORKX_AVAILABLE = False
    nx = None

logger = get_logger(__name__)


class NetworkType(Enum):
    """What kind of network a geometry is. `create_network` builds GRID, RANDOM, SCALE_FREE and CUSTOM, and refuses
    the others.
    """

    GRID = "grid"
    RANDOM = "random"
    SCALE_FREE = "scale_free"
    SMALL_WORLD = "small_world"
    COMPLETE = "complete"
    TREE = "tree"
    LATTICE = "lattice"
    CUSTOM = "custom"


@dataclass
class NetworkData(_RefusesWritesOnceBuilt):
    """
    A graph on N nodes, with the matrices computed from its adjacency matrix when it is built.

    Attributes:
        adjacency_matrix: (N, N), sparse and symmetric. Entry [i, j] is the weight of the edge {i, j}, 0 for no edge
        num_nodes: N, which has to match the matrix
        num_edges: Number of edges. The incidence matrix has this many columns
        network_type: What kind of network it is
        node_positions: (N, d) coordinates, or None
        edge_weights: One value per edge; ones when not given, whatever the entries of the adjacency matrix
        node_weights: One value per node; ones when not given
        laplacian_matrix: L = D - A
        degree_matrix: D, the diagonal matrix of the row sums of A
        incidence_matrix: (N, num_edges), with 1 at i and -1 at j for the edge {i, j}, i < j
        is_directed: False: a matrix that is not symmetric beyond rounding is refused
        is_weighted: Whether a nonzero entry of A differs from 1
        is_connected: Whether the graph is connected; True, unchecked, without networkx
        metadata: Average and largest degree, density of the undirected graph, clustering coefficient (0 without
            networkx)
    """

    adjacency_matrix: csr_matrix
    num_nodes: int
    num_edges: int
    network_type: NetworkType = NetworkType.CUSTOM

    node_positions: np.ndarray | None = None
    edge_weights: np.ndarray | None = None
    node_weights: np.ndarray | None = None

    # Computed in __post_init__
    laplacian_matrix: csr_matrix | None = None
    degree_matrix: csr_matrix | None = None
    incidence_matrix: csr_matrix | None = None

    is_directed: bool = False
    is_weighted: bool = False
    is_connected: bool = True

    metadata: dict[str, Any] = field(default_factory=dict)

    backend_type: NetworkBackendType | None = None
    backend_graph: Any | None = None  # The backend's own graph object

    def __post_init__(self):
        """Check the sizes, then compute the derived matrices and properties."""
        self._validate_network_data()
        self._compute_derived_matrices()
        self._compute_network_properties()

    def _validate_network_data(self):
        """Refuse sizes that do not match."""
        adjacency = self.adjacency_matrix
        if adjacency.shape[0] != adjacency.shape[1]:
            raise ValueError("Adjacency matrix must be square")
        if adjacency.shape[0] != self.num_nodes:
            raise ValueError(f"Adjacency matrix size {adjacency.shape[0]} != num_nodes {self.num_nodes}")
        # Weights computed in two orders, as in D^(-1/2) A D^(-1/2), differ by rounding between an edge's two entries
        largest, apart = abs(adjacency).max(), abs(adjacency - adjacency.T).max()
        one_way = ((adjacency != 0) != (adjacency.T != 0)).nnz
        if one_way or not apart <= 1e-12 * largest:
            raise ValueError(
                "adjacency_matrix is not symmetric beyond rounding, or has a weight that is not finite. A network's graph is "
                "undirected: its Laplacian moves a density without losing mass only when an edge weighs the same in both "
                "directions (#2616). An edge has to be there in both directions, its two weights within 1e-12 of the "
                "largest weight; where they are the same edge, pass (A + A.T) / 2."
            )

        node_positions = self.node_positions
        if node_positions is not None:
            if node_positions.shape[0] != self.num_nodes:
                raise ValueError("Node positions must match number of nodes")

        edge_weights = self.edge_weights
        if edge_weights is not None:
            if len(edge_weights) != self.num_edges:
                raise ValueError("Edge weights must match number of edges")

        node_weights = self.node_weights
        if node_weights is not None:
            if len(node_weights) != self.num_nodes:
                raise ValueError("Node weights must match number of nodes")

    def _compute_derived_matrices(self):
        """Degree matrix, Laplacian and incidence matrix, and ones for weights not given."""
        A = self.adjacency_matrix

        if self.edge_weights is None:
            self.edge_weights = np.ones(self.num_edges)

        if self.node_weights is None:
            self.node_weights = np.ones(self.num_nodes)

        degrees = np.array(A.sum(axis=1)).flatten()
        self.degree_matrix = csr_matrix(diags(degrees, format="csr"))

        self.laplacian_matrix = self.degree_matrix - A

        self.incidence_matrix = self._compute_incidence_matrix()

    def _compute_incidence_matrix(self) -> csr_matrix:
        """Node-edge incidence matrix of the undirected graph above the diagonal of A."""
        rows, cols = [], []
        data = []

        edge_idx = 0
        for i in range(self.num_nodes):
            for j in range(i + 1, self.num_nodes):
                if self.adjacency_matrix[i, j] != 0:
                    rows.extend([i, j])
                    cols.extend([edge_idx, edge_idx])
                    data.extend([1, -1])
                    edge_idx += 1

        return csr_matrix((data, (rows, cols)), shape=(self.num_nodes, self.num_edges))

    def _compute_network_properties(self):
        """Set ``is_weighted``, ``is_connected`` and the metadata."""
        A = self.adjacency_matrix

        self.is_directed = False
        self.is_weighted = not np.allclose(A.data, 1.0)

        self.is_connected = self._check_connectivity()

        metadata = getattr(self, "metadata", {})
        metadata.update(
            {
                "average_degree": np.mean(np.array(A.sum(axis=1)).flatten()),
                "max_degree": np.max(np.array(A.sum(axis=1)).flatten()),
                "density": self.num_edges / (self.num_nodes * (self.num_nodes - 1) / 2),
                "clustering_coefficient": self._compute_clustering_coefficient(),
            }
        )

    def _check_connectivity(self) -> bool:
        """Whether the graph is connected; True, unchecked, without networkx."""
        if not NETWORKX_AVAILABLE or nx is None:
            return True

        G = nx.from_scipy_sparse_array(self.adjacency_matrix)
        return nx.is_connected(G)

    def _compute_clustering_coefficient(self) -> float:
        """Average clustering coefficient; 0 without networkx."""
        if not NETWORKX_AVAILABLE or nx is None:
            return 0.0

        G = nx.from_scipy_sparse_array(self.adjacency_matrix)
        return nx.average_clustering(G)

    def get_neighbors(self, node_id: int) -> list[int]:
        """The nodes j with a nonzero entry [node_id, j]."""
        return self.adjacency_matrix.getrow(node_id).nonzero()[1].tolist()

    def get_edge_weight(self, node_i: int, node_j: int) -> float:
        """Entry [node_i, node_j] of the adjacency matrix."""
        return self.adjacency_matrix[node_i, node_j]

    def get_node_degree(self, node_id: int) -> int:
        """Row sum of the adjacency matrix, cut to an integer. It counts the neighbours only where every weight is 1."""
        return int(self.adjacency_matrix.getrow(node_id).sum())


class NetworkGeometry(GraphGeometry):
    """
    Abstract base class of the network geometries.

    A subclass builds its graph in ``create_network``, which sets ``network_data``, and gives the adjacency matrix and
    the distances. The graph Laplacian L = D - A is positive semi-definite for a symmetric A with no negative weight,
    so diffusion on the graph is dm/dt = -(σ²/2) L m.
    """

    def __init__(
        self,
        num_nodes: int,
        network_type: NetworkType = NetworkType.CUSTOM,
        backend_preference: NetworkBackendType = NetworkBackendType.AUTO,
        boundary_conditions=None,
    ):
        super().__init__(boundary_conditions=boundary_conditions)  # The node boundary conditions sit on the geometry
        self._num_nodes = num_nodes
        self.network_type = network_type
        self._network_data: NetworkData | None = None
        self.backend_preference = backend_preference
        self.backend_manager = get_backend_manager()
        self._regions: dict[str, np.ndarray] = {}

    @property
    def network_data(self) -> NetworkData | None:
        """The network's graph. The geometry is its one holder: a Hamiltonian, a problem and a solver read it here."""
        return self._network_data

    @network_data.setter
    def network_data(self, data: NetworkData | None) -> None:
        self._network_data = data

    # =========================================================================
    # Pickling
    # =========================================================================

    def __getstate__(self) -> dict[str, Any]:
        """
        The state without ``backend_manager``, which holds modules and cannot be pickled. Built on
        `_RefusesWritesOnceBuilt`'s, so the state carries no mark.
        """
        state = super().__getstate__()
        state.pop("backend_manager", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """
        Restore the state, with this process's ``backend_manager``.
        """
        self.__dict__.update(state)
        self.backend_manager = get_backend_manager()

    # =========================================================================
    # What GraphGeometry asks for
    # =========================================================================

    @property
    def dimension(self) -> int:
        """
        Dimension of the space the nodes are placed in, or 1 for a network without node positions. `GraphGeometry`
        gives 0.
        """
        if self.network_data is not None and self.network_data.node_positions is not None:
            return self.network_data.node_positions.shape[1]
        return 1

    @property
    def geometry_type(self) -> GeometryType:
        """NETWORK."""
        return GeometryType.NETWORK

    @property
    def num_spatial_points(self) -> int:
        """Number of nodes."""
        return self._num_nodes

    @property
    def num_nodes(self) -> int:
        """Number of nodes, as ``num_spatial_points``."""
        return self._num_nodes

    @abstractmethod
    def get_adjacency_matrix(self) -> NDArray:
        """
        The (N, N) adjacency matrix as a dense array: entry [i, j] is the weight of the edge from i to j, 0 for no
        edge.
        """
        ...

    def get_neighbors(self, node_idx: int) -> list[int]:
        """
        The nodes that an edge from ``node_idx`` reaches.

        Raises:
            IndexError: If ``node_idx`` is N or more
            ValueError: If the network has not been created

        Example:
            >>> GridNetwork(width=5, height=5).get_neighbors(5)
            [0, 6, 10]
        """
        if self.network_data is None:
            raise ValueError("Network data not initialized. Call create_network() first.")

        return self.network_data.get_neighbors(node_idx)

    def get_spatial_grid(self) -> np.ndarray:
        """
        The (N, d) node positions, or the (N, N) adjacency matrix for a network without positions.
        """
        if self.network_data is None:
            raise ValueError("Network data not initialized. Call create_network() first.")

        if self.network_data.node_positions is not None:
            return self.network_data.node_positions

        return self.network_data.adjacency_matrix.toarray()

    @abstractmethod
    def create_network(self, **kwargs) -> NetworkData:
        """Build the graph, store it as ``network_data`` and return it."""

    @abstractmethod
    def compute_distance_matrix(self) -> np.ndarray:
        """
        Shortest-path distances between all pairs of nodes, (N, N), as `get_graph_distance` states them.
        """

    def get_graph_distance(
        self,
        node_i: int,
        node_j: int,
    ) -> float:
        """
        Length of the shortest path from one node to another; inf if there is none.

        On a `GridNetwork` this is the Manhattan distance, the shorter way round each axis where it is periodic. On
        the other networks an edge is as long as its entry in the adjacency matrix, so the distance counts hops only
        where every entry is 1.

        Each call computes the whole distance matrix: for more than one pair take `compute_all_pairs_distance` once.

        Example:
            >>> GridNetwork(width=5, height=5).get_graph_distance(0, 24)
            8.0
        """
        distance_matrix = self.compute_distance_matrix()
        return float(distance_matrix[node_i, node_j])

    def compute_all_pairs_distance(self) -> np.ndarray:
        """
        Distances between all pairs of nodes, each as `get_graph_distance` states.

        Returns:
            D of shape (N, N), with D[i, j] the distance from i to j

        Example:
            >>> float(GridNetwork(width=5, height=5).compute_all_pairs_distance().max())
            8.0
        """
        return self.compute_distance_matrix()

    def get_node_positions(self) -> NDArray | None:
        """
        The (N, d) array of node positions, or None for a network without positions.
        """
        if self.network_data is not None:
            return self.network_data.node_positions
        return None

    def get_euclidean_distance(
        self,
        node_i: int,
        node_j: int,
    ) -> float:
        """
        Euclidean distance |x_i - x_j| between the positions of two nodes, which is not the graph distance.

        Raises:
            ValueError: If the network has no node positions
            IndexError: If a node index is out of range

        Example:
            >>> GridNetwork(width=5, height=5).get_euclidean_distance(0, 19)  # (0, 0) and (4, 3)
            5.0
        """
        positions = self.get_node_positions()
        if positions is None:
            raise ValueError("Network has no spatial embedding. Cannot compute Euclidean distance.")

        if not (0 <= node_i < len(positions) and 0 <= node_j < len(positions)):
            raise IndexError(f"Node indices out of range: node_i={node_i}, node_j={node_j}")

        return float(np.linalg.norm(positions[node_i] - positions[node_j]))

    def get_sparse_laplacian(self, operator_type: str = "combinatorial") -> csr_matrix:
        """
        The graph Laplacian as a sparse matrix.

        Args:
            operator_type:
                - "combinatorial" (default): L = D - A
                - "normalized": D^(-1/2) L D^(-1/2)
                - "random_walk": D^(-1) L

                On a node without edges the last two give 0 on the diagonal, where
                ``get_graph_laplacian(normalized=True)`` gives 1.

        Raises:
            ValueError: If the network has not been created, or ``operator_type`` is none of the three
        """
        if self.network_data is None:
            raise ValueError("Network data not initialized. Call create_network() first.")

        network_data = self.network_data
        A = network_data.adjacency_matrix
        D = network_data.degree_matrix

        if D is None:
            raise ValueError("Degree matrix is required for Laplacian computation")

        if operator_type == "combinatorial":
            return D - A
        elif operator_type == "normalized":
            D_inv_sqrt = csr_matrix(diags(1.0 / np.sqrt(D.diagonal() + 1e-12), format="csr"))
            L = D - A
            return D_inv_sqrt @ L @ D_inv_sqrt
        elif operator_type == "random_walk":
            D_inv = csr_matrix(diags(1.0 / (D.diagonal() + 1e-12), format="csr"))
            L = D - A
            return D_inv @ L
        else:
            raise ValueError(f"Unknown Laplacian type: {operator_type}")

    def _backend_to_build_with(
        self, force_backend: NetworkBackendType | None
    ) -> tuple[NetworkBackendType, AbstractNetworkBackend]:
        """The graph backend that the call names, else the one that the network does, else the manager's choice."""
        named = self.backend_preference if force_backend in (None, NetworkBackendType.AUTO) else force_backend
        backend_type = self.backend_manager.choose_backend(self.num_nodes, force_backend=named)
        return backend_type, self.backend_manager.get_backend(backend_type)

    def _create_network_data_from_backend(
        self,
        backend_graph: Any,
        backend_type: NetworkBackendType,
        node_positions: np.ndarray | None = None,
    ) -> NetworkData:
        """
        `NetworkData` from a backend's graph.

        Args:
            backend_graph: The backend's graph object
            backend_type: Which backend built it
            node_positions: (N, d) node positions, or None
        """
        backend_manager = self.backend_manager
        backend = backend_manager.get_backend(backend_type)

        adjacency_matrix = backend.get_adjacency_matrix(backend_graph)

        network_data = NetworkData(
            adjacency_matrix=adjacency_matrix,
            num_nodes=self.num_nodes,
            num_edges=adjacency_matrix.nnz // 2,
            network_type=self.network_type,
            node_positions=node_positions,
            backend_type=backend_type,
            backend_graph=backend_graph,
        )

        return network_data

    def visualize_network(
        self,
        node_values: np.ndarray | None = None,
        edge_values: np.ndarray | None = None,
        **kwargs,
    ) -> Any:
        """Not implemented: draws nothing and returns None."""
        if not NETWORKX_AVAILABLE:
            raise ImportError("NetworkX required for network visualization")

    # =========================================================================
    # Boundary
    # =========================================================================

    def get_bounds(self) -> tuple[np.ndarray, np.ndarray] | None:
        """
        The least and the greatest coordinates of the nodes, as (min, max), or None for a network without positions.
        """
        if self.network_data is None:
            return None

        positions = self.network_data.node_positions
        if positions is None:
            return None

        min_coords = np.min(positions, axis=0)
        max_coords = np.max(positions, axis=0)
        return min_coords, max_coords

    def get_problem_config(self) -> dict:
        """
        What `MFGProblem` reads from the geometry: the number of points, the shape of a field and the spatial bounds,
        None for a network without positions.
        """
        config = {
            "num_spatial_points": self.num_spatial_points,
            "spatial_shape": (self.num_spatial_points,),
            "legacy_1d_attrs": None,
        }

        bounds = self.get_bounds()
        if bounds is not None:
            min_coords, max_coords = bounds
            config["spatial_bounds"] = tuple(
                (float(mn), float(mx)) for mn, mx in zip(min_coords, max_coords, strict=True)
            )
        else:
            config["spatial_bounds"] = None

        return config

    def get_boundary_regions(self) -> dict[str, dict]:
        """The sides of the box the nodes sit in; none for a network without node positions."""
        return {} if self.get_bounds() is None else super().get_boundary_regions()


class GridNetwork(NetworkGeometry):
    """The width x height grid graph, each node joined to its neighbours along the two axes.

    Node (row i, column j) has index i·width + j and position (j, i). ``height`` defaults to ``width``. With
    ``periodic=True`` the last node of an axis is joined to the first.
    """

    def __init__(
        self,
        width: int,
        height: int | None = None,
        periodic: bool = False,
        backend_preference: NetworkBackendType = NetworkBackendType.AUTO,
        boundary_conditions=None,
    ):
        self.width = width
        self.height = height or width
        self.periodic = periodic
        super().__init__(
            self.width * self.height,
            NetworkType.GRID,
            backend_preference,
            boundary_conditions=boundary_conditions,
        )
        self.create_network()

    def get_adjacency_matrix(self) -> NDArray:
        """The adjacency matrix as a dense array."""
        if self.network_data is None:
            raise ValueError("Network data not initialized. Call create_network() first.")
        return self.network_data.adjacency_matrix.toarray()

    def create_network(self, **kwargs) -> NetworkData:
        """Build the grid. ``force_backend=`` names the graph backend for this build, before ``backend_preference``."""
        nodes = self.width * self.height

        backend_type, backend = self._backend_to_build_with(kwargs.get("force_backend"))

        graph = backend.create_graph(nodes, directed=False)

        positions = np.zeros((nodes, 2))
        edges = []

        for i in range(self.height):
            for j in range(self.width):
                node_id = i * self.width + j
                positions[node_id] = [j, i]

                neighbors = self._get_grid_neighbors(i, j)
                for ni, nj in neighbors:
                    neighbor_id = ni * self.width + nj
                    if node_id < neighbor_id:  # Each edge once
                        edges.append((node_id, neighbor_id))

        # Two nodes that are a whole periodic axis have two edges, one of them across the seam. That is one edge of weight 2,
        # since a networkx graph keeps one edge for a pair.
        times = Counter(edges)
        if len(times) < len(edges):
            backend.add_edges(graph, list(times), np.array(list(times.values())))
        elif edges:
            backend.add_edges(graph, edges)

        self.network_data = self._create_network_data_from_backend(graph, backend_type, positions)

        return self.network_data

    def _walls(self) -> tuple[NDArray, NDArray] | None:
        """None of the four sides of a periodic network is a wall."""
        walls = super()._walls()
        if walls is None or not self.periodic:
            return walls
        return np.full(2, -np.inf), np.full(2, np.inf)

    def _wrapped_into_bounds(self, points: NDArray) -> NDArray:
        """A periodic network's period counts the edge back to the first node: ``width`` along x, ``height`` along y."""
        return np.mod(points, [self.width, self.height]) if self.periodic else points

    def _get_grid_neighbors(self, i: int, j: int) -> list[tuple[int, int]]:
        """The nodes next to (i, j) along the two axes, as (row, column)."""
        neighbors = []

        directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]

        for di, dj in directions:
            ni, nj = i + di, j + dj

            if self.periodic:
                ni = ni % self.height
                nj = nj % self.width
                neighbors.append((ni, nj))
            else:
                if 0 <= ni < self.height and 0 <= nj < self.width:
                    neighbors.append((ni, nj))

        return neighbors

    def compute_distance_matrix(self) -> np.ndarray:
        """Manhattan distances on the grid, the shorter way round each axis where it is periodic."""
        rows, columns = np.divmod(np.arange(self.num_nodes), self.width)
        distances = np.zeros((self.num_nodes, self.num_nodes))

        for position, length in ((rows, self.height), (columns, self.width)):
            apart = np.abs(position[:, None] - position)
            distances += np.minimum(apart, length - apart) if self.periodic else apart

        return distances


class RandomNetwork(NetworkGeometry):
    """Erdős–Rényi network: each pair of nodes is joined with probability ``connection_prob``, independently.

    The edges are drawn from NumPy's global generator when the object is built. ``create_network(seed=...)`` draws
    them again from a seed, which it sets on that generator. The node positions are random too and carry no
    meaning. The network need not be connected.
    """

    def __init__(
        self,
        num_nodes: int,
        connection_prob: float = 0.1,
        backend_preference: NetworkBackendType = NetworkBackendType.AUTO,
    ):
        self.connection_prob = connection_prob
        super().__init__(num_nodes, NetworkType.RANDOM, backend_preference)
        self.create_network()

    def get_adjacency_matrix(self) -> NDArray:
        """The adjacency matrix as a dense array."""
        if self.network_data is None:
            raise ValueError("Network data not initialized. Call create_network() first.")
        return self.network_data.adjacency_matrix.toarray()

    def create_network(self, seed: int | None = None, **kwargs) -> NetworkData:
        """Draw the edges and the positions, from ``seed`` if given. ``force_backend=`` names the graph backend for
        this build, before ``backend_preference``.
        """
        if seed is not None:
            np.random.seed(seed)

        backend_type, backend = self._backend_to_build_with(kwargs.get("force_backend"))

        graph = backend.create_graph(self.num_nodes, directed=False)

        edges = []
        for i in range(self.num_nodes):
            for j in range(i + 1, self.num_nodes):
                if np.random.random() < self.connection_prob:
                    edges.append((i, j))

        if edges:
            backend.add_edges(graph, edges)

        positions = np.random.rand(self.num_nodes, 2)

        self.network_data = self._create_network_data_from_backend(graph, backend_type, positions)

        return self.network_data

    def compute_distance_matrix(self) -> np.ndarray:
        """Shortest-path distances by Floyd-Warshall, O(N³), an edge as long as its weight. Needs networkx."""
        if not NETWORKX_AVAILABLE or nx is None:
            raise ImportError("NetworkX required for shortest path computation")

        if self.network_data is None:
            raise ValueError("Network data not initialized. Call create_network() first.")

        G = nx.from_scipy_sparse_array(self.network_data.adjacency_matrix)
        try:
            return np.array(nx.floyd_warshall_numpy(G))
        except AttributeError:
            # Hop counts, where networkx has no floyd_warshall_numpy
            paths = dict(nx.all_pairs_shortest_path_length(G))
            n = len(G.nodes())
            distance_matrix = np.full((n, n), np.inf)
            for i, i_paths in paths.items():
                for j, distance in i_paths.items():
                    distance_matrix[i, j] = distance
            return distance_matrix


class ScaleFreeNetwork(NetworkGeometry):
    """Barabási–Albert network: from a complete graph on m + 1 nodes, each new node is joined to m older ones, chosen
    with probability proportional to their degree. ``num_edges_per_node`` is m.

    The edges are drawn from NumPy's global generator when the object is built. ``create_network(seed=...)`` draws
    them again from a seed, which it sets on that generator. The nodes are placed near a circle, with random
    offsets; the positions carry no meaning.
    """

    def __init__(
        self,
        num_nodes: int,
        num_edges_per_node: int = 2,
        backend_preference: NetworkBackendType = NetworkBackendType.AUTO,
    ):
        self.num_edges_per_node = num_edges_per_node
        super().__init__(num_nodes, NetworkType.SCALE_FREE, backend_preference)
        self.create_network()

    def get_adjacency_matrix(self) -> NDArray:
        """The adjacency matrix as a dense array."""
        if self.network_data is None:
            raise ValueError("Network data not initialized. Call create_network() first.")
        return self.network_data.adjacency_matrix.toarray()

    def create_network(self, seed: int | None = None, **kwargs) -> NetworkData:
        """Draw the edges and the positions, from ``seed`` if given. ``force_backend=`` names the graph backend for
        this build, before ``backend_preference``.
        """
        if seed is not None:
            np.random.seed(seed)

        backend_type, backend = self._backend_to_build_with(kwargs.get("force_backend"))

        graph = backend.create_graph(self.num_nodes, directed=False)

        edges = self._generate_barabasi_albert_edges(seed)

        if edges:
            backend.add_edges(graph, edges)

        positions = self._generate_spring_positions(seed)

        self.network_data = self._create_network_data_from_backend(graph, backend_type, positions)

        return self.network_data

    def _generate_barabasi_albert_edges(self, seed: int | None = None) -> list[tuple[int, int]]:
        """The edges, by preferential attachment."""
        if seed is not None:
            np.random.seed(seed)

        edges = []
        node_degrees = np.zeros(self.num_nodes)

        # A complete graph on m + 1 nodes to start from
        initial_nodes = min(self.num_edges_per_node + 1, self.num_nodes)
        for i in range(initial_nodes):
            for j in range(i + 1, initial_nodes):
                edges.append((i, j))
                node_degrees[i] += 1
                node_degrees[j] += 1

        for new_node in range(initial_nodes, self.num_nodes):
            targets: list[int] = []
            total_degree = np.sum(node_degrees[:new_node])

            if total_degree > 0:
                probabilities = node_degrees[:new_node] / total_degree
                targets = np.random.choice(
                    new_node,
                    size=min(self.num_edges_per_node, new_node),
                    replace=False,
                    p=probabilities,
                ).tolist()
            else:
                # No edges yet, so no degrees to weight by
                targets = np.random.choice(
                    new_node, size=min(self.num_edges_per_node, new_node), replace=False
                ).tolist()

            for target in targets:
                edges.append((new_node, target))
                node_degrees[new_node] += 1
                node_degrees[target] += 1

        return edges

    def _generate_spring_positions(self, seed: int | None = None) -> np.ndarray:
        """Positions on the unit circle, with a normal offset of standard deviation 0.1."""
        if seed is not None:
            np.random.seed(seed)

        angles = np.linspace(0, 2 * np.pi, self.num_nodes, endpoint=False)
        radius = 1.0
        positions = np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])

        positions += 0.1 * np.random.randn(self.num_nodes, 2)

        return positions

    def compute_distance_matrix(self) -> np.ndarray:
        """Shortest-path distances by Floyd-Warshall, O(N³), an edge as long as its weight. Needs networkx."""
        if not NETWORKX_AVAILABLE or nx is None:
            raise ImportError("NetworkX required for shortest path computation")

        if self.network_data is None:
            raise ValueError("Network data not initialized. Call create_network() first.")

        G = nx.from_scipy_sparse_array(self.network_data.adjacency_matrix)
        try:
            return np.array(nx.floyd_warshall_numpy(G))
        except AttributeError:
            # Hop counts, where networkx has no floyd_warshall_numpy
            paths = dict(nx.all_pairs_shortest_path_length(G))
            n = len(G.nodes())
            distance_matrix = np.full((n, n), np.inf)
            for i, i_paths in paths.items():
                for j, distance in i_paths.items():
                    distance_matrix[i, j] = distance
            return distance_matrix


class CustomNetwork(NetworkGeometry):
    """
    A network from an adjacency matrix, or from a networkx graph with `from_networkx`.

    The graph is undirected: the number of edges is half the number of nonzero entries. A matrix that is not symmetric
    beyond rounding is refused; its diagonal has to be 0, which is not checked.

    Example:
        >>> import networkx as nx
        >>> network = CustomNetwork.from_networkx(nx.path_graph(4))
        >>> network.num_nodes, network.network_data.num_edges
        (4, 3)
    """

    def __init__(
        self,
        adjacency_matrix: csr_matrix | np.ndarray,
        node_positions: np.ndarray | None = None,
        backend_preference: NetworkBackendType = NetworkBackendType.AUTO,
    ):
        """
        Args:
            adjacency_matrix: (N, N), sparse or dense, symmetric with a zero diagonal
            node_positions: (N, d) node positions, or None
            backend_preference: Kept with the network, which builds no graph with it
        """
        if isinstance(adjacency_matrix, np.ndarray):
            adjacency_matrix = csr_matrix(adjacency_matrix)

        num_nodes = adjacency_matrix.shape[0]
        super().__init__(num_nodes, NetworkType.CUSTOM, backend_preference)

        self._adjacency_matrix = adjacency_matrix
        self._node_positions = node_positions

        self.create_network()

    @classmethod
    def from_networkx(
        cls,
        graph: nx.Graph,
        node_positions: np.ndarray | None = None,
        backend_preference: NetworkBackendType = NetworkBackendType.AUTO,
    ) -> CustomNetwork:
        """
        A network from a networkx graph, its nodes in the graph's order.

        Args:
            graph: An undirected networkx graph. An edge's ``weight`` attribute is its entry in the adjacency matrix,
                1 without one
            node_positions: (N, d) node positions. None takes the graph's ``pos`` node attribute if it has one
            backend_preference: Kept with the network, which builds no graph with it
        """
        if not NETWORKX_AVAILABLE or nx is None:
            raise ImportError("NetworkX is required for from_networkx()")

        adjacency_matrix = nx.adjacency_matrix(graph)

        if node_positions is None:
            pos_dict = nx.get_node_attributes(graph, "pos")
            if pos_dict:
                nodes = list(graph.nodes())
                node_positions = np.array([pos_dict[n] for n in nodes])

        return cls(adjacency_matrix, node_positions, backend_preference)

    def get_adjacency_matrix(self) -> np.ndarray:
        """The adjacency matrix as a dense array."""
        return self._adjacency_matrix.toarray()

    def create_network(self, **kwargs) -> NetworkData:
        """Build `NetworkData` from the stored matrix."""
        # Each edge of an undirected graph is two entries
        num_edges = self._adjacency_matrix.nnz // 2

        self.network_data = NetworkData(
            adjacency_matrix=self._adjacency_matrix,
            num_nodes=self._num_nodes,
            num_edges=num_edges,
            network_type=NetworkType.CUSTOM,
            node_positions=self._node_positions,
        )

        return self.network_data

    def compute_distance_matrix(self) -> np.ndarray:
        """Shortest-path distances by Floyd-Warshall, O(N³), an edge as long as its weight. Needs networkx."""
        if not NETWORKX_AVAILABLE or nx is None:
            raise ImportError("NetworkX required for shortest path computation")

        G = nx.from_scipy_sparse_array(self._adjacency_matrix)

        try:
            return np.array(nx.floyd_warshall_numpy(G))
        except AttributeError:
            # Hop counts, where networkx has no floyd_warshall_numpy
            paths = dict(nx.all_pairs_shortest_path_length(G))
            n = len(G.nodes())
            distance_matrix = np.full((n, n), np.inf)
            for i, i_paths in paths.items():
                for j, distance in i_paths.items():
                    distance_matrix[i, j] = distance
            return distance_matrix


def create_network(
    network_type: str | NetworkType,
    num_nodes: int,
    backend_preference: NetworkBackendType = NetworkBackendType.AUTO,
    **kwargs,
) -> NetworkGeometry:
    """
    Build a network by its kind.

    Args:
        network_type: GRID, RANDOM, SCALE_FREE or CUSTOM, as a member or its value. The other kinds raise ValueError
        num_nodes: Number of nodes, for RANDOM and SCALE_FREE. GRID reads it for a side that is not given, ``width`` =
            int(sqrt(num_nodes)) and ``height`` = num_nodes // width, so 7 gives a grid of 6 nodes. CUSTOM takes the
            size of its graph
        backend_preference: The graph backend to build with. AUTO leaves it to `set_preferred_backend` and, where that
            names none, to the number of nodes. One that is not installed raises. CUSTOM builds no graph and only keeps it
        **kwargs: For GRID ``width``, ``height``, ``periodic``; for RANDOM ``connection_prob``; for SCALE_FREE
            ``num_edges_per_node``; for CUSTOM ``graph`` or ``adjacency_matrix``, and ``node_positions``. Another name
            is ignored
    """
    if isinstance(network_type, str):
        network_type = NetworkType(network_type)

    if network_type == NetworkType.GRID:
        width = kwargs.get("width", int(np.sqrt(num_nodes)))
        height = kwargs.get("height", num_nodes // width)
        periodic = kwargs.get("periodic", False)
        return GridNetwork(width, height, periodic, backend_preference)

    elif network_type == NetworkType.RANDOM:
        connection_prob = kwargs.get("connection_prob", 0.1)
        return RandomNetwork(num_nodes, connection_prob, backend_preference)

    elif network_type == NetworkType.SCALE_FREE:
        num_edges_per_node = kwargs.get("num_edges_per_node", 2)
        return ScaleFreeNetwork(num_nodes, num_edges_per_node, backend_preference)

    elif network_type == NetworkType.CUSTOM:
        graph = kwargs.get("graph")
        adjacency_matrix = kwargs.get("adjacency_matrix")
        node_positions = kwargs.get("node_positions")

        if graph is not None:
            return CustomNetwork.from_networkx(
                graph,
                node_positions=node_positions,
                backend_preference=backend_preference,
            )
        elif adjacency_matrix is not None:
            return CustomNetwork(
                adjacency_matrix,
                node_positions=node_positions,
                backend_preference=backend_preference,
            )
        else:
            raise ValueError(
                "NetworkType.CUSTOM requires either 'graph' (networkx Graph) or 'adjacency_matrix' in kwargs"
            )

    else:
        raise ValueError(f"Unsupported network type: {network_type}")


def compute_network_statistics(network_data: NetworkData) -> dict[str, float]:
    """The network's size, density, degrees, clustering and connectivity, with three figures from the spectrum of its
    Laplacian: the second smallest eigenvalue, its distance from the smallest, and the largest. If the spectrum
    cannot be computed they are left out, with a warning and ``spectral_analysis_failed``.
    """
    stats = {
        "num_nodes": network_data.num_nodes,
        "num_edges": network_data.num_edges,
        "density": network_data.metadata.get("density", 0),
        "average_degree": network_data.metadata.get("average_degree", 0),
        "max_degree": network_data.metadata.get("max_degree", 0),
        "clustering_coefficient": network_data.metadata.get("clustering_coefficient", 0),
        "is_connected": network_data.is_connected,
        "is_directed": network_data.is_directed,
        "is_weighted": network_data.is_weighted,
    }

    try:
        if network_data.laplacian_matrix is not None:
            L = network_data.laplacian_matrix.toarray()
            eigenvals = np.linalg.eigvals(L)
            eigenvals = np.sort(eigenvals)

            stats.update(
                {
                    "algebraic_connectivity": eigenvals[1] if len(eigenvals) > 1 else 0,
                    "spectral_gap": (eigenvals[1] - eigenvals[0] if len(eigenvals) > 1 else 0),
                    "largest_eigenvalue": eigenvals[-1],
                }
            )
    except (ValueError, np.linalg.LinAlgError, MemoryError) as e:
        logger.warning(
            "Spectral analysis failed for network with %d nodes: %s. "
            "Spectral properties will be omitted from statistics.",
            network_data.num_nodes,
            e,
        )
        stats["spectral_analysis_failed"] = True

    return stats
