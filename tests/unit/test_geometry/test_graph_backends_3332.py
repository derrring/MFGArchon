"""The library that builds a network's graph is the one that the caller names, and every library builds the same graph, with
the same degrees."""

import sys

import pytest

import numpy as np
from scipy.sparse import csr_array

from mfgarchon.geometry.graph import network_backend
from mfgarchon.geometry.graph.network_backend import (
    BackendNotAvailableError,
    NetworkBackendType,
    get_backend_manager,
    set_preferred_backend,
)
from mfgarchon.geometry.graph.network_geometry import CustomNetwork, GridNetwork

AUTO, IGRAPH, NETWORKX = NetworkBackendType.AUTO, NetworkBackendType.IGRAPH, NetworkBackendType.NETWORKX


@pytest.fixture(autouse=True)
def _no_preference(monkeypatch):
    """Without a preference, and with the one before it back afterwards."""
    monkeypatch.setattr(network_backend, "_backend_manager", None)


def _built_with(own=AUTO, **call):
    network = GridNetwork(2, 3, periodic=True, backend_preference=own)
    if call:
        network.create_network(**call)
    # Two edges along each axis at every node, also along the axis of two nodes: one of its edges crosses the seam
    np.testing.assert_array_equal(network.get_adjacency_matrix().sum(axis=1), 4)
    # Those two are one edge of weight 2, so a node has three neighbours. networkx gives a matrix as a sparse array
    data = network.network_data
    library = get_backend_manager().get_backend(data.backend_type)
    np.testing.assert_array_equal(library.node_degrees(data.backend_graph), 3)
    for read in (data, CustomNetwork(csr_array(data.adjacency_matrix)).network_data):
        assert {read.get_node_degree(node) for node in range(6)} == {3}
        assert read.metadata["average_degree"] == read.metadata["max_degree"] == 3
    return data.backend_type


def test_a_call_goes_before_the_network_and_the_network_before_the_preference():
    pytest.importorskip("networkx")
    assert _built_with(NETWORKX) is NETWORKX
    assert _built_with() is IGRAPH  # one network's own backend is not the next one's
    set_preferred_backend(NETWORKX)
    assert _built_with() is NETWORKX
    assert _built_with(force_backend=AUTO) is NETWORKX
    assert _built_with(IGRAPH) is IGRAPH
    assert _built_with(IGRAPH, force_backend=AUTO) is IGRAPH
    assert _built_with(IGRAPH, force_backend=NETWORKX) is NETWORKX
    get_backend_manager(AUTO)
    assert _built_with() is IGRAPH


def test_a_backend_that_is_not_installed_is_refused(monkeypatch):
    monkeypatch.setitem(sys.modules, "networkit", None)
    for name_it in (
        lambda networkit: set_preferred_backend(networkit),
        lambda networkit: GridNetwork(3, 3, backend_preference=networkit),
        lambda networkit: GridNetwork(3, 3).create_network(force_backend=networkit),
    ):
        with pytest.raises(BackendNotAvailableError, match="networkit"):
            name_it(NetworkBackendType.NETWORKIT)
