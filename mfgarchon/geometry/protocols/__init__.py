"""
Geometry trait protocols for capability-based interface design.

This module defines trait protocols that geometries can implement to advertise
their capabilities. Solvers can check for required traits at runtime using
isinstance() checks.

Architecture:
- **Graph Traits** (graph.py): Graph Laplacian, Adjacency, Spatial Embedding (discrete)
- **Topology Traits** (topology.py): Manifold, Lipschitz, Periodic
- **Region Traits** (regions.py): Boundary marking and query capabilities

Design Pattern:
    class MyNetwork(GeometryProtocol, SupportsGraphLaplacian, SupportsAdjacency):
        def get_graph_laplacian(self, ...):
            # Implementation for graph Laplacian L = D - A
            ...

A grid's differential operators are not a trait: `mfgarchon.operators` builds them from the geometry (#3128).

Created: 2026-01-17 (Issue #590 - Phase 1.1, extended in Phase 1.3)
Part of: Geometry & BC Architecture Implementation (Issue #589)
"""

from .graph import (
    SupportsAdjacency,
    SupportsGraphDistance,
    SupportsGraphLaplacian,
    SupportsSpatialEmbedding,
)
from .regions import (
    SupportsBoundaryDistance,
    SupportsBoundaryNormal,
    SupportsBoundaryProjection,
    SupportsRegionMarking,
)
from .topology import (
    SupportsLipschitz,
    SupportsManifold,
    SupportsPeriodic,
)

__all__ = [
    # Graph traits (discrete geometries)
    "SupportsGraphLaplacian",
    "SupportsAdjacency",
    "SupportsSpatialEmbedding",
    "SupportsGraphDistance",
    # Region traits
    "SupportsBoundaryNormal",
    "SupportsBoundaryProjection",
    "SupportsBoundaryDistance",
    "SupportsRegionMarking",
    # Topology traits
    "SupportsManifold",
    "SupportsLipschitz",
    "SupportsPeriodic",
]
