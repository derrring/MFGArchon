"""
Geometry Infrastructure for Meshfree MFG Methods

This module provides dimension-agnostic implicit domain representation for
particle-collocation methods. No mesh generation required!

Key Components:
- ImplicitDomain: Base class using signed distance functions (SDFs)
- Hyperrectangle: Axis-aligned boxes (most common)
- Hypersphere: Balls/circles (for obstacles)
- CSG Operations: Union, Intersection, Complement (for mazes)

Example: Domain with Circular Obstacle
---------------------------------------
>>> import numpy as np
>>> from mfgarchon.geometry.implicit import DifferenceDomain, Hyperrectangle, Hypersphere
>>>
>>> # Base domain: unit square [0,1]²
>>> square = Hyperrectangle(np.array([[0, 1], [0, 1]]))
>>>
>>> # Circular obstacle at center
>>> obstacle = Hypersphere(center=[0.5, 0.5], radius=0.2)
>>>
>>> # Navigable domain = square \\ obstacle
>>> domain = DifferenceDomain(square, obstacle)
>>>
>>> # Sample particles (automatically avoids obstacle!)
>>> particles = domain.sample_uniform(5000)
>>> assert np.all(domain.contains(particles))  # All valid

Advantages Over Mesh Methods:
- Memory: O(d) vs O(N^d) for mesh
- Obstacles: Free with CSG operations
- Dimension-agnostic: Same code for 2D, 3D, 4D, ..., 100D
- Particle-friendly: Natural boundary handling
"""

from .csg_operations import (
    ComplementDomain,
    DifferenceDomain,
    IntersectionDomain,
    UnionDomain,
)
from .hyperrectangle import Hyperrectangle
from .hypersphere import Hypersphere
from .implicit_domain import ImplicitDomain
from .point_cloud import PointCloudGeometry

__all__ = [
    "ComplementDomain",
    "DifferenceDomain",
    "Hyperrectangle",
    "Hypersphere",
    "ImplicitDomain",
    "IntersectionDomain",
    "PointCloudGeometry",
    "UnionDomain",
]

__version__ = "0.1.0"
