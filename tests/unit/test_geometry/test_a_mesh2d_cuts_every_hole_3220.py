"""`Mesh2D` cuts each hole it is given, or refuses the list: a mesh without one of them is another domain (#3220)."""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon.geometry import Mesh2D

HOLE = {"type": "rectangle", "bounds": (0.4, 0.6, 0.4, 0.6)}


def _unit_square(gmsh):
    square = gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
    gmsh.model.occ.synchronize()
    return square


def test_a_mesh2d_cuts_every_hole_or_refuses_the_list():
    """A custom domain's hole was left out after a warning, and the mesh had area 1. The area is exact, since every side
    is straight. Of two holes, the one that no branch read or that lies outside was left out with no word, and a key
    that nothing read was ignored."""
    pytest.importorskip("gmsh")
    pytest.importorskip("meshio")
    custom = Mesh2D(domain_type="custom", geometry_func=_unit_square, mesh_size=0.3, holes=[HOLE]).generate_mesh()
    np.testing.assert_allclose(custom.compute_element_volumes().sum(), 1.0 - 0.2**2, rtol=1e-12)

    for second in (
        {"type": "ellipse", "center": (0.8, 0.8), "radius": 0.1},
        {"type": "circle", "center": (3.0, 3.0), "radius": 0.1},
        {"type": "circle", "center": (0.8, 0.8), "radius": 0.1, "radius_y": 0.05},
    ):
        with pytest.raises(ValueError, match=r"holes\[1\]"):
            Mesh2D(mesh_size=0.3, holes=[HOLE, second]).generate_mesh()
