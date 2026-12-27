"""`Mesh2D` cuts each hole it is given, or refuses the list: a mesh without one of them is another domain (#3220)."""

from __future__ import annotations

import pytest

from mfgarchon.geometry import Mesh2D

HOLE = {"type": "rectangle", "bounds": (0.4, 0.6, 0.4, 0.6)}


def _unit_square(gmsh):
    square = gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
    gmsh.model.occ.synchronize()
    return square


def test_a_mesh2d_refuses_the_holes_it_does_not_cut():
    """Of two holes, the one that no branch read or that lies outside was left out with no word, and a key that nothing
    read was ignored. A custom domain's hole was left out after a warning."""
    pytest.importorskip("gmsh")
    pytest.importorskip("meshio")
    for second in (
        {"type": "ellipse", "center": (0.8, 0.8), "radius": 0.1},
        {"type": "circle", "center": (3.0, 3.0), "radius": 0.1},
        {"type": "circle", "center": (0.8, 0.8), "radius": 0.1, "radius_y": 0.05},
    ):
        with pytest.raises(ValueError, match=r"holes\[1\]"):
            Mesh2D(mesh_size=0.3, holes=[HOLE, second]).generate_mesh()
    with pytest.raises(ValueError, match="custom"):
        Mesh2D(domain_type="custom", geometry_func=_unit_square, mesh_size=0.3, holes=[HOLE]).generate_mesh()
