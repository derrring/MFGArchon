"""The mesh of a `Mesh2D` or a `Mesh3D` is the one its parameters and its drawing give, at every call (#3114, #3279).

Both take the rules tested here from their base class. The areas are known from the shapes.
"""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon.geometry import Mesh2D

SQUARE = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]


def _area(mesh) -> float:
    return float(mesh.generate_mesh().compute_element_volumes().sum())


def test_a_changed_parameter_gives_a_new_mesh():
    """A mesh that exists was returned after a change of its size or its shape, and a problem was built on it. A mesh
    that was put into ``mesh_data`` came from no parameter, so the change is refused."""
    pytest.importorskip("gmsh")
    pytest.importorskip("meshio")
    mesh = Mesh2D(mesh_size=0.5)
    coarse = mesh.generate_mesh()
    assert mesh.generate_mesh() is coarse

    mesh.set_mesh_parameters(mesh_size=0.1)
    assert mesh.mesh_data is None
    fine = mesh.generate_mesh()
    np.testing.assert_array_equal(fine.vertices, Mesh2D(mesh_size=0.1).generate_mesh().vertices)
    assert fine.num_vertices > coarse.num_vertices
    mesh.xmax = 2.0
    np.testing.assert_allclose(_area(mesh), 2.0, rtol=1e-12)
    mesh.holes.append({"type": "rectangle", "bounds": (0.1, 0.9, 0.1, 0.9)})
    np.testing.assert_allclose(_area(mesh), 1.36, rtol=1e-12)
    mesh.holes[0]["bounds"] = (0.1, 1.9, 0.1, 0.9)
    np.testing.assert_allclose(_area(mesh), 0.56, rtol=1e-12)

    given = Mesh2D(mesh_size=0.5)
    given.mesh_data = fine
    with pytest.raises(ValueError, match="mesh_size"):
        given.set_mesh_parameters(mesh_size=0.2)


def test_a_geometry_func_is_meshed_as_it_leaves_the_drawing():
    """A cut after the function's last synchronize() was left out: area 1 in place of 0.96. A body that the function took
    out of the model alone would come back with that cut, and is refused. Where the function fails, the gmsh session
    ends, or the next mesh of the process would be built in it."""
    gmsh = pytest.importorskip("gmsh")
    pytest.importorskip("meshio")
    occ = gmsh.model.occ

    def cut_last(_gmsh):
        square = occ.addRectangle(0, 0, 0, 1, 1)
        occ.synchronize()
        occ.cut([(2, square)], [(2, occ.addRectangle(0.4, 0.4, 0, 0.2, 0.2))])

    def remove_from_the_model(_gmsh):
        occ.fragment([(2, occ.addRectangle(0, 0, 0, 1, 1))], [(2, occ.addRectangle(0.4, 0.4, 0, 0.2, 0.2))])
        occ.synchronize()
        gmsh.model.removeEntities([(2, 2)])

    def fail(_gmsh):
        raise RuntimeError("in geometry_func")

    np.testing.assert_allclose(
        _area(Mesh2D(domain_type="custom", geometry_func=cut_last, mesh_size=0.3)), 0.96, rtol=1e-12
    )
    with pytest.raises(ValueError, match=r"occ\.remove"):
        Mesh2D(domain_type="custom", geometry_func=remove_from_the_model).generate_mesh()
    with pytest.raises(RuntimeError, match="in geometry_func"):
        Mesh2D(domain_type="custom", geometry_func=fail).generate_mesh()
    assert not gmsh.isInitialized()


def test_a_polygon_that_lists_a_point_twice_is_refused():
    """A closed ring was meshed with two nodes at its first point and an element of no area between them. The second
    ring's ends differ by rounding."""
    pytest.importorskip("gmsh")
    pytest.importorskip("meshio")
    angles = np.linspace(0.0, 2.0 * np.pi, 7)
    for ring, last in (([*SQUARE, SQUARE[0]], 4), (np.column_stack([np.cos(angles), np.sin(angles)]), 6)):
        with pytest.raises(ValueError, match=rf"vertices\[{last}\]"):
            Mesh2D(domain_type="polygon", vertices=ring).generate_mesh()
