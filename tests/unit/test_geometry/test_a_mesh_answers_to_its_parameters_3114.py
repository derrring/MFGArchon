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
    fine = mesh.generate_mesh()
    np.testing.assert_array_equal(fine.vertices, Mesh2D(mesh_size=0.1).generate_mesh().vertices)
    assert fine.num_vertices > coarse.num_vertices
    mesh.xmax = 2.0
    np.testing.assert_allclose(_area(mesh), 2.0, rtol=1e-12)

    given = Mesh2D(mesh_size=0.5)
    given.mesh_data = fine
    with pytest.raises(ValueError, match="mesh_size"):
        given.set_mesh_parameters(mesh_size=0.2)


def test_a_drawing_that_is_not_synchronized_is_refused():
    """What the function draws, cuts, moves or removes after its last synchronize() was left out without an error: the
    first gave area 1 in place of 0.96. Where the function fails, the gmsh session ends, or the next mesh of the process
    would be built in it."""
    gmsh = pytest.importorskip("gmsh")
    pytest.importorskip("meshio")
    occ = gmsh.model.occ

    late = [
        lambda: occ.cut([(2, 1)], [(2, occ.addRectangle(0.4, 0.4, 0, 0.2, 0.2))]),
        lambda: occ.dilate([(2, 2)], 3, 0, 0, 2, 1, 1),
        lambda: occ.remove([(2, 2)]),
        lambda: gmsh.model.removeEntities([(2, 2)]),
    ]

    def draw(_gmsh):
        occ.addRectangle(0, 0, 0, 1, 1)
        occ.addRectangle(3, 0, 0, 1, 1)
        occ.synchronize()

    def fail(_gmsh):
        raise RuntimeError("in geometry_func")

    np.testing.assert_allclose(_area(Mesh2D(domain_type="custom", geometry_func=draw)), 2.0, rtol=1e-12)
    for change in late:

        def draw_and_change(gmsh_module, change=change):
            draw(gmsh_module)
            change()

        with pytest.raises(ValueError, match="synchronize"):
            Mesh2D(domain_type="custom", geometry_func=draw_and_change).generate_mesh()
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
