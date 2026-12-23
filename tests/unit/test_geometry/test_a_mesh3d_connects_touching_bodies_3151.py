"""`Mesh3D` and `Mesh2D` join the bodies of a CAD file that touch or overlap, and refuse them in a user's function (#3151,
#3154)."""

from __future__ import annotations

import warnings

import pytest

import numpy as np

from mfgarchon.geometry import Mesh2D, Mesh3D


def _pieces(data) -> int:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    first, others = np.repeat(data.elements[:, 0], data.elements.shape[1] - 1), data.elements[:, 1:].ravel()
    links = coo_matrix((np.ones(first.size), (first, others)), shape=(data.num_vertices,) * 2)
    return connected_components(links)[0]


def test_a_mesh3d_never_leaves_touching_bodies_unconnected(tmp_path):
    """A small box stands on the unit cube. Volumes and wall areas are known from the boxes; unjoined, they are two pieces.

    From a STEP file they are joined: each outer wall has a group, the rest of the cube's top included, and the face between
    the two has none, so nothing is warned about. From a function they are refused, with gmsh closed, as are overlapping
    ones and one box given twice, unless the function joins them itself. Bodies that are apart are left alone.
    `Mesh2D` treats surfaces the same: here a small square beside the unit square.
    """
    gmsh = pytest.importorskip("gmsh")
    pytest.importorskip("meshio")

    def boxes(*corners, join=False):
        def build(_mesh=None):
            occ = gmsh.model.occ
            bodies = [(3, occ.addBox(0, 0, 0, 1, 1, 1)), *((3, occ.addBox(*c, 0.4, 0.4, 0.4)) for c in corners)]
            if join:
                occ.fragment(bodies, [])
            occ.synchronize()

        return build

    on_top, across, apart = (0.3, 0.3, 1.0), (0.3, 0.3, 0.8), (0.3, 0.3, 1.1)
    file = str(tmp_path / "stack.step")
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    boxes(on_top)()
    gmsh.write(file)
    gmsh.finalize()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stack = Mesh3D(domain_type="cad_import", cad_file=file, mesh_size=0.4).generate_mesh()
    np.testing.assert_allclose(stack.compute_element_volumes().sum(), 1.0 + 0.4**3, rtol=1e-12)
    assert _pieces(stack) == 1
    faces = stack.vertices[stack.boundary_faces]
    areas = 0.5 * np.linalg.norm(np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]), axis=1)
    np.testing.assert_allclose(
        np.sort(np.bincount(stack.boundary_tags, areas)), [0.0] + [0.16] * 5 + [1.0 - 0.16] + [1.0] * 5, rtol=1e-12
    )

    for corners in ((on_top,), (across,), (apart, apart)):
        with pytest.raises(ValueError, match="bodies that touch or overlap"):
            Mesh3D(domain_type="custom", geometry_func=boxes(*corners), mesh_size=0.4).generate_mesh()
        assert not gmsh.isInitialized()
    for build, pieces in ((boxes(on_top, join=True), 1), (boxes(apart), 2)):
        assert _pieces(Mesh3D(domain_type="custom", geometry_func=build, mesh_size=0.4).generate_mesh()) == pieces

    def squares(x):
        def build(_gmsh=None):
            occ = gmsh.model.occ
            first, _ = occ.addRectangle(0, 0, 0, 1, 1), occ.addRectangle(x, 0.3, 0, 0.4, 0.4)
            occ.synchronize()
            return first

        return build

    file = str(tmp_path / "squares.step")
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    squares(1.0)()
    gmsh.write(file)
    gmsh.finalize()
    flat = Mesh2D(domain_type="cad_import", cad_file=file, mesh_size=0.4).generate_mesh()
    np.testing.assert_allclose(flat.compute_element_volumes().sum(), 1.0 + 0.4**2, rtol=1e-12)
    assert _pieces(flat) == 1
    with pytest.raises(ValueError, match="bodies that touch or overlap"):
        Mesh2D(domain_type="custom", geometry_func=squares(1.0), mesh_size=0.4).generate_mesh()
    assert not gmsh.isInitialized()
    assert _pieces(Mesh2D(domain_type="custom", geometry_func=squares(1.1), mesh_size=0.4).generate_mesh()) == 2
