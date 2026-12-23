"""`Mesh2D` and `Mesh3D` place gmsh's nodes by tag, and keep only the nodes of their elements (#3141).

gmsh lists its nodes entity by entity. On these domains that is not tag order, or the list holds nodes of no element.
"""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon.geometry import Mesh2D, Mesh3D


def _boxes_with_one_group(_mesh) -> None:
    """The unit cube as two boxes sharing x = 1/2, with one physical group: the walls x = 0 and x = 1."""
    import gmsh

    occ = gmsh.model.occ
    occ.fragment([(3, occ.addBox(0, 0, 0, 0.5, 1, 1))], [(3, occ.addBox(0.5, 0, 0, 0.5, 1, 1))])
    occ.synchronize()
    walls = [s for _, s in gmsh.model.getEntities(2) if abs(occ.getCenterOfMass(2, s)[0] - 0.5) > 0.49]
    gmsh.model.addPhysicalGroup(2, walls, 7)


def _box_beside_a_loose_surface(_mesh) -> None:
    """The unit cube, and a tagged square that is the side of no volume."""
    import gmsh

    gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)
    square = gmsh.model.occ.addRectangle(2, 0, 0, 1, 1)
    gmsh.model.occ.synchronize()
    gmsh.model.addPhysicalGroup(2, [square], 9)


@pytest.mark.parametrize(
    ("build", "measure", "rtol"),
    [
        # the mesh is a polygon inscribed in the disc: 1.1% short at this size
        (lambda: Mesh2D(domain_type="circle", center=(0.0, 0.0), radius=1.0, mesh_size=0.3), np.pi, 0.02),
        (lambda: Mesh3D(domain_type="custom", geometry_func=_boxes_with_one_group, mesh_size=0.35), 1.0, 1e-10),
        (lambda: Mesh3D(domain_type="custom", geometry_func=_box_beside_a_loose_surface, mesh_size=0.35), 1.0, 1e-10),
    ],
    ids=["disc", "boxes, one group", "box beside a loose surface"],
)
@pytest.mark.filterwarnings("ignore:The mesh does not keep these surface groups")  # the loose surface's (#3131)
def test_a_generated_mesh_has_its_domains_measure(build, measure, rtol):
    """The elements' measures sum to the domain's, every vertex is a node of an element, and each tagged face is a side
    of one, which the conversion to scikit-fem checks."""
    pytest.importorskip("gmsh")
    pytest.importorskip("meshio")
    pytest.importorskip("skfem")
    from mfgarchon.alg.numerical.fem.mesh_adapter import meshdata_to_skfem

    data = build().generate_mesh()
    np.testing.assert_allclose(data.compute_element_volumes().sum(), measure, rtol=rtol)
    np.testing.assert_array_equal(np.unique(data.elements), np.arange(data.num_vertices))
    meshdata_to_skfem(data)


def test_a_model_that_mixes_element_types_is_refused():
    """Two rectangles, one of them meshed with quads: keeping the triangles alone would mesh half the domain. The refusal
    ends the gmsh session, whose options would otherwise act on the next mesh."""
    gmsh = pytest.importorskip("gmsh")
    pytest.importorskip("meshio")

    def half_in_quads(_gmsh):
        occ = gmsh.model.occ
        left, right = occ.addRectangle(0, 0, 0, 0.5, 1), occ.addRectangle(0.5, 0, 0, 0.5, 1)
        occ.fragment([(2, left)], [(2, right)])
        occ.synchronize()
        gmsh.model.mesh.setTransfiniteSurface(left)
        gmsh.model.mesh.setRecombine(2, left)
        return right

    with pytest.raises(ValueError, match=r"mixes element types \(Triangle 3, Quadrilateral 4\)"):
        Mesh2D(domain_type="custom", geometry_func=half_in_quads, mesh_size=0.2).generate_mesh()
    assert not gmsh.isInitialized()
