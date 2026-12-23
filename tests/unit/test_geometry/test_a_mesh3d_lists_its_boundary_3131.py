"""`Mesh3D` lists the faces of one element, and keeps a surface group whole or not at all (#3131)."""

from __future__ import annotations

import warnings

import pytest

import numpy as np

from mfgarchon.geometry import Mesh3D
from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions

INSIDE, MIXED, LOOSE, SHARES_A_WALL, WALL, LEFT = 1, 2, 3, 4, 5, 6


def _two_boxes_and_a_loose_square(_mesh) -> None:
    """The unit cube as two boxes sharing x = 1/2, and a square that is the side of neither."""
    import gmsh

    occ = gmsh.model.occ
    occ.fragment([(3, occ.addBox(0, 0, 0, 0.5, 1, 1))], [(3, occ.addBox(0.5, 0, 0, 0.5, 1, 1))])
    loose = occ.addRectangle(2, 0, 0, 1, 1)
    occ.synchronize()

    def at(axis, value):
        surfaces = [s for _, s in gmsh.model.getEntities(2) if s != loose]
        return [s for s in surfaces if abs(occ.getCenterOfMass(2, s)[axis] - value) < 1e-9 and _flat(s, axis)]

    def _flat(surface, axis):
        box = gmsh.model.getBoundingBox(2, surface)
        return box[axis + 3] - box[axis] < 1e-3

    group = gmsh.model.addPhysicalGroup  # a face of two groups goes to the higher tag
    group(2, at(0, 0.5), INSIDE)
    group(2, at(0, 1.0) + at(0, 0.5), MIXED)
    group(2, [loose], LOOSE)
    group(2, at(1, 0.0) + at(2, 0.0), SHARES_A_WALL)
    group(2, at(1, 0.0), WALL)
    group(2, at(0, 0.0), LEFT)


def test_a_mesh3d_lists_its_boundary_and_keeps_whole_groups():
    """scikit-fem's boundary is the reference for the faces, and the wall each kept group names for its facets.

    The groups not kept hold a face inside the domain, on no element, or in a group with a higher tag. A condition on one is
    refused where a solver reads it: main imposed SHARES_A_WALL on the part WALL does not take.
    """
    pytest.importorskip("gmsh")
    pytest.importorskip("meshio")
    pytest.importorskip("skfem")
    from mfgarchon.alg.numerical.fem.assembly import create_basis
    from mfgarchon.alg.numerical.fem.bc_adapter import get_dirichlet_dofs_and_values
    from mfgarchon.alg.numerical.fem.mesh_adapter import meshdata_to_skfem

    mesh = Mesh3D(domain_type="custom", geometry_func=_two_boxes_and_a_loose_square, mesh_size=0.35)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        data = mesh.generate_mesh()
    fem = meshdata_to_skfem(data)
    boundary = fem.facets[:, fem.boundary_facets()].T
    assert sorted(map(tuple, np.sort(data.boundary_faces, axis=1))) == sorted(map(tuple, np.sort(boundary, axis=1)))

    corners = fem.p[:, fem.facets]
    for tag, axis in ((WALL, 1), (LEFT, 0)):
        np.testing.assert_array_equal(
            np.sort(fem.boundaries[f"region_{tag}"]), np.flatnonzero((corners[axis] < 1e-12).all(axis=0))
        )
    basis = create_basis(fem)
    for tag in (INSIDE, MIXED, LOOSE, SHARES_A_WALL):
        named = BCSegment(name="named", bc_type=BCType.DIRICHLET, value=1.0, boundary=f"region_{tag}")
        with pytest.raises(ValueError, match=rf"names boundary='region_{tag}', which this mesh does not resolve"):
            get_dirichlet_dofs_and_values(
                basis, BoundaryConditions(dimension=3, segments=[named], default_bc=BCType.NO_FLUX)
            )
    (warned,) = [str(w.message) for w in caught if "does not keep these surface groups" in str(w.message)]
    assert [tag for tag in range(1, 7) if f"region_{tag}:" in warned] == [INSIDE, MIXED, LOOSE, SHARES_A_WALL]
