"""`Mesh3D` cuts each hole from every volume, and its physical groups survive the cut or are named (#3149)."""

from __future__ import annotations

import warnings

import pytest

import numpy as np

from mfgarchon.geometry import Mesh3D

FRONT, LEFT, LEFT_BOX, RIGHT_BOX = 1, 2, 11, 12


def _two_boxes(_mesh) -> None:
    """The unit cube as two boxes sharing x = 1/2. Groups: the wall y = 0, half of it on each box, the wall x = 0, and
    each box."""
    import gmsh

    model, occ = gmsh.model, gmsh.model.occ
    occ.fragment([(3, occ.addBox(0, 0, 0, 0.5, 1, 1))], [(3, occ.addBox(0.5, 0, 0, 0.5, 1, 1))])
    occ.synchronize()
    for tag, axis in ((FRONT, 1), (LEFT, 0)):
        wall = [s for _, s in model.getEntities(2) if abs(occ.getCenterOfMass(2, s)[axis]) < 1e-9]
        model.addPhysicalGroup(2, wall, tag)
    for _, volume in model.getEntities(3):
        model.addPhysicalGroup(3, [volume], LEFT_BOX if occ.getCenterOfMass(3, volume)[0] < 0.5 else RIGHT_BOX)


def _mesh(*holes: dict) -> Mesh3D:
    return Mesh3D(domain_type="custom", geometry_func=_two_boxes, mesh_size=0.5, holes=list(holes))


def test_a_mesh3d_cuts_every_hole_and_keeps_the_groups_no_hole_cuts():
    """A hole in each box, one of them through the wall x = 0. The volume is exact, since the holes are boxes: main cut
    the first box only, and meshed 0.992. FRONT is untouched and keeps both halves; LEFT is cut, so it is named and gone.

    A hole that would leave the domain as it is, and holes that would leave nothing, are refused.
    """
    pytest.importorskip("gmsh")
    pytest.importorskip("meshio")
    through_the_wall = {"type": "box", "bounds": (0.0, 0.2, 0.4, 0.6, 0.4, 0.6)}
    inside = {"type": "box", "bounds": (0.7, 0.9, 0.4, 0.6, 0.4, 0.6)}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        data = _mesh(through_the_wall, inside).generate_mesh()

    np.testing.assert_allclose(data.compute_element_volumes().sum(), 1.0 - 2 * 0.2**3, rtol=1e-12)
    on_front = (data.vertices[data.boundary_faces][:, :, 1] < 1e-12).all(axis=1)
    np.testing.assert_array_equal(data.boundary_tags, np.where(on_front, FRONT, 0))
    (warned,) = [str(w.message) for w in caught if "does not keep these surface groups" in str(w.message)]
    assert f"region_{LEFT}: of 1 surfaces, 1 cut" in warned
    assert f"region_{FRONT}:" not in warned
    in_left_box = data.vertices[data.elements].mean(axis=1)[:, 0] < 0.5
    np.testing.assert_array_equal(data.element_tags, np.where(in_left_box, LEFT_BOX, RIGHT_BOX))

    for hole, message in (
        ({"type": "box", "bounds": (-0.2, 0.0, 0.4, 0.6, 0.4, 0.6)}, r"holes\[1\] = .* removes nothing"),
        ({"type": "cone"}, r"holes\[1\] = .* is not a known hole"),
        (
            {"type": "cylinder", "center": (0.5, 0.5), "radius": 0.1, "axis": "w"},
            r"holes\[1\] = .* is not a known hole",
        ),
        ({"type": "box", "bounds": (-1, 2, -1, 2, -1, 2)}, "The holes remove the whole domain"),
    ):
        with pytest.raises(ValueError, match=message):
            _mesh(inside, hole).generate_mesh()
