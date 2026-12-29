"""`ParticleApplicator` takes the condition at a corner from the BC's own corner rule, and not from the first face it finds
the particle on (#2512)."""

from __future__ import annotations

import itertools

import pytest

import numpy as np

from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions
from mfgarchon.geometry.boundary.applicator_particle import ParticleApplicator

BOX = [(0.0, 1.0), (0.0, 1.0)]


def _absorbed(bc: BoundaryConditions, points, geometry=None) -> list[bool]:
    return ParticleApplicator().apply(np.array(points, dtype=float), bc, BOX, geometry=geometry)[1].tolist()


@pytest.mark.parametrize("periodic_axis", [0, 1], ids=["periodic_x", "periodic_y"])
def test_a_particle_past_a_corner_of_an_exit_is_absorbed(periodic_axis):
    """One axis is periodic, and both faces of the other are exits. The four corners, each past both faces, and past
    one face while on the other to within rounding."""
    exits = "yx"[periodic_axis]
    bc = BoundaryConditions(
        dimension=2,
        segments=[
            BCSegment(name=side, bc_type=BCType.DIRICHLET, value=0.0, boundary=f"{exits}_{side}")
            for side in ("min", "max")
        ],
        domain_bounds=np.array(BOX),
    )
    grid = TensorProductGrid(bounds=BOX, Nx_points=[11, 11], boundary_conditions=bc, periodic_dims=(periodic_axis,))
    corners = np.array(list(itertools.product((0.0, 1.0), repeat=2)))
    outward = 2.0 * corners - 1.0
    for past in ((0.05, 0.03), (0.05, -5e-11), (-5e-11, 0.05)):
        assert _absorbed(bc, corners + outward * past, grid) == [True] * 4, past


@pytest.mark.parametrize("strategy", ["average", "mollify"])
def test_a_blending_corner_strategy_refuses_a_corner_whose_faces_differ(strategy):
    """It says nothing on which condition a particle takes there. Where the two faces agree there is nothing to choose."""

    def bc(*segments):
        return BoundaryConditions(
            dimension=2,
            segments=list(segments),
            default_bc=BCType.NO_FLUX,
            corner_strategy=strategy,
            domain_bounds=np.array(BOX),
        )

    exit_ = BCSegment(name="exit", bc_type=BCType.DIRICHLET, value=0.0, boundary="x_max")
    with pytest.raises(ValueError, match="x_max, y_max"):
        _absorbed(bc(exit_), [(1.05, 1.03)])
    assert _absorbed(bc(), [(1.05, 1.03)]) == [False]


def test_an_exit_on_part_of_a_face_holds_its_ends():
    """The exit is x_max for y in [0.4, 0.6], read to the BC's own tolerance of 1e-8: a particle 5e-9 past an end is in
    it, and one 2e-8 past is not."""
    bc = BoundaryConditions(
        dimension=2,
        segments=[
            BCSegment(name="exit", bc_type=BCType.DIRICHLET, value=0.0, boundary="x_max", region={"y": (0.4, 0.6)})
        ],
        default_bc=BCType.NO_FLUX,
        domain_bounds=np.array(BOX),
    )
    ys = (0.5, 0.6 + 5e-9, 0.4 - 5e-9, 0.6 + 2e-8, 0.4 - 2e-8)
    assert _absorbed(bc, [(1.05, y) for y in ys]) == [True, True, True, False, False]
