"""The ghost values of each boundary type, for a condition stated face by face and for a uniform one: the padding
dispatches on the type twice, once for each (#1958)."""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon.geometry.boundary import (
    BCSegment,
    BCType,
    BoundaryConditions,
    pad_array_with_ghosts,
    uniform_bc,
)
from mfgarchon.geometry.boundary.applicator_fdm import GhostBuffer
from mfgarchon.geometry.boundary.calculators import (
    BoundedTopology,
    LinearExtrapolationCalculator,
    QuadraticExtrapolationCalculator,
)

# No two of these are related by a reflection about a wall, so that no two formulas give one ghost
_U = np.array([2.5, 3.1, 4.0, 5.2, 6.6])
_DX = 0.25
_MIRROR, _ODD = (_U[1], _U[-2]), (-_U[1], -_U[-2])

#: The ghost beside each wall, for a value of 0 where the type has one. The wall is a node (#1935, #1968).
_GHOSTS = {
    BCType.EXTRAPOLATION_LINEAR: (2 * _U[0] - _U[1], 2 * _U[-1] - _U[-2]),
    BCType.EXTRAPOLATION_QUADRATIC: (3 * _U[0] - 3 * _U[1] + _U[2], 3 * _U[-1] - 3 * _U[-2] + _U[-3]),
    BCType.NEUMANN: _MIRROR,
    BCType.NO_FLUX: _MIRROR,
    BCType.REFLECTING: _MIRROR,
    BCType.DIRICHLET: _ODD,
    BCType.ROBIN: _ODD,  # with beta = 0
}


def _by_face(bc_type: BCType) -> BoundaryConditions:
    return BoundaryConditions(
        segments=[
            BCSegment(name="l", bc_type=bc_type, value=0.0, beta=0.0, boundary="x_min"),
            BCSegment(name="r", bc_type=bc_type, value=0.0, beta=0.0, boundary="x_max"),
        ],
        dimension=1,
        default_bc=bc_type,
        default_value=0.0,
        domain_bounds=np.array([[0.0, 1.0]]),
    )


def _uniform(bc_type: BCType) -> BoundaryConditions:
    bc = uniform_bc(bc_type=bc_type.value, dimension=1, beta=0.0)
    bc.domain_bounds = np.array([[0.0, 1.0]])
    return bc


@pytest.mark.parametrize("build", [_by_face, _uniform])
@pytest.mark.parametrize("bc_type", list(_GHOSTS), ids=lambda t: t.name)
def test_each_type_has_its_own_ghost(build, bc_type):
    padded = pad_array_with_ghosts(_U, build(bc_type), spacing=_DX)
    np.testing.assert_allclose(padded[[0, -1]], _GHOSTS[bc_type], rtol=1e-12)


@pytest.mark.parametrize(
    ("u", "bc", "error", "named"),
    [
        (_U, _by_face(BCType.FLUX), NotImplementedError, r"BCType\.FLUX"),
        (_U, _uniform(BCType.FLUX), NotImplementedError, r"BCType\.FLUX"),
        (_U[:2], _by_face(BCType.EXTRAPOLATION_QUADRATIC), ValueError, "interior cells"),
    ],
    ids=["a flux, by face", "a flux, uniform", "a quadratic on two cells"],
)
def test_a_ghost_that_cannot_be_formed_is_refused(u, bc, error, named):
    """J.n = q needs the drift, which a padding does not know (#2581). Quadratic extrapolation reads three cells."""
    with pytest.raises(error, match=named):
        pad_array_with_ghosts(u, bc, spacing=_DX)


@pytest.mark.parametrize("bc_type", [BCType.EXTRAPOLATION_LINEAR, BCType.EXTRAPOLATION_QUADRATIC], ids=lambda t: t.name)
@pytest.mark.parametrize("ghosts", ["by face", "uniform", "GhostBuffer"])
def test_every_ghost_layer_continues_the_line_or_the_parabola(ghosts, bc_type):
    """The ghosts of a polynomial of the extrapolation's degree are its own values beyond the wall, layer by layer, on
    each axis (#1966)."""
    h, k, depth = 0.25, 0.5, 3
    bend = 1.0 if bc_type == BCType.EXTRAPOLATION_QUADRATIC else 0.0

    def field(i, j):
        return 1.0 + 2.0 * h * i - 3.0 * k * j + bend * ((h * i) ** 2 - 0.5 * (k * j) ** 2)

    nodes = np.meshgrid(np.arange(6), np.arange(5), indexing="ij")
    beyond = np.meshgrid(np.arange(-depth, 6 + depth), np.arange(-depth, 5 + depth), indexing="ij")
    if ghosts == "GhostBuffer":
        calculator = QuadraticExtrapolationCalculator() if bend else LinearExtrapolationCalculator()
        buffer = GhostBuffer(BoundedTopology(2, (6, 5)), calculator, dx=(h, k), ghost_depth=depth)
        buffer.interior[:] = field(*nodes)
        buffer.update()
        padded = buffer.padded
    else:
        faces = ("x_min", "x_max", "y_min", "y_max") if ghosts == "by face" else (None,)
        bc = BoundaryConditions(
            segments=[BCSegment(name=str(face), bc_type=bc_type, value=0.0, boundary=face) for face in faces],
            dimension=2,
            default_bc=bc_type,
            domain_bounds=np.array([[0.0, 5 * h], [0.0, 4 * k]]),
        )
        padded = pad_array_with_ghosts(field(*nodes), bc, ghost_depth=depth, spacing=(h, k))
    np.testing.assert_allclose(padded, field(*beyond), atol=1e-12)
