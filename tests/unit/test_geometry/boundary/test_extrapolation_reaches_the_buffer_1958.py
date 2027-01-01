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
from mfgarchon.operators.stencils.finite_difference import laplacian_with_bc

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


@pytest.mark.parametrize(
    ("field", "bc_type", "laplacian"),
    [
        (lambda x: 0.5 * x**2, BCType.EXTRAPOLATION_QUADRATIC, 1.0),
        (lambda x: 2.0 * x + 1.0, BCType.EXTRAPOLATION_LINEAR, 0.0),
    ],
    ids=["a parabola", "a line"],
)
def test_the_laplacian_is_exact_where_the_extrapolation_is(field, bc_type, laplacian):
    x = np.linspace(0.0, 1.0, 11)
    lap = laplacian_with_bc(field(x), spacings=[x[1] - x[0]], bc=_by_face(bc_type))
    np.testing.assert_allclose(lap, laplacian, atol=1e-12)
