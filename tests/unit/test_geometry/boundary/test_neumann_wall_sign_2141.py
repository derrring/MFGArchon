"""`FDMApplicator.enforce_values` and `InterpolationApplicator.enforce_values` write the value at a wall with which the
wall's condition holds, with n the outward normal at each wall. Checked on the written field and not through a solve, whose
slope at a wall also depends on what the interior does."""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions, neumann_bc
from mfgarchon.geometry.boundary.applicator_fdm import FDMApplicator
from mfgarchon.geometry.boundary.applicator_interpolation import InterpolationApplicator

_G = 0.7
_N = 11
_X = np.linspace(0.0, 1.0, _N)
_DX = float(_X[1] - _X[0])
_SPACING = np.array([_DX])

#: Two fields with different boundary slopes. A single field cannot separate "the applicator imposed
#: the requested derivative" from "the applicator left a field that happened to have it".
_FIELDS = {"quadratic": _X**2, "flat": np.zeros(_N)}

_APPLICATORS = {
    "FDMApplicator": lambda: FDMApplicator(dimension=1),
    "InterpolationApplicator": lambda: InterpolationApplicator(dimension=1),
}


def _enforced(applicator_name: str, field_name: str, g: float) -> np.ndarray:
    applicator = _APPLICATORS[applicator_name]()
    field = _FIELDS[field_name].copy()
    return np.asarray(applicator.enforce_values(field, neumann_bc(value=g, dimension=1), spacing=_SPACING))


@pytest.mark.parametrize("field_name", sorted(_FIELDS))
@pytest.mark.parametrize("applicator_name", sorted(_APPLICATORS))
def test_every_applicator_imposes_the_requested_derivative_at_both_walls(applicator_name, field_name):
    u = _enforced(applicator_name, field_name, _G)
    outward = [(u[0] - u[1]) / _DX, (u[-1] - u[-2]) / _DX]
    np.testing.assert_allclose(outward, _G, rtol=0, atol=1e-12)


def test_a_robin_wall_reads_its_own_coefficients_and_value():
    """u = 2 + y - 3 y^2, whose one-sided second-order difference is exact, so each wall's condition gives u back there, at
    the spacing of its own axis and with its value at the time given."""
    u = 2.0 + _X - 3.0 * _X**2
    walls = {"y_min": (1.5, 0.3, u[0], -1.0), "y_max": (0.4, 2.0, u[-1], 1.0 - 6.0)}  # alpha, beta, u, du/dn

    def condition(walls):
        segments = [
            BCSegment(
                name=face, bc_type=BCType.ROBIN, alpha=a, beta=b, value=lambda t, g=a * u + b * s: t * g, boundary=face
            )
            for face, (a, b, u, s) in walls.items()
        ]
        return BoundaryConditions(dimension=2, segments=segments, default_bc=BCType.NO_FLUX)

    given = np.tile(np.r_[7.0, u[1:-1], 7.0], (5, 1))
    applicator, spacing = InterpolationApplicator(dimension=2), np.array([0.5, _DX])
    written = applicator.enforce_values(given.copy(), condition(walls), spacing=spacing, time=1.0)
    np.testing.assert_allclose(written, np.tile(u, (5, 1)), rtol=0, atol=1e-12)
    with pytest.raises(TypeError, match="spacing"):
        applicator.enforce_values(given.copy(), condition(walls), time=1.0)
    undetermined = condition({"y_min": (-5.0, 0.1, 1.0, 0.0)})  # alpha h + 3 beta / 2 is 0 to rounding at h = 0.03
    with pytest.raises(ValueError, match="undetermined"):
        applicator.enforce_values(given.copy(), undetermined, spacing=np.array([0.5, 0.03]), time=1.0)


def test_each_axis_imposes_the_value_at_its_own_spacing():
    """Per axis, on an anisotropic grid: hx = 0.1, hy = 0.5. Handing every axis the first axis's spacing
    would impose du/dn = g * hx / hy on the y faces (0.14 for g = 0.7)."""
    hx, hy = 0.1, 0.5
    field = np.random.default_rng(0).standard_normal((11, 5))
    out = InterpolationApplicator(dimension=2).enforce_values(
        field.copy(), neumann_bc(value=_G, dimension=2), spacing=np.array([hx, hy])
    )
    interior_x, interior_y = slice(1, -1), slice(1, -1)
    faces = {
        "x_min": -(out[1, interior_y] - out[0, interior_y]) / hx,
        "x_max": (out[-1, interior_y] - out[-2, interior_y]) / hx,
        "y_min": -(out[interior_x, 1] - out[interior_x, 0]) / hy,
        "y_max": (out[interior_x, -1] - out[interior_x, -2]) / hy,
    }
    for face, dudn in faces.items():
        assert np.allclose(dudn, _G, atol=1e-12), f"{face}: du/dn = {dudn} for a requested {_G}"


@pytest.mark.parametrize("spelling", ["alias", "default"])
def test_a_no_flux_face_ignores_a_value_it_carries(spelling):
    """A NO_FLUX face imposes nothing from a value attached to it, however the face is reached: by an
    alias ("right") or as the uncovered faces' default. The applicator typed those faces with its own
    string match, which resolved neither and called them "neumann", while its value read resolved
    both; imposing the value (#2141) made a NO_FLUX value leak in as du/dn until both reads went
    through `get_bc_type_at_boundary`."""
    bounds = np.array([[0.0, 1.0], [0.0, 1.0]])

    def bc(value: float):
        if spelling == "alias":
            segments = [
                BCSegment(name="l", bc_type=BCType.NEUMANN, value=0.0, boundary="left"),
                BCSegment(name="r", bc_type=BCType.NO_FLUX, value=value, boundary="right"),
            ]
            return BoundaryConditions(segments=segments, dimension=2, domain_bounds=bounds, default_bc=BCType.NO_FLUX)
        segments = [BCSegment(name="l", bc_type=BCType.NEUMANN, value=0.0, boundary="x_min")]
        return BoundaryConditions(
            segments=segments, dimension=2, domain_bounds=bounds, default_bc=BCType.NO_FLUX, default_value=value
        )

    field = np.random.default_rng(1).standard_normal((9, 9))
    spacing = np.array([0.125, 0.125])
    zero = InterpolationApplicator(dimension=2).enforce_values(field.copy(), bc(0.0), spacing=spacing)
    carried = InterpolationApplicator(dimension=2).enforce_values(field.copy(), bc(_G), spacing=spacing)
    assert np.array_equal(zero, carried), (
        f"a NO_FLUX value reached the field: max|diff| = {np.abs(zero - carried).max():.3e}"
    )


def test_a_segment_on_part_of_the_boundary_is_refused_not_spread():
    """The applicator imposes one condition per face, and the shared face resolver gives a segment with no
    face string every face it is asked about. So a Dirichlet outlet patch over Neumann walls would have
    been imposed on the whole boundary (measured in #2466's review: 32 of 32 boundary nodes set to the
    outlet value). It is refused instead, by the face owner (#2512 row B1)."""
    outlet = BCSegment(
        name="outlet", bc_type=BCType.DIRICHLET, value=0.0, region={"x": (0.9, 1.0), "y": (0.4, 0.6)}, priority=1
    )
    walls = BCSegment(name="walls", bc_type=BCType.NEUMANN, value=0.0, priority=0)
    bc = BoundaryConditions(segments=[outlet, walls], dimension=2, domain_bounds=np.array([[0.0, 1.0], [0.0, 1.0]]))
    with pytest.raises(ValueError, match="covers part of the x_max face"):
        InterpolationApplicator(dimension=2).enforce_values(np.ones((9, 9)), bc, spacing=np.array([0.125, 0.125]))


def test_the_package_region_route_with_zero_flux_only_is_imposed_not_refused():
    """The refusal above must not reach a boundary that is zero flux everywhere. `mixed_bc_from_regions`
    sets `region_name` on every segment it builds, whole faces included, so refusing every such segment
    broke `problem.solve(scheme=SL_LINEAR)` on this route, which solves on main (#2466's third review).
    Neumann with g = 0 and NO_FLUX take one branch, so the field must equal plain no-flux's."""
    from mfgarchon.geometry import TensorProductGrid
    from mfgarchon.geometry.boundary import mixed_bc_from_regions, no_flux_bc

    grid = TensorProductGrid(
        bounds=[(0.0, 1.0), (0.0, 1.0)], Nx_points=[9, 9], boundary_conditions=no_flux_bc(dimension=2)
    )
    grid.mark_region("outlet", boundary="x_max")
    bc = mixed_bc_from_regions(
        grid,
        {
            "outlet": BCSegment(name="o", bc_type=BCType.NEUMANN, value=0.0),
            "default": BCSegment(name="d", bc_type=BCType.NO_FLUX),
        },
    )
    field = np.random.default_rng(2).standard_normal((9, 9))
    spacing = np.array([0.125, 0.125])
    region = InterpolationApplicator(dimension=2).enforce_values(field.copy(), bc, spacing=spacing)
    plain = InterpolationApplicator(dimension=2).enforce_values(field.copy(), no_flux_bc(dimension=2), spacing=spacing)
    assert np.array_equal(region, plain)
