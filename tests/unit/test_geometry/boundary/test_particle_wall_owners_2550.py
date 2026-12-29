"""What becomes of a particle whose step ends at or past the walls of a box (CONVENTIONS.md § *Particles at a wall*).

Each axis acts alone: past the max face by d it folds to hi - d at a reflecting wall and wraps to lo + d on a periodic
axis, whatever the number of spans. An absorbed particle is removed and never moved. `ParticleApplicator`,
`MeshfreeApplicator`, the solver's 1-D device path and the geometries' ``wrap_coordinates`` all follow it (#2550).
"""

from __future__ import annotations

from fractions import Fraction

import pytest

import numpy as np

from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions, MeshfreeApplicator, no_flux_bc
from mfgarchon.geometry.boundary.applicator_particle import ParticleApplicator
from mfgarchon.geometry.boundary.corner import absorb_at_walls, reflect_positions
from mfgarchon.geometry.boundary.periodic import wrap_positions
from mfgarchon.geometry.implicit import Hyperrectangle, Hypersphere
from mfgarchon.utils.particle_utils import apply_boundary_conditions_gpu

D, NF = BCType.DIRICHLET, BCType.NO_FLUX
_CHANNEL = {"y_min": (NF, 0), "y_max": (NF, 0)}


def _apply(faces: dict[str, tuple[BCType, int]], periodic: tuple[int, ...], ends):
    """`ParticleApplicator` on the unit box: one segment per face, with its type and priority."""
    ends = np.array(ends, dtype=float)
    d = ends.shape[1]
    bc = BoundaryConditions(
        dimension=d,
        segments=[
            BCSegment(name=face, bc_type=kind, boundary=face, priority=priority)
            for face, (kind, priority) in faces.items()
        ],
    )
    bounds = [(0.0, 1.0)] * d
    grid = TensorProductGrid(bounds=bounds, Nx_points=[5] * d, boundary_conditions=bc, periodic_dims=periodic)
    return ParticleApplicator().apply(ends, bc, bounds, geometry=grid)


@pytest.mark.parametrize(
    ("faces", "periodic", "end", "expected"),
    [
        (_CHANNEL, (0,), (1.05, 1.03), (0.05, 0.97)),
        (_CHANNEL, (0,), (2.35, -0.03), (0.35, 0.03)),
        ({"x_min": (NF, 0), "x_max": (D, 0)}, (1,), (1.04, 1.02), None),
        (
            {"x_min": (NF, 0), "x_max": (NF, 1), "y_min": (NF, 0), "y_max": (D, 0)},
            (2,),
            (1.02, 1.03, 1.04),
            (0.98, 0.97, 0.04),
        ),
    ],
    ids=["a wall", "a wrap of two spans beside a wall", "an exit", "a 3-D vertex, a wall that outranks an exit"],
)
def test_at_a_corner_with_a_periodic_axis_each_axis_acts_alone(faces, periodic, end, expected):
    """The corner's own condition (priority, then DIRICHLET before a natural one) decides only whether it absorbs."""
    remaining, absorbed, exits = _apply(faces, periodic, [end])
    assert absorbed.tolist() == [expected is None]
    if expected is None:
        np.testing.assert_array_equal(exits, [end])
    else:
        np.testing.assert_allclose(remaining, [expected], rtol=0, atol=1e-12)


def test_an_absorbed_particle_leaves_from_where_its_step_ended():
    """Rows: inside, on the wall, within the band, just outside it, past two walls, and on a wall that does not
    absorb."""
    band = 1e-10
    rows = np.array([(0.5, 0.5), (1.0, 0.5), (1.0 - 0.5 * band, 0.5), (1.0 - 2.0 * band, 0.5), (1.2, -0.3), (0.0, 0.5)])
    absorbs = np.array([True, True, True, True, True, False])
    leave, exits = absorb_at_walls(rows, [(0.0, 1.0), (0.0, 1.0)], band, absorbs)
    assert leave.tolist() == [False, True, True, False, True, False]
    np.testing.assert_array_equal(exits, rows[[1, 2, 4]])


def test_a_particle_with_no_position_is_refused():
    """A NaN has no fold, no wrap and no exit: kept, it stays in the trajectory; dropped, it counts as absorbed."""
    rows = np.array([[0.5, 0.5], [np.nan, 0.5]])
    with pytest.raises(ValueError, match="row 1"):
        _apply(_CHANNEL, (0,), rows)
    with pytest.raises(ValueError, match="row 1"):
        MeshfreeApplicator(Hyperrectangle(np.array([[0.0, 1.0]] * 2))).apply_particle_bc(rows, "absorbing")


@pytest.mark.parametrize(
    ("geometry", "rows", "kept"),
    [
        (
            Hyperrectangle(np.array([[0.0, 1.0]] * 2)),
            [(0.5, 0.5), (1.0, 0.5), (1.0 - 5e-9, 0.5), (1.0 - 2e-8, 0.5), (1.3, 0.5)],
            [(0.5, 0.5), (1.0 - 2e-8, 0.5)],
        ),
        (
            Hypersphere(center=np.array([0.5, 0.5]), radius=0.5),
            [(0.5, 0.5), (1.0, 0.5), (1.0, 0.8)],
            [(0.5, 0.5)],
        ),
    ],
    ids=["box", "disc"],
)
def test_the_meshfree_absorbing_wall_removes_what_is_on_it_or_past_the_box(geometry, rows, kept):
    np.testing.assert_array_equal(MeshfreeApplicator(geometry).apply_particle_bc(np.array(rows), "absorbing"), kept)


# On [0, 1] x [0, 2], so an axis read with the other's bounds shows. Every value is a binary fraction, so exact.
_BOX = np.array([[0.0, 1.0], [0.0, 2.0]])
_ENDS = np.array([[0.25, 0.5], [1.0, 2.0], [0.0, 0.0], [1.25, 0.5], [-0.25, 2.5], [3.25, -4.5]])
_FOLDED = np.array([[0.25, 0.5], [1.0, 2.0], [0.0, 0.0], [0.75, 0.5], [0.25, 1.5], [0.75, 0.5]])
_WRAPPED = np.array([[0.25, 0.5], [0.0, 0.0], [0.0, 0.0], [0.25, 0.5], [0.75, 0.5], [0.25, 1.5]])


def test_the_meshfree_walls_fold_and_a_torus_wraps():
    folded = MeshfreeApplicator(Hyperrectangle(_BOX)).apply_particle_bc(_ENDS, "reflecting")
    np.testing.assert_array_equal(folded, _FOLDED)
    torus = MeshfreeApplicator(Hyperrectangle(_BOX, periodic_dims=(0, 1)))
    np.testing.assert_array_equal(torus.apply_particles(_ENDS, BoundaryConditions(dimension=2)), _WRAPPED)


@pytest.mark.parametrize("kind", ["box", "grid"])
def test_wrap_coordinates_wraps_the_periodic_axes_alone(kind):
    if kind == "box":
        geometry = Hyperrectangle(_BOX, periodic_dims=(0,))
    else:
        geometry = TensorProductGrid(
            bounds=[(0.0, 1.0), (0.0, 2.0)],
            Nx_points=[5, 5],
            boundary_conditions=no_flux_bc(dimension=2),
            periodic_dims=(0,),
        )
    want = np.column_stack([_WRAPPED[:, 0], _ENDS[:, 1]])
    np.testing.assert_array_equal(geometry.wrap_coordinates(_ENDS), want)
    np.testing.assert_array_equal(geometry.wrap_coordinates(_ENDS[3]), want[3])


def _just_below(value, dtype, count=1):
    """The ``count`` values just below ``value`` as ``dtype`` holds it."""
    out = [dtype(value)]
    for _ in range(count):
        out.append(np.nextafter(out[-1], dtype(-np.inf)))
    return np.array(out[1:], dtype=dtype)


def _has_mps() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.backends.mps.is_available())


_MPS = pytest.mark.skipif(not _has_mps(), reason="needs an Apple GPU")
_F32 = np.float32
_SPANS_AWAY = np.array([2.1, 2.0, 2.3, 2.3 + 1e-12, 2.0 - 1e-12, 2.45, 1.85, 2.0 + 2.6 * 0.3, 2.0 - 3.4 * 0.3])


def _on_device(ends, lo, hi, kind, device):
    """The solver's 1-D device path, in the dtype of ``ends``."""
    pytest.importorskip("torch")
    from mfgarchon.backends.torch_backend import TorchBackend

    backend = TorchBackend(device=device, precision=ends.dtype.name)
    return np.asarray(backend.to_numpy(apply_boundary_conditions_gpu(backend.from_numpy(ends), lo, hi, kind, backend)))


@pytest.mark.parametrize(
    ("reader", "kind", "lo", "hi", "ends"),
    [
        ("owner", "no_flux", 2.0, 2.3, _SPANS_AWAY),
        ("owner", "periodic", 2.0, 2.3, _SPANS_AWAY),
        ("cpu", "no_flux", 2.0, 2.3, _SPANS_AWAY),
        ("cpu", "periodic", 2.0, 2.3, _SPANS_AWAY),
        ("owner", "no_flux", -0.3, 0.1, np.array([0.1])),
        ("owner", "periodic", -0.9, 0.2, _just_below(-0.9, np.float64)),
        ("owner", "periodic", 0.0, 1.0, _just_below(0.0, _F32)),
        ("cpu", "no_flux", 0.1, 1.1, _just_below(0.1, _F32, 40)),
        ("cpu", "periodic", 0.1, 1.1, _just_below(0.1, _F32, 40)),
        pytest.param("mps", "no_flux", 0.0, 0.7, np.array([-7.0], _F32), marks=_MPS),
        pytest.param("mps", "periodic", 0.0, 0.7, np.array([-3.5], _F32), marks=_MPS),
    ],
)
def test_the_fold_and_the_wrap_land_on_the_box(reader, kind, lo, hi, ends):
    """The fold in [lo, hi] and the wrap in [lo, hi), as the result's dtype holds them, at the rule's value in rational
    arithmetic to within rounding. From the fifth row on, plain arithmetic rounds the result off the box, where the
    next step reads it as past a wall (#2830)."""
    if reader == "owner":
        got = (reflect_positions if kind == "no_flux" else wrap_positions)(ends[:, None], [(lo, hi)])[:, 0]
    else:
        got = _on_device(ends, lo, hi, kind, reader)
    dtype = ends.dtype.type
    assert got.dtype.type is dtype
    assert np.all(got >= dtype(lo))
    assert np.all(got <= dtype(hi) if kind == "no_flux" else got < dtype(hi))
    start, span = Fraction(lo), Fraction(hi) - Fraction(lo)
    for x, g in zip(ends, got, strict=True):
        past = Fraction(float(x)) - start
        if kind == "no_flux":
            r = past % (2 * span)
            off = abs(float(Fraction(float(g)) - start - min(r, 2 * span - r)))
        else:
            off = abs(float(Fraction(float(g)) - start - past % span))
            off = min(off, float(span) - off)  # lo and hi are one point
        assert off <= 4 * np.finfo(dtype).eps * (abs(float(x) - lo) + abs(lo) + 2 * (hi - lo)), (x, g)


@pytest.mark.parametrize(
    ("ends", "kind", "named"),
    [([0.2, 1.4], "dirichlet", "dirichlet"), ([0.2, np.nan], "no_flux", "row 1 of the particle positions")],
)
def test_the_device_path_refuses_what_it_cannot_place(ends, kind, named):
    """It returns positions, so it cannot remove a particle at an absorbing wall, nor place a NaN."""
    with pytest.raises(ValueError, match=named):
        _on_device(np.array(ends), 0.0, 1.0, kind, "cpu")
