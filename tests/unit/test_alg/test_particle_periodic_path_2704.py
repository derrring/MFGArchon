"""The particle solver reads a step on a domain with a periodic axis by its path, not by where it ended (#2704, #2803).

On a box a specular reflection flips one axis's velocity and a wrap keeps it, so each axis's motion along a straight step
is independent of the others'. A step that crosses at most one face per axis therefore ends, per axis, at its raw
coordinate, folded where it crossed a wall and wrapped where it crossed a periodic face; and it is absorbed where the
first exit it crosses comes before the end. A crossing of two faces at one time, a tie, follows CONVENTIONS.md
§ *Particles at a wall*: the corner order decides only whether the particle is absorbed, and otherwise each face acts on
its own axis. Every step below goes through `FPParticleSolver._finish_step`.
"""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers.fp_particle import FPParticleSolver
from mfgarchon.alg.numerical.fp_solvers.fp_particle_bc import MAX_WRAPS
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions
from mfgarchon.geometry.implicit import DifferenceDomain, Hyperrectangle, Hypersphere

D, NF = BCType.DIRICHLET, BCType.NO_FLUX


def _bc(d: int, **faces) -> BoundaryConditions:
    """NO_FLUX everywhere but on the faces named, each an exit or, given a priority, a wall that outranks it."""
    segments = [
        BCSegment(name=face, bc_type=D, value=0.0, boundary=face)
        if kind == "exit"
        else BCSegment(name=face, bc_type=NF, boundary=face, priority=kind)
        for face, kind in faces.items()
    ]
    return BoundaryConditions(dimension=d, segments=segments, default_bc=NF)


def _solver(d: int, periodic: tuple[int, ...], bc: BoundaryConditions | None = None, domain=None) -> FPParticleSolver:
    """The solver on the unit box whose grid declares the ``periodic`` axes (#3125); ``bc`` governs the other faces."""
    if bc is None and len(periodic) < d:
        bc = _bc(d)
    grid = TensorProductGrid(
        bounds=[(0.0, 1.0)] * d, Nx_points=[11] * d, boundary_conditions=bc, periodic_dims=periodic
    )
    model = Model(hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(lambda_=1.0)), volatility=0.2)
    conditions = Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=0.1)
    problem = MFGProblem(model=model, domain=grid, conditions=conditions, Nt=2)
    return FPParticleSolver(problem, num_particles=10, seed=0, implicit_domain=domain)


def _finish(solver: FPParticleSolver, start, raw):
    """Where one step ends, or None where it is absorbed."""
    kept, _, absorbed = solver._finish_step(
        np.array([raw], dtype=float),
        np.array([start], dtype=float),
        [(0.0, 1.0)] * len(raw),
        solver._needs_segment_aware_bc(),
    )
    return None if absorbed else kept[0]


def _box_less(bounds):
    return DifferenceDomain(Hyperrectangle(np.array([[0.0, 1.0]] * len(bounds))), Hyperrectangle(np.array(bounds)))


_IN_THE_MIDDLE = _box_less([[0.4, 0.6], [0.4, 0.6]])
#: 3-D: y_max is an exit, and z_max a wall whose priority outranks it.
_OUTRANKED = {"y_max": "exit", "z_max": 1}

#: name: (periodic axes, the faces that are not plain walls, the obstacle's domain, start, raw end, end or None)
_STEPS = {
    # One face per axis, each at its own time or both at once.
    "x wraps, then the wall y_max": ((0,), {}, None, [0.99, 0.98], [1.03, 1.02], [0.03, 0.98]),
    "the wall x_min, then y wraps": ((1,), {}, None, [0.01, 0.02], [-0.03, -0.02], [0.03, 0.98]),
    "x and the wall y_max at once": ((0,), {}, None, [0.98, 0.98], [1.02, 1.02], [0.02, 0.98]),
    "x wraps, then the exit y_max": ((0,), {"y_max": "exit"}, None, [0.99, 0.98], [1.03, 1.02], None),
    "the exit x_min, then y would wrap": ((1,), {"x_min": "exit"}, None, [0.01, 0.02], [-0.03, -0.02], None),
    "x and the exit y_max at once": ((0,), {"y_max": "exit"}, None, [0.98, 0.98], [1.02, 1.02], None),
    "both axes wrap": ((0, 1), {}, None, [0.99, 0.02], [1.03, -0.02], [0.03, 0.98]),
    "3-D: the wall y_max, then the exit z_max": (
        (0,),
        {"z_max": "exit"},
        None,
        [0.5, 0.99, 0.98],
        [0.5, 1.03, 1.02],
        None,
    ),
    "3-D: x and two walls at once": ((0,), {}, None, [0.98] * 3, [1.02] * 3, [0.02, 0.98, 0.98]),
    "3-D: x, a wall and an exit at once": ((0,), {"z_max": "exit"}, None, [0.98] * 3, [1.02] * 3, None),
    # A step that starts at a corner acts only by the face it leaves through.
    "from the corner (0, 0) through x_min": ((0,), {}, None, [0.0, 0.0], [-0.01, 0.02], [0.99, 0.02]),
    "from the corner (1, 1) through the wall": ((0,), {}, None, [1.0, 1.0], [0.98, 1.01], [0.98, 0.99]),
    "from the corner (1, 1) of a torus": ((0, 1), {}, None, [1.0, 1.0], [0.98, 1.01], [0.98, 0.01]),
    "from a corner on an exit": ((0,), {"y_min": "exit"}, None, [0.0, 0.0], [-0.01, 0.02], None),
    "6e-4 short of the corner's exit": ((0,), {"y_max": "exit"}, None, [0.99, 0.999], [1.01, 0.9998], [0.01, 0.9998]),
    "3-D: towards an exit it never reaches": (
        (0,),
        _OUTRANKED,
        None,
        [1e-13, 1.0 - 1e-13, 1.0 - 1e-13],
        [-0.5, 1.0 - 5e-14, 0.9],
        [0.5, 1.0 - 5e-14, 0.9],
    ),
    "3-D: an exit reached after the wrap": (
        (0,),
        _OUTRANKED,
        None,
        [1e-13, 1.0 - 1e-13, 1.0 - 1e-13],
        [-0.5, 1.0 + 1e-13, 0.9],
        None,
    ),
    # Obstacles.
    "an obstacle met after the wrap": (
        (0,),
        {},
        _box_less([[0.1, 0.3], [0.4, 0.6]]),
        [0.95, 0.5],
        [1.15, 0.5],
        [0.05, 0.5],
    ),
    "an obstacle in a torus": ((0, 1), {}, _IN_THE_MIDDLE, [0.3, 0.5], [0.45, 0.5], [0.35, 0.5]),
    "1-D: an obstacle in a circle": ((0,), {}, _box_less([[0.4, 0.6]]), [0.3], [0.45], [0.35]),
}


@pytest.mark.parametrize("name", _STEPS)
def test_a_step_ends_where_its_path_takes_it(name):
    periodic, faces, domain, start, raw, expected = _STEPS[name]
    d = len(start)
    bc = _bc(d, **faces) if faces else None
    end = _finish(_solver(d, periodic, bc, domain), start, raw)
    if expected is None:
        assert end is None, f"{name}: kept at {end}"
    else:
        assert end is not None, f"{name}: absorbed"
        np.testing.assert_allclose(end, expected, rtol=0, atol=1e-12)


def test_a_long_step_wraps_every_period_and_one_past_max_wraps_is_refused():
    """A wrap is not a reflection, so the loop's cap on reflections does not reach it: ``MAX_WRAPS`` periods end where
    the raw end wraps to. One more is refused, since a step of about 1e17 periods would never end."""
    torus = _solver(2, (0, 1))
    np.testing.assert_allclose(_finish(torus, [0.5, 0.5], [0.8 + MAX_WRAPS, 0.5]), [0.8, 0.5], atol=1e-9)
    with pytest.raises(ValueError, match="#2704"):
        _finish(torus, [0.5, 0.5], [1.8 + MAX_WRAPS, 0.5])


@pytest.mark.parametrize(
    "domain",
    [
        _box_less([[0.8, 1.0], [0.4, 0.6]]),
        _box_less([[-0.1, 0.2], [0.4, 0.6]]),
        DifferenceDomain(Hyperrectangle(np.array([[0.0, 1.0]] * 3)), Hypersphere(center=[1.0, 0.5, 0.5], radius=0.2)),
    ],
    ids=["flush with x_max", "past x_min", "3-D"],
)
def test_an_obstacle_on_a_periodic_face_is_refused(domain):
    """A wrapped step would go on from an image that the obstacle may hold. In 3-D the touch is not detected, so any
    obstacle under a periodic axis is refused (#2807)."""
    d = domain.dimension
    solver = _solver(d, (0,), domain=domain)
    with pytest.raises(NotImplementedError, match="periodic"):
        solver.solve_fp_system(
            initial_particles=np.random.default_rng(0).uniform(0.25, 0.35, (10, d)),
            drift_field=lambda t, x, m: np.zeros((*np.shape(x[0]), d)),
            drift_needs_density=False,
            show_progress=False,
        )
