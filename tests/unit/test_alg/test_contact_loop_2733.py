"""The particle FP ends every step at its first contacts with the particles' boundary (`reflect_at_first_contacts`), and
refuses what that loop cannot read (#2733).

A step is reflected specularly at each contact, in path order, in the normal of the surface it meets; on a face of the
box the boundary condition decides, and any other surface reflects. The landings below are closed forms, computed by
hand from the step and the surfaces.
"""

from __future__ import annotations

import pytest

import numpy as np
from scipy.stats import norm

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers import FPParticleSolver
from mfgarchon.alg.numerical.fp_solvers.fp_particle_bc import reflect_at_first_contacts
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions, dirichlet_bc, no_flux_bc
from mfgarchon.geometry.implicit import DifferenceDomain, Hyperrectangle, Hypersphere, UnionDomain

D, NF = BCType.DIRICHLET, BCType.NO_FLUX


def _box(*bounds):
    return Hyperrectangle(np.array(bounds, dtype=float))


def _cube(d):
    return _box(*[[0.0, 1.0]] * d)


def _without(*obstacles):
    """The unit box, in the obstacles' dimension, less the obstacles."""
    removed = obstacles[0] if len(obstacles) == 1 else UnionDomain(list(obstacles))
    return DifferenceDomain(_cube(obstacles[0].dimension), removed)


def _solver(domain=None, *, d=2, n=11, sigma=0.05, T=0.5, nt=20, particles=50, geometry=None, bc=None, **kw):
    grid = TensorProductGrid(bounds=[(0.0, 1.0)] * d, Nx_points=[n] * d, boundary_conditions=no_flux_bc(dimension=d))
    problem = MFGProblem(
        model=Model(SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0)), volatility=sigma),
        domain=geometry or grid,
        conditions=Conditions(u_terminal=lambda x: 0.0, m_initial=lambda x: 1.0, T=T),
        Nt=nt,
    )
    if domain is not None:
        kw["implicit_domain"] = domain
    if bc is not None:
        kw["boundary_conditions"] = bc
    return FPParticleSolver(problem, num_particles=particles, seed=1, **kw)


def _step(domain, starts, ends):
    d = np.shape(starts)[1]
    return reflect_at_first_contacts(
        np.asarray(starts, dtype=float),
        np.asarray(ends, dtype=float),
        domain,
        np.array([[0.0, 1.0]] * d),
        no_flux_bc(dimension=d),
    )


def _run(solver, start, velocity):
    solver.solve_fp_system(
        initial_particles=start,
        drift_field=lambda t, x, m: np.broadcast_to(velocity, (*np.shape(x[0]), start.shape[1])),
        drift_needs_density=False,
        show_progress=False,
    )
    return [np.asarray(p, dtype=float).reshape(-1, start.shape[1]) for p in solver.M_particles_trajectory]


def test_a_flat_reflecting_wall_gives_the_method_of_images_law():
    """One step from x0 by N(0, s^2) at the wall x = 0 lands at |x0 + xi|, whose law is
    F(x) = Phi((x - x0) / s) - Phi((-x - x0) / s) (Kerr et al. 2008, eq. 3.9): the Kolmogorov-Smirnov distance of the
    landings from it is within the 1% point 1.63 / sqrt(N)."""
    x0, s, n = 0.05, 0.1, 200000
    ends = x0 + np.random.default_rng(7).normal(0.0, s, (n, 1))
    landed = np.sort(_step(_cube(1), np.full((n, 1), x0), ends).positions[:, 0])
    law = norm.cdf((landed - x0) / s) - norm.cdf((-landed - x0) / s)
    assert max(np.max(np.arange(1, n + 1) / n - law), np.max(law - np.arange(n) / n)) < 1.63 / np.sqrt(n)


def test_a_reflecting_obstacle_keeps_the_gibbs_density():
    """dX = -a e_x dt + sigma dW on the unit square less a disc, reflecting everywhere, keeps rho = c exp(-2 a x /
    sigma^2). Started from rho, the x-marginal at T is rho's, exp(-2 a x / sigma^2) times the domain's width at x, in
    each of 10 bins within 4 binomial standard deviations."""
    a, sigma, n = 0.5, 0.5, 10000
    k = 2.0 * a / sigma**2
    domain = _without(Hypersphere(center=[0.5, 0.5], radius=0.2))
    xs = np.linspace(0.0, 1.0, 20001)
    density = np.exp(-k * xs) * (1.0 - 2.0 * np.sqrt(np.clip(0.04 - (xs - 0.5) ** 2, 0.0, None)))
    cdf = np.concatenate([[0.0], np.cumsum((density[1:] + density[:-1]) / 2.0 * np.diff(xs))])
    edges = np.linspace(0.0, 1.0, 11)
    expected = np.diff(np.interp(edges, xs, cdf / cdf[-1]))
    rng = np.random.default_rng(101)
    drawn = rng.uniform(0.0, 1.0, (8 * n, 2))
    start = drawn[(rng.uniform(0.0, 1.0, 8 * n) < np.exp(-k * drawn[:, 0])) & domain.contains(drawn)][:n]
    solver = _solver(domain, sigma=sigma, T=2.0, nt=200, particles=n, density_mode="query_only")
    final = _run(solver, start, np.array([-a, 0.0]))[-1]
    got = np.histogram(final[:, 0], bins=edges)[0] / n
    z = (got - expected) * np.sqrt(n / (expected * (1.0 - expected)))
    assert np.all(np.abs(z) < 4.0), np.round(z, 1)


@pytest.mark.parametrize(
    ("obstacle", "lo", "hi"),
    [(_box([0.15, 0.25]), [0.02], [0.1]), (_box([0.5, 0.501], [-0.1, 1.1]), [0.05, 0.05], [0.4, 0.95])],
    ids=["1-D", "2-D, thinner than a step"],
)
def test_no_step_crosses_an_obstacle(obstacle, lo, hi):
    """Particles drifted at speed 3 against an obstacle that spans the box are never recorded on its far side."""
    d = len(lo)
    start = np.random.default_rng(1).uniform(lo, hi, (500, d))
    solver = _solver(_without(obstacle), d=d, particles=500, density_mode="query_only")
    far = obstacle.bounds[0, 1]
    assert max(int(np.sum(p[:, 0] > far)) for p in _run(solver, start, 3.0 * np.eye(d)[0])) == 0
    assert sum(h["contacts"] for h in solver.obstacle_placement_history) > 0


_DISC = Hypersphere(center=[0.5, 0.5], radius=0.15)
_RING = DifferenceDomain(Hypersphere([0.5, 0.5], 0.3), Hypersphere([0.5, 0.5], 0.1))
_PAST_THE_BOX = _box([0.9, 1.05], [0.2, 0.8])
_LEFT_ROOM, _RIGHT_ROOM = _box([0.0, 0.5], [0.0, 1.0]), _box([0.3, 1.0], [0.0, 1.0])
_DIAGONAL = np.sqrt(0.5)


def _off_the_outer_circle(a, b, r=0.3):
    """The end of the step a -> b reflected where it first meets the circle of radius r about (0.5, 0.5)."""
    a, b, c = np.array(a), np.array(b), np.array([0.5, 0.5])
    d, f = b - a, a - c
    p = a + float(np.min(np.roots([d @ d, 2 * f @ d, f @ f - r**2]))) * d
    normal = (p - c) / r
    return b - 2.0 * ((b - p) @ normal) * normal


_ACROSS_THE_RING = _off_the_outer_circle((0.9, 0.5), (0.5005, 0.53))

#: name: (domain, start, raw end, landing)
_LANDINGS = {
    "a disc, back on the side it entered": (
        _without(_DISC),
        [0.5 + 0.16 * _DIAGONAL] * 2,
        [0.5 + 0.14 * _DIAGONAL] * 2,
        [0.5 + 0.16 * _DIAGONAL] * 2,
    ),
    "a ring's outer circle, then the wall x = 1": (
        _without(_RING),
        [0.9, 0.5],
        [0.5005, 0.53],
        [2.0 - _ACROSS_THE_RING[0], _ACROSS_THE_RING[1]],
    ),
    "1-D: a ring, then the wall x = 0": (
        _without(DifferenceDomain(_box([0.2, 0.8]), _box([0.4, 0.6]))),
        [0.1],
        [0.5],
        [0.1],
    ),
    "the face crossed, not the nearest one, of an obstacle past the box": (
        _without(_PAST_THE_BOX),
        [0.95, 0.15],
        [0.98, 0.3],
        [0.98, 0.1],
    ),
    "the obstacle's own normal, 3.5e-7 from the wall it meets, then the top wall": (
        _without(_PAST_THE_BOX),
        [1.0 - 3.5e-7, 0.8 + 1e-10],
        [1.0 - 3.5e-7, 0.56],
        [1.0 - 3.5e-7, 0.96],
    ),
    "a slab 0.003 thick before another obstacle": (
        _without(_box([0.85, 0.853], [0.3, 0.7]), _PAST_THE_BOX),
        [0.80, 0.5],
        [0.98, 0.5],
        [0.72, 0.5],
    ),
    "a convex corner cut": (_without(_box([0.5, 1.0], [0.5, 1.0])), [0.4, 0.4], [0.6, 0.55], [0.6, 0.45]),
    "both faces of a concave corner": (
        _without(_box([0.8, 1.05], [0.2, 0.45]), _box([0.9, 1.05], [0.45, 0.9])),
        [0.85, 0.6],
        [0.97, 0.33],
        [0.83, 0.57],
    ),
    "the wall, the obstacle, the wall again and the top, in path order": (
        _without(_box([0.70, 0.95], [0.93, 1.02])),
        [0.55, 0.57],
        [1.15, 1.01],
        [0.95, 0.99],
    ),
    "the wall, then a face the reflected leg meets and the chord does not": (
        _without(_PAST_THE_BOX, _box([0.984, 0.99], [0.81, 0.82])),
        [0.985, 0.95],
        [1.015, 0.7],
        [0.985, 0.9],
    ),
    "two rooms that overlap, one floor": (
        UnionDomain([_LEFT_ROOM, _RIGHT_ROOM]),
        [0.3, 0.01],
        [0.6, -0.01],
        [0.6, 0.01],
    ),
    "the same two rooms in the other order": (
        UnionDomain([_RIGHT_ROOM, _LEFT_ROOM]),
        [0.3, 0.01],
        [0.6, -0.01],
        [0.6, 0.01],
    ),
    "1-D: the first of two obstacles that touch at a point": (
        _without(Hypersphere(center=[0.307], radius=0.007), Hypersphere(center=[0.321], radius=0.007)),
        [0.278],
        [0.364],
        [0.236],
    ),
    "along the corridor of width 0 beside a flush obstacle": (
        _without(_box([0.8, 1.0], [0.4, 0.6])),
        [1.0, 0.5],
        [0.95, 0.53],
        [1.0, 0.53],
    ),
    "along the crack of width 0 between two obstacles": (
        _without(_box([0.25, 0.5], [0.25, 0.75]), _box([0.5, 0.75], [0.25, 0.75])),
        [0.5, 0.5],
        [0.5625, 0.53125],
        [0.5, 0.53125],
    ),
}


@pytest.mark.parametrize("name", _LANDINGS)
def test_a_step_lands_where_its_reflections_take_it(name):
    domain, start, end, landing = _LANDINGS[name]
    np.testing.assert_allclose(_step(domain, [start], [end]).positions, [landing], rtol=0, atol=1e-12)


def test_a_shared_wall_one_ulp_apart_is_crossed_and_a_crack_of_two_ulps_is_not():
    """Two rooms whose shared wall is written 0.3 and 0.1 + 0.2, adjacent doubles, leave no point between them: every
    step across, at any angle, lands at its raw end. Rooms two doubles apart leave one double outside both: every step
    meets it and stays in its room."""
    rng = np.random.default_rng(1)
    phi = np.arctan(np.tan(rng.uniform(-np.pi / 2, np.pi / 2, 6000)).clip(-1000.0, 1000.0))
    step = 0.05 * np.c_[np.cos(phi), np.sin(phi)]
    a = np.c_[0.3 - rng.uniform(0.0, 1.0, 6000) * step[:, 0], rng.uniform(0.3, 0.7, 6000)]
    b = a + step
    across = (a[:, 0] < 0.3) & (b[:, 0] > 0.3 + 1e-9)
    a, b = a[across], b[across]

    def rooms(east):
        return UnionDomain([_box([0.0, 0.3], [0.0, 1.0]), _box([east, 1.0], [0.0, 1.0])])

    assert np.nextafter(0.3, 1.0) == 0.1 + 0.2
    np.testing.assert_array_equal(_step(rooms(0.1 + 0.2), a, b).positions, b)
    assert np.all(_step(rooms(np.nextafter(0.1 + 0.2, 1.0)), a, b).positions[:, 0] <= 0.3)


def test_a_step_reflected_more_often_than_the_cap_returns_to_its_start():
    """In the channel 0.49 <= y <= 0.51 a step rising 0.5 needs 25 reflections, past the cap of 20, and returns to its
    start. One rising 0.38 needs 19: its end is 0.39 = 9 * 0.04 + 0.03 above the floor, 0.04 two widths of the channel,
    and folds to 0.01 above it."""
    channel = _without(_box([0.0, 1.0], [0.0, 0.49]), _box([0.0, 1.0], [0.51, 1.0]))
    stepped = _step(channel, [(0.1, 0.5), (0.1, 0.5)], [(0.2, 1.0), (0.2, 0.88)])
    np.testing.assert_allclose(stepped.positions, [[0.1, 0.5], [0.2, 0.50]], rtol=0, atol=1e-12)
    assert stepped.counts["fallbacks"] == 1


def _exit(**placement):
    return BCSegment(name="exit", bc_type=D, value=0.0, **placement)


def test_an_exit_on_part_of_a_wall_absorbs_what_crosses_the_wall_there():
    """The exit is 0.42 <= y <= 0.48 on x = 1. The first step crosses x = 1 at y = 0.45 and ends past the strip, at
    y = 0.6; the second crosses at y = 0.39 and ends level with it, at y = 0.45."""
    bc = BoundaryConditions(segments=[_exit(boundary="x_max", region={"y": (0.42, 0.48)})], dimension=2, default_bc=NF)
    recorded, absorbed, _ = _solver(bc=bc)._finish_step(
        np.array([[1.1, 0.6], [1.1, 0.45]]), np.array([[0.9, 0.3], [0.9, 0.33]]), [(0.0, 1.0)] * 2, True
    )
    assert absorbed.tolist() == [True, False]
    np.testing.assert_allclose(recorded, [[0.9, 0.45]], rtol=0, atol=1e-12)


_OFF_THE_BOX = {
    "a region of a disc's arc": (None, _exit(sdf_region=lambda x: 0.75 - x[0])),
    "the arc by its normal": (None, _exit(normal_direction=np.array([1.0, 0.0]), normal_tolerance=0.5)),
    "every wall beside an obstacle": (_without(_DISC), _exit(boundary="all")),
    "a region over an obstacle": (_without(_DISC), _exit(region={"x": (0.4, 1.0)})),
    "dirichlet_bc beside an obstacle": (_without(_DISC), None),
}


@pytest.mark.parametrize("name", _OFF_THE_BOX)
def test_an_exit_that_reaches_a_surface_off_the_box_is_refused(name):
    """The loop reflects on every surface that is not a face of the box, so an exit placed there would absorb nothing,
    or absorb on the obstacle, and return a density either way (#2789)."""
    obstacle, segment = _OFF_THE_BOX[name]
    disc = Hypersphere(center=[0.5, 0.5], radius=0.4)
    if segment is None:
        bc = dirichlet_bc(dimension=2, value=0.0)
    elif obstacle is None:
        bounds = np.array([[0.0, 1.0]] * 2)
        bc = BoundaryConditions(
            segments=[segment], dimension=2, domain_bounds=bounds, default_bc=NF, domain_sdf=disc.signed_distance
        )
    else:
        bc = BoundaryConditions(segments=[segment], dimension=2, default_bc=NF)
    with pytest.raises(ValueError, match="#2789"):
        _solver(obstacle, geometry=disc if obstacle is None else None, bc=bc)


@pytest.mark.parametrize(
    ("d", "obstacle", "region"),
    [
        (1, _box([0.8, 1.0]), {}),
        (2, _box([0.8, 1.0], [0.4, 0.6]), {"region": {"y": (0.4, 0.6)}}),
        (3, _box([0.8, 1.0], [0.4, 0.6], [0.4, 0.6]), {"region": {"y": (0.4, 0.6), "z": (0.4, 0.6)}}),
    ],
    ids=["1-D", "2-D", "3-D"],
)
def test_an_exit_no_particle_can_reach_is_refused(d, obstacle, region):
    """An exit on the part of x_max that a flush obstacle covers would absorb nothing."""
    bc = BoundaryConditions(
        segments=[_exit(boundary="right" if d == 1 else "x_max", **region)], dimension=d, default_bc=NF
    )
    with pytest.raises(ValueError, match="'exit' on"):
        _solver(_without(obstacle), d=d, bc=bc)


def test_a_step_with_no_direction_along_a_corridor_is_refused():
    """In 1-D a corridor of width 0 is an isolated point of the domain, and a particle there has nowhere to step."""
    with pytest.raises(ValueError, match="#2733"):
        _step(_without(_box([0.8, 1.0])), [[1.0]], [[0.98]])
