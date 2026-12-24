"""The particle solver keeps its particles in the problem's implicit geometry, not only in an `implicit_domain=` (#2708).

`FPParticleSolver._obstacle_domain` is the one owner of the domain the particles must end in. Two channels declare it:
the problem's geometry, when it is an `ImplicitDomain`, and the `implicit_domain=` keyword. Before, only the keyword
was read: on `DifferenceDomain(box, disc)` as the geometry a solve recorded up to 335 of 500 particles inside the disc
(i2688/geomprobe/probe.py, at 0b5481fd), and on a disc geometry up to 499 of 500 outside it (#2708, the audit
session's probe). Both channels naming one object is accepted; two objects are refused, and the refusal's advice runs.
"""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers import FPParticleSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.geometry.implicit import (
    ComplementDomain,
    DifferenceDomain,
    Hyperrectangle,
    Hypersphere,
    ImplicitDomain,
    IntersectionDomain,
    UnionDomain,
)

_N = 500


def _box():
    return Hyperrectangle(np.array([[0.0, 1.0], [0.0, 1.0]]))


def _torus():
    return Hyperrectangle(np.array([[0.0, 1.0], [0.0, 1.0]]), periodic_dims=(0, 1))


class _ABoxAUserWrote(Hyperrectangle):
    pass


class _AStripAUserWrote(ImplicitDomain):
    """0 <= y <= 1 for every x, with the unit square given as its bounding box."""

    dimension = 2

    def signed_distance(self, x):
        return np.abs(np.asarray(x)[..., 1] - 0.5) - 0.5

    def get_bounding_box(self):
        return np.array([[0.0, 1.0], [0.0, 1.0]])


def _all_but_a_disc():
    rest = ComplementDomain(Hypersphere(center=[0.5, 0.9], radius=0.05))
    rest.set_bounding_box(np.array([[0.0, 1.0], [0.0, 1.0]]))
    return rest


def _box_less_a_periodic_box():
    rest = ComplementDomain(Hyperrectangle(np.array([[0.4, 0.6], [0.4, 0.6]]), periodic_dims=(0,)))
    rest.set_bounding_box(np.array([[0.0, 1.0], [0.0, 1.0]]))
    return IntersectionDomain([_box(), rest])


def _obstacle():
    return DifferenceDomain(_box(), Hypersphere(center=[0.5, 0.5], radius=0.2))


def _problem(geometry):
    model = Model(
        hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0)), volatility=0.05
    )
    conditions = Conditions(u_terminal=lambda x: 0.0, m_initial=lambda x: 1.0, T=0.5)
    return MFGProblem(model=model, domain=geometry, conditions=conditions, Nt=20)


def _solve(solver, start, target):
    """Callable drift toward ``target``; the recorded particles at every time, stacked."""
    solver.solve_fp_system(
        initial_particles=start,
        drift_field=lambda t, x, m: 3.0 * (np.asarray(target) - np.stack(x, axis=-1)),
        drift_needs_density=False,
        show_progress=False,
    )
    return np.concatenate([np.asarray(P, dtype=float).reshape(-1, 2) for P in solver.M_particles_trajectory])


def _solver(geometry, bc=None, **kwargs):
    return FPParticleSolver(
        _problem(geometry),
        num_particles=_N,
        seed=1,
        density_mode="query_only",
        boundary_conditions=no_flux_bc(2) if bc is None else bc,
        **kwargs,
    )


def _corner_start():
    return np.random.default_rng(1).uniform(0.0, 0.25, (_N, 2))


@pytest.mark.parametrize(
    "case",
    ["the geometry's obstacle", "the keyword on a grid", "both channels, one object", "neither channel"],
)
def test_each_channel_keeps_the_particles_in_its_domain(case):
    """The product of the two channels, each run through a solve toward the disc's centre: the particles stay in the
    domain the channels declare, and the placement acts where there is an obstacle to reach."""
    grid = TensorProductGrid(bounds=[(0.0, 1.0)] * 2, Nx_points=[21, 21], boundary_conditions=no_flux_bc(2))
    geometry_obstacle = _obstacle()
    if case == "the geometry's obstacle":
        solver, domain = _solver(geometry_obstacle), geometry_obstacle
    elif case == "the keyword on a grid":
        solver, domain = _solver(grid, implicit_domain=geometry_obstacle), geometry_obstacle
    elif case == "both channels, one object":
        solver, domain = _solver(geometry_obstacle, implicit_domain=geometry_obstacle), geometry_obstacle
    else:
        solver, domain = _solver(grid), None
    recorded = _solve(solver, _corner_start(), [0.5, 0.5])
    placed = sum(sum(step.values()) for step in solver.obstacle_placement_history)
    if domain is None:
        assert placed == 0
        assert (np.linalg.norm(recorded - 0.5, axis=1) < 0.2).any(), "no obstacle: the drift carries particles in"
        return
    assert domain.contains(recorded).all()
    assert placed > 0


@pytest.mark.parametrize(
    "case",
    ["one domain built twice", "an obstacle on the geometry", "an obstacle on the grid's box"],
)
def test_two_domain_objects_are_refused_and_each_route_of_the_advice_runs(case):
    """Two different objects would put the particles and the HJB on two domains. For one domain built twice the advice
    is to drop implicit_domain=. For a keyword that cuts a hole out of a disc geometry (#2721 review 1, B1: dropping it
    put every particle in the hole) it is the geometry minus that obstacle, built here as the advice spells it, not
    taken from the keyword: a keyword built on the grid's box, made the geometry, put 435 of 500 particles outside the
    disc (review 2). The ring start and the drift toward (1, 1) reach both the hole and the arc."""
    rng = np.random.default_rng(1)
    radius, angle = rng.uniform(0.30, 0.45, _N), rng.uniform(0.0, 2.0 * np.pi, _N)
    ring = np.c_[0.5 + radius * np.cos(angle), 0.5 + radius * np.sin(angle)]
    if case == "one domain built twice":
        geometry, keyword, remedy, start, target = _obstacle(), _obstacle(), None, _corner_start(), [0.5, 0.5]
    else:
        geometry = Hypersphere(center=[0.5, 0.5], radius=0.5)
        hole = Hypersphere(center=[0.5, 0.5], radius=0.15)
        keyword = DifferenceDomain(geometry if case == "an obstacle on the geometry" else _box(), hole)
        remedy, start, target = DifferenceDomain(geometry, hole), ring, [1.0, 1.0]
    route = (
        "drop implicit_domain="
        if remedy is None
        else r"make the geometry minus that obstacle the problem's geometry, DifferenceDomain\(geometry, obstacle\)"
    )
    with pytest.raises(
        ValueError, match=rf"implicit_domain= names a different object.*one coupled problem on two domains.*{route}"
    ):
        _solver(geometry, implicit_domain=keyword)
    domain = geometry if remedy is None else remedy
    recorded = _solve(_solver(domain), start, target)
    assert domain.contains(recorded).all()


def test_a_curved_outer_boundary_is_a_boundary_too():
    """A disc geometry with no obstacle: the drift heads for (1, 1), outside the disc. Only the keyword was read, so
    up to 499 of 500 particles were recorded outside the disc; the geometry's own boundary now keeps them in."""
    disc = Hypersphere(center=[0.5, 0.5], radius=0.5)
    radius = 0.1 * np.sqrt(np.random.default_rng(1).uniform(size=_N))
    angle = np.random.default_rng(2).uniform(0.0, 2.0 * np.pi, _N)
    start = np.c_[0.5 + radius * np.cos(angle), 0.5 + radius * np.sin(angle)]
    recorded = _solve(_solver(disc), start, [1.0, 1.0])
    assert disc.contains(recorded).all()


@pytest.mark.parametrize(
    "case",
    [
        "a box geometry",
        "a box geometry beside an obstacle keyword",
        "a keyword box on a periodic grid",
        "a keyword torus on a periodic grid",
        "a keyword torus on a grid with walls",
        "a keyword box beside an obstacle geometry",
        "a keyword box short of the grid",
    ],
)
def test_a_box_on_the_grid_reaches_no_placement(case):
    """A domain that is exactly a `Hyperrectangle` on the grid's box carries nothing the boundary condition does not
    place, so no domain reaches the placement (the periodic box geometry is the torus of
    `test_fp_particle_gradient_bc_1255`, which solves). Beside it, an obstacle keyword declares the domain. The keyword
    channel skips such a box too: on a periodic grid it solves, where it was refused, and beside an obstacle geometry
    the geometry declares the domain (#2721 review 1, B2). A box that is not the grid's still reaches the placement,
    and the box refusal names it (#2706)."""
    if case == "a box geometry":
        assert _solver(_box())._implicit_domain is None
        return
    if case == "a box geometry beside an obstacle keyword":
        obstacle = _obstacle()
        solver = _solver(_box(), implicit_domain=obstacle)
        assert solver._implicit_domain is obstacle
        recorded = _solve(solver, _corner_start(), [0.5, 0.5])
        assert obstacle.contains(recorded).all()
        return
    if case == "a keyword torus on a grid with walls":  # nothing would read its axes (#2911)
        grid = TensorProductGrid(bounds=[(0.0, 1.0)] * 2, Nx_points=[21, 21], boundary_conditions=no_flux_bc(2))
        with pytest.raises(ValueError, match=r"periodic in axes \[0, 1\], and the problem's geometry has walls there"):
            _solver(grid, implicit_domain=_torus())
        return
    if case in ("a keyword box on a periodic grid", "a keyword torus on a periodic grid"):
        grid = TensorProductGrid(bounds=[(0.0, 1.0)] * 2, Nx_points=[21, 21], periodic_dims=(0, 1))
        # Every axis wraps by the grid's declaration, so the solver has no BC of its own (#3125).
        solver = FPParticleSolver(
            _problem(grid),
            num_particles=_N,
            seed=1,
            density_mode="query_only",
            implicit_domain=_box() if "box" in case else _torus(),
        )
        assert solver._implicit_domain is None
        assert np.isfinite(_solve(solver, _corner_start(), [0.5, 0.5])).all()
        return
    if case == "a keyword box beside an obstacle geometry":
        obstacle = _obstacle()
        solver = _solver(obstacle, implicit_domain=_box())
        assert solver._implicit_domain is obstacle
        assert obstacle.contains(_solve(solver, _corner_start(), [0.5, 0.5])).all()
        return
    grid = TensorProductGrid(bounds=[(0.0, 1.0)] * 2, Nx_points=[21, 21], boundary_conditions=no_flux_bc(2))
    short = Hyperrectangle(np.array([[0.0, 0.8], [0.0, 1.0]]))
    with pytest.raises(ValueError, match=r"is not the grid's box"):
        _solve(_solver(grid, implicit_domain=short), _corner_start() * 0.5, [0.5, 0.5])


@pytest.mark.parametrize(
    "domain",
    [
        lambda: _ABoxAUserWrote(np.array([[0.0, 1.0], [0.0, 1.0]]), periodic_dims=(0,)),
        lambda: DifferenceDomain(_torus(), Hypersphere(center=[0.5, 0.5], radius=0.2)),
        lambda: IntersectionDomain([_torus(), Hypersphere(center=[0.5, 0.5], radius=5.0)]),
        lambda: UnionDomain([_torus(), Hypersphere(center=[0.5, 0.5], radius=0.2)]),
        lambda: _box_less_a_periodic_box(),
    ],
    ids=["a subclass", "a difference", "an intersection", "a union", "a complement"],
)
def test_a_domain_built_on_a_periodic_box_is_refused_before_a_particle_moves(domain):
    """Such a box contains every point along its periodic axis, so a particle that crosses it may meet no contact: without
    the refusal the drift toward (1.5, 0.5) records particles outside the grid, with no error, on the subclass, the
    intersection and the union (#2911)."""
    grid = TensorProductGrid(bounds=[(0.0, 1.0)] * 2, Nx_points=[21, 21], boundary_conditions=no_flux_bc(2))
    solver = _solver(grid, implicit_domain=domain())
    with pytest.raises(
        NotImplementedError, match=r"FPParticleSolver: the particles' domain, a .* holds a box periodic in axes"
    ):
        _solve(solver, _corner_start(), [1.5, 0.5])


@pytest.mark.parametrize("domain", [_AStripAUserWrote, _all_but_a_disc])
def test_a_particle_that_leaves_the_grids_box_is_an_error(domain):
    """A domain that contains points outside the bounding box it states has no face there to stop a particle, and
    declares no axis to refuse it by. It solves while no particle crosses, and is named when one does (#2911)."""
    grid = TensorProductGrid(bounds=[(0.0, 1.0)] * 2, Nx_points=[21, 21], boundary_conditions=no_flux_bc(2))
    start = np.column_stack([np.linspace(0.1, 0.4, _N), np.full(_N, 0.5)])
    recorded = _solve(_solver(grid, implicit_domain=domain()), start, [0.5, 0.5])
    assert np.all((recorded >= 0.0) & (recorded <= 1.0))
    with pytest.raises(RuntimeError, match=r"ended a step outside the box .* contains points outside its own"):
        _solve(_solver(grid, implicit_domain=domain()), start, [1.5, 0.5])
