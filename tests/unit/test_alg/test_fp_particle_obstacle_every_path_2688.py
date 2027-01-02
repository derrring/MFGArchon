"""Every forward-step path of `FPParticleSolver` keeps its particles in the domain, from the sampled start on (#2688).

Three CPU paths step particles: from U in 1-D, from U in n-D, and by a given drift. What a solve cannot keep
in the domain, mass or particles given inside an obstacle and an obstacle's box that is not the grid's, it refuses.
"""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers import FPParticleSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions, no_flux_bc
from mfgarchon.geometry.implicit import DifferenceDomain, Hyperrectangle
from mfgarchon.utils.numerical.particle import sample_from_density

_NT, _N = 15, 600


def _less(box, obstacle):
    return DifferenceDomain(Hyperrectangle(np.array(box)), Hyperrectangle(np.array(obstacle)))


#: 2-D: the obstacle meets the wall x = 1, so a wall reflection can end in it. 1-D: an interval cut from the middle.
_DOMAIN = {
    1: _less([[0.0, 1.0]], [[0.4, 0.6]]),
    2: _less([[0.0, 1.0], [0.0, 1.0]], [[0.9, 1.05], [0.2, 0.8]]),
}
_NODES = {1: 101, 2: 21}
_CENTRE = {1: [0.3], 2: [0.93, 0.88]}


def _solver(d, bc=None, **kw):
    grid = TensorProductGrid(
        bounds=[(0.0, 1.0)] * d, Nx_points=[_NODES[d]] * d, boundary_conditions=bc or no_flux_bc(dimension=d)
    )
    problem = MFGProblem(
        model=Model(
            hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0)),
            volatility={1: 0.05, 2: 0.1}[d],
        ),
        domain=grid,
        conditions=Conditions(u_terminal=lambda x: 0.0, m_initial=lambda x: 1.0, T=0.3),
        Nt=_NT,
    )
    return FPParticleSolver(problem, num_particles=_N, seed=2688, **kw)


def _bump(d, centre):
    """A Gaussian bump on the grid's nodes, 0 at the nodes inside the obstacle unless its centre is there."""
    axes = np.meshgrid(*[np.linspace(0.0, 1.0, _NODES[d])] * d, indexing="ij")
    points = np.stack(axes, axis=-1).reshape(-1, d)
    m = np.exp(-np.sum((points - centre) ** 2, axis=1) / 0.002)
    if _DOMAIN[d].contains(np.atleast_2d(centre))[0]:
        m = m * _DOMAIN[d].contains(points)
    return m.reshape(axes[0].shape)


def _drift(path):
    """Toward the obstacle and, in 2-D, along the wall it meets: +2 in 1-D, (1, -0.6) in 2-D."""
    if path == "callable":
        return {
            "drift_field": lambda t, x, m: np.broadcast_to([1.0, -0.6], (*np.shape(x[0]), 2)),
            "drift_needs_density": False,
        }
    if path == "1-D grid":
        return {"potential_field": np.tile(-2.0 * np.linspace(0.0, 1.0, _NODES[1]), (_NT + 1, 1))}
    x, y = np.meshgrid(*[np.linspace(0.0, 1.0, _NODES[2])] * 2, indexing="ij")
    return {"potential_field": np.broadcast_to(0.6 * y - x, (_NT + 1, *x.shape)).copy()}


@pytest.mark.parametrize(
    ("path", "obstacle"), [("1-D grid", True), ("2-D grid", True), ("callable", True), ("2-D grid", False)]
)
def test_no_step_path_records_a_particle_outside_the_domain(path, obstacle):
    """At every time, t = 0 included, where a boundary node's jitter could leave the domain."""
    d = 1 if path == "1-D grid" else 2
    solver = _solver(d, implicit_domain=_DOMAIN[d] if obstacle else None)
    start = _bump(d, _CENTRE[d]) if obstacle else np.ones([_NODES[d]] * d)
    solver.solve_fp_system(M_initial=start, show_progress=False, **_drift(path))
    domain = _DOMAIN[d] if obstacle else Hyperrectangle(np.array([[0.0, 1.0]] * d))
    for particles in solver.M_particles_trajectory:
        assert np.all(domain.contains(np.asarray(particles, dtype=float).reshape(-1, d)))
    if obstacle:
        assert sum(h["reflections"] for h in solver.obstacle_placement_history) > 0


def test_each_particle_ends_by_its_own_path_beside_an_absorbed_one():
    """In one step particle 0 leaves at the exit x = 1 above the obstacle, at (1, 0.9 + 0.05 * 0.15 / 0.35), and
    particle 1 is reflected in the obstacle's bottom face y = 0.2, from (0.98, 0.3) to (0.98, 0.1). Read from particle
    0's start its path would meet the left face x = 0.9 and end at (0.82, 0.3)."""
    exit_ = BCSegment(name="exit", bc_type=BCType.DIRICHLET, value=0.0, boundary="x_max")
    bc = BoundaryConditions(segments=[exit_], dimension=2, default_bc=BCType.NO_FLUX)
    solver = _solver(2, bc, implicit_domain=_DOMAIN[2])
    recorded, absorbed, _ = solver._finish_step(
        np.array([[1.2, 0.95], [0.98, 0.3]]), np.array([[0.85, 0.9], [0.95, 0.15]]), [(0.0, 1.0)] * 2, True
    )
    assert absorbed.tolist() == [True, False]
    np.testing.assert_allclose(recorded, [[0.98, 0.1]], rtol=0, atol=1e-12)
    np.testing.assert_allclose(solver.exit_positions_history[-1], [[1.0, 0.9 + 0.05 * 0.15 / 0.35]], rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("obstacle", "upper"), [([[0.32, 0.6]], 0.32), ([[0.28, 0.6]], 0.28)], ids=["node outside", "node inside"]
)
def test_a_cell_cut_by_an_obstacle_keeps_its_mass_in_its_navigable_part(obstacle, upper):
    """The node 0.3 owns the cell [0.25, 0.35], and all the mass: every sample lies in the cell short of the obstacle,
    and they spread over that part."""
    density = np.zeros(11)
    density[3] = 1.0
    domain = _less([[0.0, 1.0]], obstacle)
    x = sample_from_density(density, [np.linspace(0.0, 1.0, 11)], 2000, seed=0, navigable=domain.contains)[:, 0]
    assert np.all((x >= 0.25) & (x < upper)), (x.min(), x.max())
    assert np.ptp(x) > 0.9 * (upper - 0.25)


def _inside_the_obstacle():
    start = np.full((_N, 2), 0.7)
    start[:3] = [0.95, 0.5]
    return start


_REFUSED = {
    "particles inside the obstacle": (
        2,
        _DOMAIN[2],
        {"initial_particles": _inside_the_obstacle()},
        "initial_particles",
    ),
    "particles outside the box": (2, None, {"initial_particles": np.full((_N, 2), 1.01)}, "initial_particles"),
    "1-D mass inside the obstacle": (1, _DOMAIN[1], {"M_initial": _bump(1, [0.5])}, "no navigable point"),
    "2-D mass inside the obstacle": (2, _DOMAIN[2], {"M_initial": _bump(2, [0.97, 0.5])}, "no navigable point"),
    "a domain short of the grid's box": (
        2,
        _less([[0.0, 0.8], [0.0, 1.0]], [[0.3, 0.4], [0.3, 0.4]]),
        {"initial_particles": np.full((_N, 2), 0.7)},
        "grid's box",
    ),
    "a domain past the grid's box": (
        2,
        _less([[-0.5, 1.5], [-0.5, 1.5]], [[0.9, 1.05], [0.2, 0.8]]),
        {"initial_particles": np.full((_N, 2), 0.7)},
        "grid's box",
    ),
}


@pytest.mark.parametrize("case", _REFUSED)
def test_what_cannot_be_kept_in_the_domain_is_refused(case):
    """Moving the mass or the particles in would change the caller's measure."""
    d, domain, start, named = _REFUSED[case]
    path = "1-D grid" if d == 1 else "callable" if "initial_particles" in start else "2-D grid"
    with pytest.raises(ValueError, match=named):
        _solver(d, implicit_domain=domain).solve_fp_system(show_progress=False, **start, **_drift(path))
