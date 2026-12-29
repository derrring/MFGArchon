"""The particles stay in the domain the problem's geometry or ``implicit_domain=`` declares, one of the two (#2708)."""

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
)

_N = 500
_SQUARE = np.array([[0.0, 1.0], [0.0, 1.0]])
_TORUS = Hyperrectangle(_SQUARE, periodic_dims=(0, 1))
_GRID = TensorProductGrid(bounds=[(0.0, 1.0)] * 2, Nx_points=[21, 21], boundary_conditions=no_flux_bc(2))
_DISC = Hypersphere(center=[0.5, 0.5], radius=0.5)


def _box():
    return Hyperrectangle(_SQUARE)


def _less_a_hole():
    return DifferenceDomain(_box(), Hypersphere(center=[0.5, 0.5], radius=0.2))


_HOLED = _less_a_hole()


def _solver(geometry, implicit_domain=None):
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0)), volatility=0.05),
        domain=geometry,
        conditions=Conditions(u_terminal=lambda x: 0.0, m_initial=lambda x: 1.0, T=0.5),
        Nt=20,
    )
    return FPParticleSolver(
        problem,
        num_particles=_N,
        seed=1,
        density_mode="query_only",
        boundary_conditions=no_flux_bc(2),
        implicit_domain=implicit_domain,
    )


def _recorded(solver, target, start=((0.2, 0.35), (0.3, 0.4))):
    """Every recorded position, for particles that start in a box and drift toward ``target``."""
    solver.solve_fp_system(
        initial_particles=np.random.default_rng(1).uniform(*start, (_N, 2)),
        drift_field=lambda t, x, m: 3.0 * (np.asarray(target) - np.stack(x, axis=-1)),
        drift_needs_density=False,
        show_progress=False,
    )
    return np.concatenate([np.asarray(p, dtype=float).reshape(-1, 2) for p in solver.M_particles_trajectory])


@pytest.mark.parametrize(
    ("geometry", "keyword", "domain", "target"),
    [
        (_HOLED, None, _HOLED, (0.5, 0.5)),
        (_DISC, None, _DISC, (1.0, 1.0)),
        (_GRID, _HOLED, _HOLED, (0.5, 0.5)),
        (_box(), _HOLED, _HOLED, (0.5, 0.5)),
        (_HOLED, _box(), _HOLED, (0.5, 0.5)),
    ],
    ids=["the geometry", "a disc", "the keyword on a grid", "the keyword on a box", "the geometry, a box keyword"],
)
def test_the_particles_stay_in_the_declared_domain(geometry, keyword, domain, target):
    """The drift heads out of the domain, into its hole or past its arc. A keyword or a geometry that is the plain box
    declares nothing beside the other."""
    solver = _solver(geometry, keyword)
    assert domain.contains(_recorded(solver, target)).all()
    assert sum(step["reflections"] for step in solver.obstacle_placement_history) > 0


_OFF_AXIS = ComplementDomain(Hyperrectangle(np.array([[0.4, 0.6], [0.4, 0.6]]), periodic_dims=(0,)))
_OFF_AXIS.set_bounding_box(_SQUARE)


@pytest.mark.parametrize(
    ("geometry", "keyword", "error", "named"),
    [
        (_HOLED, _less_a_hole(), ValueError, "different object"),
        (_GRID, _TORUS, ValueError, "periodic in axes"),
        (_GRID, DifferenceDomain(_TORUS, _DISC), NotImplementedError, "periodic in axes"),
        (_GRID, IntersectionDomain([_box(), _OFF_AXIS]), NotImplementedError, "periodic in axes"),
    ],
    ids=[
        "two domains",
        "a torus on a grid with walls",
        "a difference from a torus",
        "a periodic box inside an operand",
    ],
)
def test_a_domain_the_solve_would_not_read_is_refused(geometry, keyword, error, named):
    """Two objects would put the particles and the HJB on two domains, and a particle wraps on the axes that the grid
    declares, not on those of a box in its domain (#2911)."""
    with pytest.raises(error, match=named):
        _recorded(_solver(geometry, keyword), (1.5, 0.5))


class _AStripAUserWrote(ImplicitDomain):
    """0 <= y <= 1 for every x, with the unit square given as its bounding box."""

    dimension = 2

    def signed_distance(self, x):
        return np.abs(np.asarray(x)[..., 1] - 0.5) - 0.5

    def get_bounding_box(self):
        return _SQUARE


def test_a_particle_that_leaves_the_grids_box_is_an_error():
    """The strip has no surface at x = 1 to stop a particle, and the grid has no node past it (#2911)."""
    with pytest.raises(RuntimeError, match="_AStripAUserWrote"):
        _recorded(_solver(_GRID, _AStripAUserWrote()), (1.5, 0.5))
