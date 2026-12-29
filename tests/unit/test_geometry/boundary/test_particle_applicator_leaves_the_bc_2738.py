"""The particle solver reads an exit that a grid marks, on the domain's own walls, and leaves the BC as it was (#2738)."""

from __future__ import annotations

import warnings

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers.fp_particle import FPParticleSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions
from mfgarchon.geometry.implicit import Hyperrectangle


def _grid_with_a_door(x_max, marked):
    door = BCSegment(name="door", bc_type=BCType.DIRICHLET, value=0.0, region_name="door", priority=1)
    grid = TensorProductGrid(
        bounds=[(0.0, x_max), (0.0, 1.0)],
        Nx_points=[13, 11],
        boundary_conditions=BoundaryConditions(segments=[door], dimension=2, default_bc=BCType.NO_FLUX),
    )
    grid.mark_region("door", predicate=marked)
    return grid


def _absorbed(problem) -> int:
    """How many of 500 particles, started level with the middle of the wall x = 1 and driven at it, leave."""
    solver = FPParticleSolver(problem, num_particles=500, seed=1, density_mode="query_only")
    solver.solve_fp_system(
        initial_particles=np.random.default_rng(1).uniform([0.6, 0.35], [0.9, 0.65], (500, 2)),
        drift_field=lambda t, x, m: np.broadcast_to([3.0, 0.0], (*np.shape(x[0]), 2)),
        drift_needs_density=False,
        show_progress=False,
    )
    return solver.total_absorbed


_HAMILTONIAN = SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0))


def test_a_door_the_grid_marks_on_a_wall_lets_the_particles_out():
    grid = _grid_with_a_door(1.0, lambda x: x[0] > 0.99)
    problem = MFGProblem(
        model=Model(hamiltonian=_HAMILTONIAN, volatility=0.05),
        domain=grid,
        conditions=Conditions(u_terminal=lambda x: 0.0, m_initial=lambda x: 1.0, T=0.5),
        Nt=20,
    )
    assert _absorbed(problem) == 500
    assert grid.get_boundary_conditions().domain_bounds is None, "the solve wrote its box into the caller's BC"


@pytest.mark.filterwarnings("ignore:Specifying boundary conditions via MFGComponents:DeprecationWarning")
def test_a_door_marked_off_the_domain_lets_no_particle_out():
    """The BC is bound to a grid on x in [0, 1.2], and the domain is the unit square. The door's part x > 1.05, level
    with the particles, is off the domain; its part on the wall x = 1 is a corner that none reaches. A particle past the
    wall is read where it crossed it, and not where it ended, in the door (#2767)."""
    marking = _grid_with_a_door(
        1.2, lambda x: ((x[0] > 1.05) & (x[1] > 0.3) & (x[1] < 0.7)) | ((x[0] > 0.95) & (x[1] > 0.9))
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The components= form", category=PendingDeprecationWarning)
        problem = MFGProblem(
            geometry=Hyperrectangle(np.array([[0.0, 1.0], [0.0, 1.0]])),
            components=MFGComponents(
                hamiltonian=_HAMILTONIAN,
                m_initial=lambda x: 1.0,
                u_terminal=lambda x: 0.0,
                boundary_conditions=marking.get_boundary_conditions(),
            ),
            T=0.5,
            Nt=20,
            volatility=0.05,
        )
    assert _absorbed(problem) == 0
