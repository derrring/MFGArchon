"""`preserve_indices=True` keeps particle j in row j, NaN once absorbed, on every CPU particle path (#1119, #2490)."""

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers.fp_particle import FPParticleSolver
from mfgarchon.alg.numerical.fp_solvers.particle_result import FPParticleResult
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions

_N, _NT = 400, 20


def _solve(path, preserve_indices):
    """No noise, and a drift of 1.47 toward the exit x_max. The density and the trajectory."""
    d = 1 if path == "1-D grid" else 2
    bc = BoundaryConditions(
        segments=[BCSegment(name="exit", bc_type=BCType.DIRICHLET, value=0.0, boundary="x_max")],
        dimension=d,
        default_bc=BCType.NO_FLUX,
    )
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0)), volatility=0.0),
        domain=TensorProductGrid([(0.0, 1.0)] * d, Nx_points=[21] * d, boundary_conditions=bc),
        conditions=Conditions(u_terminal=lambda x: 0.0, m_initial=lambda x: 1.0, T=0.5),
        Nt=_NT,
    )
    x = np.meshgrid(*[np.linspace(0.0, 1.0, 21)] * d, indexing="ij")
    drift = (
        {"drift_field": lambda t, x, m: np.broadcast_to([1.47, 0.0], (*np.shape(x[0]), 2))}
        if path == "callable"
        else {"potential_field": np.broadcast_to(-1.47 * x[0], (_NT + 1, *x[0].shape)).copy()}
    )
    solver = FPParticleSolver(problem, num_particles=_N, seed=11, preserve_indices=preserve_indices)
    M = solver.solve_fp_system(np.exp(-20 * sum((a - 0.6) ** 2 for a in x)), show_progress=False, **drift)
    return np.asarray(M.M_grid if isinstance(M, FPParticleResult) else M), solver.M_particles_trajectory


@pytest.mark.parametrize("path", ["1-D grid", "2-D grid", "callable"])
def test_each_row_follows_its_own_particle_until_it_is_absorbed(path):
    """Row j is x_j + 1.47 t while that is short of the exit, and NaN from there on; the density is the one the solve
    returns without the flag."""
    M, trajectory = _solve(path, preserve_indices=True)
    rows = np.stack([np.asarray(s, dtype=float).reshape(_N, -1)[:, 0] for s in trajectory])
    expected = rows[0] + 1.47 * 0.5 / _NT * np.arange(len(rows))[:, None]
    expected[(expected >= 1.0) & (np.arange(len(rows))[:, None] > 0)] = np.nan  # a start on the exit has not left yet
    assert 0 < np.count_nonzero(np.isnan(expected[-1])) < _N
    np.testing.assert_allclose(rows, expected, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(M, _solve(path, preserve_indices=False)[0])
