"""The particle solver's drift from a value function, and the initial densities it refuses."""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers.fp_particle import FPParticleSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.utils.non_finite_read import NonFiniteReadError


def _solver(n):
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0)), volatility=0.2),
        domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[n], boundary_conditions=no_flux_bc(dimension=1)),
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=0.2),
        Nt=5,
    )
    return FPParticleSolver(problem, num_particles=200)


def test_the_drift_at_a_wall_is_the_value_functions_own_slope():
    """grad U = 2x for U = x^2 at every node, the wall nodes included: the wall's stencil is second order and reads
    neither the opposite wall nor the ghost of a zero-slope condition (#2470)."""
    x = np.linspace(0.0, 1.0, 51)
    np.testing.assert_allclose(_solver(51)._compute_gradient_nd(x**2)[0], 2 * x, rtol=0, atol=1e-10)


@pytest.mark.filterwarnings("ignore:initial density mass")
def test_a_particle_on_the_last_node_takes_the_drift_there():
    """With no noise and U = x / 2 every particle moves by -dt / 2. The nodes of [0.2, 0.9] end at 0.9 while 0.2 + 0.7
    is less, and a particle past the last node of the drift's grid would not move (#2756)."""
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0)), volatility=0.0),
        domain=TensorProductGrid(bounds=[(0.2, 0.9)], Nx_points=[15], boundary_conditions=no_flux_bc(dimension=1)),
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=0.2),
        Nt=4,
    )
    solver = FPParticleSolver(problem, num_particles=3000, seed=7)
    x = np.asarray(problem.geometry.get_spatial_grid(), dtype=float).ravel()
    solver.solve_fp_system(np.ones(15), np.tile(x / 2, (5, 1)), show_progress=False)
    first, second = (np.asarray(solver.M_particles_trajectory[k], dtype=float).ravel() for k in (0, 1))
    assert np.any(first == x[-1])
    away = first > 0.2 + 0.05 / 2
    np.testing.assert_allclose(second[away] - first[away], -0.05 / 2, rtol=0, atol=1e-12)


@pytest.mark.parametrize("reader", ["drift_field", "volatility"])
@pytest.mark.parametrize("start", ["a density", "particles"])
@pytest.mark.parametrize("mode", ["grid_only", "query_only"])
def test_a_coefficient_that_reads_m_is_handed_the_density(mode, start, reader):
    """Without a drift, between reflecting walls, the density is ``1 + 0.9 exp(-(pi sigma)^2 t / 2) cos(pi x)``."""
    problem, n, sigma = _solver(41).problem, 4000, 1.0
    x, off = np.linspace(0.0, 1.0, 41), {}  # the last read of each step: the reads before it try it at repeated points

    def density(t, x):
        return 1 + 0.9 * np.exp(-((np.pi * sigma) ** 2) * t / 2) * np.cos(np.pi * x)

    def reads_m(t, x, m):
        if np.size(m) == n:
            off[t] = np.mean(np.abs(m - density(t, x[0])))
        return (sigma if reader == "volatility" else 0.0) + 0.0 * x[0]

    given = {"drift_field": lambda t, x: 0.0 * x[0], "volatility": sigma, reader: reads_m}
    given |= {"volatility_kind": "field"} if reader == "volatility" else {}
    if start == "a density":
        given["M_initial"] = density(0.0, x)
    else:
        given["initial_particles"] = np.interp((np.arange(n) + 0.5) / n, x + 0.9 * np.sin(np.pi * x) / np.pi, x)[
            :, None
        ]
    FPParticleSolver(problem, num_particles=n, density_mode=mode, seed=3).solve_fp_system(**given, show_progress=False)
    assert len(off) == problem.Nt
    assert max(off.values()) < 0.1, off


@pytest.mark.parametrize(("value", "error"), [(np.nan, NonFiniteReadError), (-5.0, ValueError)])
def test_an_initial_density_with_no_sampling_law_is_refused(value, error):
    """Sampled uniformly instead, it would solve another problem (#1071)."""
    m0 = np.ones(31)
    m0[0] = value
    with pytest.raises(error, match=r"M_initial|sampling"):
        _solver(31).solve_fp_system(m0, np.zeros((6, 31)))


@pytest.mark.parametrize(
    ("drift", "speed", "volatility"),
    [
        ({"drift_field": lambda t, x, m: np.ones_like(x[0])}, 1.0, {"volatility": 0.0}),
        ({}, 0.0, {"volatility": 0.0}),
        ({}, 0.0, {"volatility": np.zeros(21), "volatility_kind": "field"}),
    ],
)
def test_the_particles_it_is_given_move_from_0_to_T(drift, speed, volatility):
    """With no noise and speed 1 every particle moves by T = 0.2 in the problem's 5 steps, one more and it moves by 0.24
    (#2412), and the density given beside them is not sampled instead. Each level's density has the mean of its particles,
    the first level's included (#2821)."""
    start = np.linspace(0.2, 0.6, 200)[:, None]
    solver = _solver(21)
    given = {} if drift else {"M_initial": np.exp(-50.0 * (np.linspace(0.0, 1.0, 21) - 0.4) ** 2)}
    solved = solver.solve_fp_system(initial_particles=start, **given, **drift, **volatility, show_progress=False)
    np.testing.assert_allclose(solver.M_particles_trajectory[-1], start + speed * 0.2, rtol=0, atol=1e-12)
    means = solved @ np.linspace(0.0, 1.0, 21) / solved.sum(axis=1)
    np.testing.assert_allclose(means, 0.4 + speed * np.linspace(0.0, 0.2, 6), rtol=0, atol=5e-3)
