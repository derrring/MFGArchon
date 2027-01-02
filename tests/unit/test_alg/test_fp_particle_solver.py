"""The particles that the particle solver starts from, its drift from a value function, and the initial densities it refuses."""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers.fp_particle import FPParticleSolver
from mfgarchon.core.hamiltonian import L1ControlCost, QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.utils.non_finite_read import NonFiniteReadError
from mfgarchon.utils.numerical.particle import sample_from_density


def _solver(n, **options):
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0)), volatility=0.2),
        domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[n], boundary_conditions=no_flux_bc(dimension=1)),
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=0.2),
        Nt=5,
    )
    return FPParticleSolver(problem, num_particles=200, **options)


def test_the_drift_at_a_wall_is_the_value_functions_own_slope():
    """grad U = 2x for U = x^2 at every node, the wall nodes included: the wall's stencil is second order and reads
    neither the opposite wall nor the ghost of a zero-slope condition (#2470)."""
    x = np.linspace(0.0, 1.0, 51)
    np.testing.assert_allclose(_solver(51)._compute_gradient_nd(x**2)[0], 2 * x, rtol=0, atol=1e-10)


@pytest.mark.filterwarnings("ignore:initial density mass")
def test_a_particle_on_the_last_node_takes_the_drift_there():
    """With no noise and U = x / 2 every particle moves by -dt / 2. The nodes of [0.2, 0.9] end at 0.9 while 0.2 + 0.7
    is less, and a particle past the last node of the drift's grid would not move (#2756). The particles start on the
    nodes."""
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0)), volatility=0.0),
        domain=TensorProductGrid(bounds=[(0.2, 0.9)], Nx_points=[15], boundary_conditions=no_flux_bc(dimension=1)),
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=0.2),
        Nt=4,
    )
    solver = FPParticleSolver(problem, num_particles=3000, seed=7)
    x = np.asarray(problem.geometry.get_spatial_grid(), dtype=float).ravel()
    solver._sample_initial_particles = lambda m_initial: np.repeat(x, 200)[:, None]
    solver.solve_fp_system(np.ones(15), potential_field=np.tile(x / 2, (5, 1)), show_progress=False)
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


def _apart_from_uniform(x):
    """The Kolmogorov-Smirnov distance of a sample from the uniform law on [0, 1]."""
    x, n = np.sort(x), len(x)
    return max(np.max(np.arange(1, n + 1) / n - x), np.max(x - np.arange(n) / n))


@pytest.mark.parametrize("path", ["1-D", "2-D", "1-D GPU"])
def test_a_uniform_density_starts_uniform_particles(path):
    """A node is drawn by the mass of its cell, which is half a cell at a wall (#2760). On five nodes the distance is
    0.075 where a wall's node counts as much as the others, and 0.125 where the particles start on the nodes."""
    d = 2 if path == "2-D" else 1
    grid = TensorProductGrid([(0.0, 1.0)] * d, Nx_points=[5] * d, boundary_conditions=no_flux_bc(dimension=d))
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0)), volatility=0.1),
        domain=grid,
        conditions=Conditions(m_initial=lambda x: 1.0 + 0.0 * x[0], u_terminal=lambda x: 0.0 * x[0], T=0.1),
        Nt=1,
    )
    solver = FPParticleSolver(problem, num_particles=10_000, seed=3)
    if path == "1-D GPU":
        pytest.importorskip("torch")
        from mfgarchon.backends.torch_backend import TorchBackend

        solver.backend = TorchBackend(device="cpu", precision="float64")
    solver.solve_fp_system(np.ones((5,) * d), potential_field=np.zeros((2,) + (5,) * d), show_progress=False)
    for column in np.asarray(solver.M_particles_trajectory[0], dtype=float).reshape(-1, d).T:
        assert _apart_from_uniform(column) < 0.02


@pytest.mark.parametrize(
    ("nodes", "given"),
    [
        (np.array([0.0, 0.01, 0.5, 1.0]), {}),
        ((np.arange(5) + 0.5) / 5, {"bounds": [(0.0, 1.0)]}),
        (np.arange(5) / 5, {"bounds": [(0.0, 1.0)], "periodic": (0,)}),
    ],
    ids=["graded", "cell-centred", "periodic without its last node"],
)
def test_a_uniform_density_is_sampled_over_the_whole_axis(nodes, given):
    """Each node's particles fill its own cell, and no cell is left out or reaches past the domain (#2760)."""
    x = sample_from_density(np.ones(len(nodes)), [nodes], 10_000, seed=3, **given)[:, 0]
    assert _apart_from_uniform(x) < 0.02


@pytest.mark.parametrize("density", [[0.0, 0.0, 0.0], [1.0, -0.1, 1.0], [1.0, np.nan, 1.0]], ids=str)
def test_a_density_with_no_sampling_law_is_refused(density):
    with pytest.raises(ValueError, match="density"):
        sample_from_density(np.array(density), [np.linspace(0.0, 1.0, 3)], 10)


@pytest.mark.parametrize(("value", "error"), [(np.nan, NonFiniteReadError), (-5.0, ValueError)])
def test_an_initial_density_with_no_sampling_law_is_refused(value, error):
    """Sampled uniformly instead, it would solve another problem (#1071)."""
    m0 = np.ones(31)
    m0[0] = value
    with pytest.raises(error, match="M_initial"):
        _solver(31).solve_fp_system(m0, potential_field=np.zeros((6, 31)))


def test_a_solver_without_particles_is_refused():
    """It would return a density of 0 at every level after the first."""
    problem = _solver(31).problem
    with pytest.raises(ValueError, match="num_particles"):
        FPParticleSolver(problem, num_particles=0)


@pytest.mark.parametrize("d", [1, 2])
def test_the_values_of_a_drift_move_a_particle_that_is_between_the_nodes(d):
    """With no noise a step is Euler's, and an affine drift read linearly between the nodes is itself. The control cost is
    one that no drift is formed from."""
    turn, push = np.array([[0.5, -1.0], [2.0, 0.3]])[:d, :d], np.array([0.4, -0.7])[:d]

    def drift(t, x):
        return (1.0 + 9.0 * t) * (x @ turn.T) + push

    domain = TensorProductGrid(
        bounds=[(0.0, 1.0), (0.0, 2.0)][:d], Nx_points=[5, 7][:d], boundary_conditions=no_flux_bc(dimension=d)
    )
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(L1ControlCost(0.5)), volatility=0.0),
        domain=domain,
        conditions=Conditions(m_initial=lambda x: 0.5 ** (d - 1), u_terminal=lambda x: 0.0, T=0.1),
        Nt=2,
    )
    nodes = np.stack(np.meshgrid(*domain.coordinates, indexing="ij"), axis=-1)
    given = np.stack([drift(t, nodes) for t in (0.0, 0.05, 0.1)])
    kept, moved = given.copy(), [np.array([[0.31, 1.13], [0.62, 0.48]])[:, :d]]
    for t in (0.0, 0.05):
        moved.append(moved[-1] + 0.05 * drift(t, moved[-1]))
    solver = FPParticleSolver(problem, num_particles=2)
    solver.solve_fp_system(initial_particles=moved[0], drift_field=given, show_progress=False)
    np.testing.assert_allclose(np.reshape(solver.M_particles_trajectory, (3, 2, d)), moved, rtol=0, atol=1e-13)
    np.testing.assert_array_equal(given, kept)


@pytest.mark.parametrize(
    ("drift", "speed", "volatility", "mode"),
    [
        ({"drift_field": lambda t, x, m: np.ones_like(x[0])}, 1.0, {"volatility": 0.0}, "grid_only"),
        ({}, 0.0, {"volatility": 0.0}, "grid_only"),
        ({}, 0.0, {"volatility": np.zeros(21), "volatility_kind": "field"}, "query_only"),
    ],
)
def test_the_particles_it_is_given_move_from_0_to_T(drift, speed, volatility, mode):
    """With no noise and speed 1 every particle moves by T = 0.2 in the problem's 5 steps, one more and it moves by 0.24
    (#2412), and the density given beside them is not sampled instead. Each level's density has the mean of its particles,
    the first level's included (#2821)."""
    start = np.linspace(0.2, 0.6, 200)[:, None]
    solver = _solver(21, density_mode=mode)
    given = {} if drift else {"M_initial": np.exp(-50.0 * (np.linspace(0.0, 1.0, 21) - 0.4) ** 2)}
    solved = solver.solve_fp_system(initial_particles=start, **given, **drift, **volatility, show_progress=False)
    np.testing.assert_allclose(solver.M_particles_trajectory[-1], start + speed * 0.2, rtol=0, atol=1e-12)
    solved = solved if mode == "grid_only" else solved.M_grid
    means = solved @ np.linspace(0.0, 1.0, 21) / solved.sum(axis=1)
    np.testing.assert_allclose(means, 0.4 + speed * np.linspace(0.0, 0.2, 6), rtol=0, atol=5e-3)
    with pytest.raises(NotImplementedError, match="initial_particles"):  # this path would sample M_initial
        solver.solve_fp_system(
            np.ones(21), potential_field=np.zeros((6, 21)), initial_particles=start, show_progress=False
        )
